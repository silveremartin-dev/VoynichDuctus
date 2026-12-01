"""
Word-Level Analysis-by-Synthesis Quill Reconstruction Engine ("The Forger", `forger_word_engine.py`).

Implements causal, left-to-right 1-pass biomechanical Bézier pursuit directly on the continuous
grayscale word envelope `I_ink(y, x)` (zero premature vertical pixel slicing, zero EVA priors):
  1. Calibrates continuous physical ink darkness `I_ink(y, x) in [0, 1]` from local parchment
     radiometry in millimeters (`MetricScaleCalibration`), preserving faded brown iron-gall strokes
     without hard binary erosion or stain spiderwebs.
  2. Reconstructs the word left-to-right by fitting smooth biomechanical Bézier splines with a
     40° beveled split goose quill (Voynich) or continuous 0.42 mm cursive nib (Seraphinianus),
     optimizing control points against the unexplained grayscale residual `R(y, x)` and subtracting
     each rendered stroke's collinear ink footprint so strokes NEVER double-pass over existing ink.
  3. Decomposes continuous Seraphinianus ribbons at horizontal baseline ligature valleys and
     signed-curvature inflection points (`kappa(s) = 0`) into elementary sub-stroke Gestemes.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter1d, label
from skimage.filters import threshold_sauvola
from skimage.morphology import skeletonize

from voynich_ductus.ingestion.glyph_segmenter import GlyphSegmenter
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.vectorizer.calligraphic_tracker import CalligraphicVectorizer
from voynich_ductus.vectorizer.junction_resolver import JunctionResolver
from voynich_ductus.vectorizer.stroke_graph import StrokeGraphExtractor


class ForgerWordEngine:
    """
    Reconstructs an entire manuscript word envelope directly into ordered physical Bézier strokes
    via 1-pass grayscale Analysis-by-Synthesis ("Le Faussaire").
    """

    def __init__(
        self,
        nib_angle_deg: float = 40.0,
        is_serafini: bool = False,
    ):
        self.nib_angle_deg = float(nib_angle_deg)
        self.nib_angle_rad = float(np.deg2rad(nib_angle_deg))
        self.is_serafini = bool(is_serafini)
        self.cal_tracker = CalligraphicVectorizer(nib_angle_deg=nib_angle_deg)
        self._graph_ext = StrokeGraphExtractor()

    @staticmethod
    def compute_word_ink_field(
        crop_rgb_or_gray: np.ndarray,
        scale_calib: MetricScaleCalibration,
        full_image_gray: Optional[np.ndarray] = None,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        precomputed_sauvola: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Converts a raw word crop into:
          - `ink_field`: continuous normalized ink intensity `I_ink(y, x) in [0, 1]`
          - `support_mask`: clean active ink support mask (free of border bleed & vellum pores)
          - `holes_mask`: genuine enclosed bright character eyes (`o`, `a`, `8`, Serafini loops)
        """
        if crop_rgb_or_gray is None or crop_rgb_or_gray.size == 0:
            z = np.zeros((0, 0), dtype=np.float32)
            zb = np.zeros((0, 0), dtype=bool)
            return z, zb, zb

        is_serafini = (scale_calib.manuscript_type == "seraphinianus")
        if crop_rgb_or_gray.ndim == 3:
            if is_serafini:
                gray = cv2.cvtColor(crop_rgb_or_gray, cv2.COLOR_RGB2GRAY).astype(np.float32)
            else:
                # Blue+green iron-gall paleography luminance (matches _prepare_page_words_and_sauvola)
                # Maximizes contrast of faded brown iron-gall 'o', 'ch', and 'm' tails on warm vellum!
                gray = (
                    0.12 * crop_rgb_or_gray[:, :, 0].astype(np.float32)
                    + 0.56 * crop_rgb_or_gray[:, :, 1].astype(np.float32)
                    + 0.32 * crop_rgb_or_gray[:, :, 2].astype(np.float32)
                )
        else:
            gray = crop_rgb_or_gray.astype(np.float32)
        if 0.0 < float(np.max(gray)) <= 1.0:
            gray = gray * 255.0

        H, W = gray.shape[:2]
        if H < 2 or W < 2:
            return np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=bool), np.zeros((H, W), dtype=bool)

        ppm = float(scale_calib.px_per_mm)
        pad_px = max(6, int(round(2.2 * ppm)))

        if full_image_gray is not None and crop_box is not None:
            y0, x0, y1, x1 = crop_box
            py0, px0 = max(0, y0 - pad_px), max(0, x0 - pad_px)
            py1, px1 = min(full_image_gray.shape[0], y1 + pad_px), min(full_image_gray.shape[1], x1 + pad_px)
            gpad = full_image_gray[py0:py1, px0:px1].astype(np.float32)
            bg_p78 = float(np.percentile(gpad, 78))
            # Smooth illumination envelope (~5.5 mm Gaussian) so page vignetting never clips faint ends
            k_bg = max(15, int(round(5.5 * ppm)) | 1)
            bg_surf_pad = cv2.GaussianBlur(np.maximum(gpad, bg_p78 * 0.92), (k_bg, k_bg), 0)
            bg_surf = bg_surf_pad[(y0 - py0):(y1 - py0), (x0 - px0):(x1 - px0)]
        else:
            gpad = np.pad(gray, pad_width=pad_px, mode="reflect")
            bg_p78 = float(np.percentile(gpad, 78))
            k_bg = max(15, int(round(5.5 * ppm)) | 1)
            bg_surf = cv2.GaussianBlur(np.maximum(gpad, bg_p78 * 0.92), (k_bg, k_bg), 0)[pad_px:pad_px + H, pad_px:pad_px + W]

        bg_ref = np.maximum(bg_surf, bg_p78 * 0.96)
        raw_dark = np.maximum(0.0, bg_ref - gray)
        med_d = float(np.median(raw_dark))
        mad_d = max(1.8, float(np.median(np.abs(raw_dark - med_d))) * 1.4826)
        p96_d = max(18.0, float(np.percentile(raw_dark, 96)))

        # Continuous soft noise floor: preserves faded brown ink (~9-14 contrast) smoothly in [0.15..0.55]
        noise_floor = max(6.5 if not is_serafini else 8.0, min(11.0, mad_d * 2.35))
        denom = max(10.0, p96_d - noise_floor)
        ink_field = np.clip((raw_dark - noise_floor) / denom, 0.0, 1.0).astype(np.float32)

        # Clean active support via metric hysteresis + ring-contrast cavity recovery
        support_mask = GlyphSegmenter.binarize_word_crop_hysteresis(
            gray,
            scale_calib=scale_calib,
            full_image_gray=full_image_gray,
            crop_box=crop_box,
            precomputed_sauvola=precomputed_sauvola,
        ).astype(bool)

        # On Codex Seraphinianus, re-open genuine bright interior eyes of tight cursive 'e' loops
        # that optical bleed or Sauvola thresholding plugged shut, while NEVER punching dark-ink
        # pinholes inside straight oblique slashes '/' or solid dots '.'!
        if is_serafini and np.any(support_mask) and H >= 5 and W >= 5:
            edt_s = distance_transform_edt(support_mask)
            k5 = np.ones((5, 5), dtype=np.uint8)
            local_min5 = cv2.erode(gray, k5)
            med_ink_g = float(np.median(gray[support_mask]))
            # Must be genuinely bright (at least 38% back toward white paper), strictly inside a thick
            # ink bulb (edt >= 1.85 px, thicker than a 2.5-3.2 px straight slash), and surrounded by darker ink!
            bright_eye_thr = med_ink_g + 0.38 * np.maximum(20.0, bg_ref - med_ink_g)
            # Check all 4 cardinal directions 2px out are dark ink (true enclosed loop cavity)
            g_pad2 = np.pad(gray, 2, mode="edge")
            g_up = g_pad2[0:H, 2:W + 2]
            g_dn = g_pad2[4:H + 4, 2:W + 2]
            g_lt = g_pad2[2:H + 2, 0:W]
            g_rt = g_pad2[2:H + 2, 4:W + 4]
            cardinal_dark = (
                ((gray - g_up) >= 12.0)
                & ((gray - g_dn) >= 12.0)
                & ((gray - g_lt) >= 12.0)
                & ((gray - g_rt) >= 12.0)
            )
            eye_cand = (
                support_mask
                & (edt_s >= max(1.85, 0.28 * ppm))
                & (gray >= bright_eye_thr)
                & ((gray - local_min5) >= 24.0)
                & cardinal_dark
            )
            if np.any(eye_cand):
                lbl_ec, n_ec = label(eye_cand)
                for ec_id in range(1, n_ec + 1):
                    em = (lbl_ec == ec_id)
                    if 1 <= int(np.sum(em)) <= max(14, int(round(0.50 * (ppm ** 2)))):
                        support_mask[em] = False

        # Recover connected faint stroke arches (I_ink >= 0.24) attached to support_mask without opening vellum stains
        if not is_serafini and np.any(support_mask):
            pad_s = np.pad(support_mask, 1, mode="constant", constant_values=False)
            prot_holes = (binary_fill_holes(pad_s) & (~pad_s))[1:-1, 1:-1]
            grow_px = max(2, int(round(0.32 * ppm)))
            halo = binary_dilation(support_mask, structure=np.ones((3, 3), dtype=bool), iterations=grow_px)
            win_s = max(11, int(round(4.1 * ppm)) | 1)
            if precomputed_sauvola is not None and crop_box is not None:
                t_s = precomputed_sauvola[crop_box[0]:crop_box[2], crop_box[1]:crop_box[3]]
            else:
                w_eff = max(3, min(win_s, (min(gray.shape) - 1) | 1))
                t_s = threshold_sauvola(gray, window_size=w_eff, k=0.10, r=128.0)
            faint_bridge = halo & (~prot_holes) & (ink_field >= 0.20) & (gray < t_s * 1.03)
            merged_sup = support_mask | faint_bridge
            # Bridge 1-2 px dry-ink fissures along faded strokes without ever plugging interior loop holes!
            closed_sup = cv2.morphologyEx(merged_sup.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8)) > 0
            closed_sup &= (ink_field >= 0.16)
            closed_sup[prot_holes] = False
            support_mask = GlyphSegmenter._clean_word_mask_border_bleed(merged_sup | closed_sup, scale_calib=scale_calib)

        # Zero out ink_field outside a 1-nib-radius soft margin around support_mask so border bleed cannot attract strokes
        margin_px = max(2, int(round(0.30 * ppm)))
        active_zone = binary_dilation(support_mask, structure=np.ones((3, 3), dtype=bool), iterations=margin_px)
        ink_field = np.where(active_zone, ink_field, 0.0).astype(np.float32)

        # Identify genuine enclosed character holes (and fill dark 1px raster pinholes inside straight strokes!)
        pad_m = np.pad(support_mask, 1, mode="constant", constant_values=False)
        raw_holes = (binary_fill_holes(pad_m) & (~pad_m))[1:-1, 1:-1]
        holes_mask = np.zeros_like(support_mask, dtype=bool)
        if np.any(raw_holes):
            lbl_h, num_h = label(raw_holes)
            min_h_px = 2 if is_serafini else max(3, int(round(0.052 * (ppm ** 2))))
            min_edt_px = 0.95 if is_serafini else max(1.1, 0.13 * ppm)
            med_ink_h = float(np.median(gray[support_mask])) if np.any(support_mask) else 80.0
            for hid in range(1, num_h + 1):
                hm = (lbl_h == hid)
                h_area = int(np.sum(hm))
                h_bright = float(np.max(gray[hm]))
                if h_area >= min_h_px and float(np.max(distance_transform_edt(hm))) >= min_edt_px:
                    holes_mask |= hm
                    ink_field[hm] = 0.0
                elif is_serafini and h_area == 1 and h_bright >= med_ink_h + 38.0:
                    # Preserve genuine 1px bright paper eye of tiny cursive 'e' loop
                    holes_mask |= hm
                    ink_field[hm] = 0.0
                else:
                    # Fill spurious dark 1px raster pinholes inside solid ink bars!
                    support_mask |= hm

        # On Voynich, remove detached background specks < 0.15 mm^2 (~32 px) when genuine letters exist
        if not is_serafini and np.any(support_mask):
            min_speck_px = max(6, int(round(0.15 * (ppm ** 2))))
            lbl_s, num_s = label(support_mask, structure=np.ones((3, 3), dtype=bool))
            if num_s > 1:
                clean_s = np.zeros_like(support_mask)
                for sid in range(1, num_s + 1):
                    sm = (lbl_s == sid)
                    if int(np.sum(sm)) >= min_speck_px:
                        clean_s |= sm
                if np.any(clean_s):
                    support_mask = clean_s

        return ink_field, support_mask, holes_mask

    def render_stroke_field(
        self,
        pts: List[Tuple[float, float, float]],
        shape: Tuple[int, int],
        gain: float = 1.0,
    ) -> np.ndarray:
        """
        Generative soft-ribbon renderer for Analysis-by-Synthesis:
        Renders a candidate `(y, x, width_px)` trajectory onto `[0, 1]` grayscale ink space
        with smooth anti-aliased vellum edges (`0.65 px` feather).
        """
        h, w = shape
        canvas = np.zeros((h, w), dtype=np.float32)
        if not pts:
            return canvas
        if len(pts) == 1:
            cy, cx, cw = float(pts[0][0]), float(pts[0][1]), float(pts[0][2]) * gain
            rad = max(1, int(round(0.5 * cw)))
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), rad, 1.0, -1, lineType=cv2.LINE_AA)
            return canvas

        for k in range(len(pts) - 1):
            p0, p1 = pts[k], pts[k + 1]
            th = max(1, int(round(0.5 * (float(p0[2]) + float(p1[2])) * gain)))
            cv2.line(
                canvas,
                (int(round(p0[1])), int(round(p0[0]))),
                (int(round(p1[1])), int(round(p1[0]))),
                1.0,
                th,
                lineType=cv2.LINE_AA,
            )
        return np.clip(canvas, 0.0, 1.0)

    def _refine_bezier_stroke_on_grayscale(
        self,
        pts: List[Tuple[float, float, float]],
        residual_field: np.ndarray,
        ink_field: np.ndarray,
        holes_mask: np.ndarray,
        ppm: float,
    ) -> List[Tuple[float, float, float]]:
        """
        1-Pass Continuous Analysis-by-Synthesis Refinement:
        Adjusts the 4 Cubic Bézier control points (on open strokes) and physical width gain
        directly against the continuous grayscale residual `residual_field` so the stroke hugs
        the true center of ink darkness without spilling into parchment or interior holes!
        """
        if len(pts) < 4:
            return pts
        h, w = ink_field.shape
        close_tol = 0.40 * ppm
        is_closed = len(pts) >= 6 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= close_tol

        # Crop local ROI around stroke for sub-millisecond evaluation
        ys_p = [p[0] for p in pts]
        xs_p = [p[1] for p in pts]
        pad_r = max(4, int(round(0.85 * ppm)))
        ry0 = max(0, int(math.floor(min(ys_p))) - pad_r)
        ry1 = min(h, int(math.ceil(max(ys_p))) + pad_r + 1)
        rx0 = max(0, int(math.floor(min(xs_p))) - pad_r)
        rx1 = min(w, int(math.ceil(max(xs_p))) + pad_r + 1)
        if ry1 - ry0 < 3 or rx1 - rx0 < 3:
            return pts

        roi_res = residual_field[ry0:ry1, rx0:rx1]
        roi_ink = ink_field[ry0:ry1, rx0:rx1]
        roi_hol = holes_mask[ry0:ry1, rx0:rx1].astype(np.float32)
        roi_shape = roi_res.shape

        local_pts = [(p[0] - ry0, p[1] - rx0, p[2]) for p in pts]

        def _objective(cand_local: List[Tuple[float, float, float]], g_val: float = 1.0) -> float:
            pred = self.render_stroke_field(cand_local, roi_shape, gain=g_val)
            explained = float(np.sum(np.minimum(roi_res, pred)))
            overshoot = float(np.sum(np.maximum(0.0, pred - roi_ink * 1.15)))
            hole_spill = float(np.sum(pred * roi_hol))
            return 1.35 * explained - 0.90 * overshoot - 2.20 * hole_spill

        best_pts = local_pts
        best_score = _objective(best_pts, 1.0)

        # Coordinate-ascent translational & cubic-control alignment (±0.14 mm) on open strokes
        if (not is_closed) and (not self.is_serafini) and len(local_pts) <= 28:
            arr_yx = np.array([[p[0], p[1]] for p in local_pts], dtype=np.float64)
            ws = [p[2] for p in local_pts]
            ds = np.hypot(np.diff(arr_yx[:, 0]), np.diff(arr_yx[:, 1]))
            cum = np.concatenate([[0.0], np.cumsum(ds)])
            tot = float(cum[-1])
            if tot >= 0.35 * ppm:
                t = cum / tot
                u = 1.0 - t
                fit_yx, max_err = CalligraphicVectorizer._fit_cubic_bezier_piece(arr_yx)
                if max_err <= 0.26 * ppm:
                    # Extract P0, P1, P2, P3 and nudge midpoint/endpoints along local darkness gradient
                    p0, p3 = fit_yx[0].copy(), fit_yx[-1].copy()
                    A = np.column_stack([3.0 * (u ** 2) * t, 3.0 * u * (t ** 2)])
                    rhs = fit_yx - (u ** 3)[:, None] * p0[None, :] - (t ** 3)[:, None] * p3[None, :]
                    c12, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
                    ctrl = [p0, c12[0], c12[1], p3]
                    step_px = max(0.6, 0.12 * ppm)

                    def _eval_ctrl(c_list: List[np.ndarray]) -> List[Tuple[float, float, float]]:
                        curve = (
                            (u ** 3)[:, None] * c_list[0][None, :]
                            + (3.0 * (u ** 2) * t)[:, None] * c_list[1][None, :]
                            + (3.0 * u * (t ** 2))[:, None] * c_list[2][None, :]
                            + (t ** 3)[:, None] * c_list[3][None, :]
                        )
                        return [(float(curve[k, 0]), float(curve[k, 1]), ws[k]) for k in range(len(ws))]

                    cand_init = _eval_ctrl(ctrl)
                    sc_init = _objective(cand_init, 1.0)
                    if sc_init >= best_score - 0.5:
                        best_pts = cand_init
                        best_score = sc_init
                        # Nudge middle shape (P1+P2) and endpoints within ±step_px to lock onto grayscale ridge
                        for c_indices in ((1, 2), (0,), (3,)):
                            for dy_n, dx_n in ((-step_px, 0.0), (step_px, 0.0), (0.0, -step_px), (0.0, step_px)):
                                trial_c = [c.copy() for c in ctrl]
                                for ci in c_indices:
                                    trial_c[ci][0] += dy_n
                                    trial_c[ci][1] += dx_n
                                cand_t = _eval_ctrl(trial_c)
                                sc_t = _objective(cand_t, 1.0)
                                if sc_t > best_score + 0.15:
                                    best_score = sc_t
                                    best_pts = cand_t
                                    ctrl = trial_c

        # Optimize physical pressure/width gain in [0.86, 1.16] against grayscale profile
        best_gain = 1.0
        for g_cand in (0.88, 0.96, 1.06, 1.14):
            sc_g = _objective(best_pts, g_cand)
            if sc_g > best_score:
                best_score = sc_g
                best_gain = g_cand

        return [
            (round(float(p[0] + ry0), 2), round(float(p[1] + rx0), 2), round(max(1.1, float(p[2] * best_gain)), 2))
            for p in best_pts
        ]

    @staticmethod
    def split_serafini_ribbon_into_gestemes(
        strokes: List[Dict[str, Any]],
        ppm: float,
    ) -> List[Dict[str, Any]]:
        """
        Decomposes a continuous Codex Seraphinianus ribbon into elementary sub-stroke Gestemes
        at signed-curvature inflection points (`kappa(s) = 0`) and closed-loop cycles, while
        keeping detached diacritics (`^`, `•`) as dedicated Gesteme units.
        """
        gestemes: List[Dict[str, Any]] = []
        min_arc_px = max(3.0, 0.65 * ppm)

        for s in strokes:
            pts = s.get("points", [])
            if not pts:
                continue
            if s.get("is_impact", False) or s.get("is_diacritic", False) or len(pts) < 6:
                gestemes.append({
                    "points": list(pts),
                    "is_diacritic": bool(s.get("is_diacritic", False) or s.get("is_impact", False)),
                    "px_per_mm": ppm,
                })
                continue

            ys = gaussian_filter1d(np.array([float(p[0]) for p in pts]), sigma=1.2, mode="nearest")
            xs = gaussian_filter1d(np.array([float(p[1]) for p in pts]), sigma=1.2, mode="nearest")
            dy = np.gradient(ys)
            dx = np.gradient(xs)
            ddy = np.gradient(dy)
            ddx = np.gradient(dx)
            denom = np.maximum(1e-4, (dx * dx + dy * dy) ** 1.5)
            kappa = gaussian_filter1d((dx * ddy - dy * ddx) / denom, sigma=1.1, mode="nearest")

            ds = np.hypot(np.diff(ys), np.diff(xs))
            cum_s = np.concatenate([[0.0], np.cumsum(ds)])

            cuts = [0]
            deadband = 0.04 / max(1.0, ppm / 6.0)
            last_sign = 0
            for i in range(2, len(pts) - 2):
                sg = 1 if kappa[i] > deadband else (-1 if kappa[i] < -deadband else 0)
                if sg != 0 and last_sign != 0 and sg != last_sign:
                    if (cum_s[i] - cum_s[cuts[-1]]) >= min_arc_px and (cum_s[-1] - cum_s[i]) >= min_arc_px:
                        cuts.append(i)
                        last_sign = sg
                        continue
                if sg != 0:
                    last_sign = sg
            cuts.append(len(pts) - 1)

            for k_c in range(len(cuts) - 1):
                sub_pts = pts[cuts[k_c] : cuts[k_c + 1] + 1]
                if len(sub_pts) >= 2:
                    gestemes.append({
                        "points": list(sub_pts),
                        "is_diacritic": False,
                        "px_per_mm": ppm,
                    })

        return gestemes

    def reconstruct_word_strokes(
        self,
        word_crop_rgb: np.ndarray,
        scale_calib: MetricScaleCalibration,
        full_image_gray: Optional[np.ndarray] = None,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        precomputed_sauvola: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Reconstructs an entire word envelope left-to-right via 1-Pass Biomechanical Bézier
        Analysis-by-Synthesis ("The Forger"):
          - Returns `word_strokes` (ordered L->R in word-local coordinates), `ink_field`,
            `support_mask`, `holes_mask`, and `serafini_gestemes` (when `is_serafini=True`).
        """
        ink_field, support_mask, holes_mask = self.compute_word_ink_field(
            word_crop_rgb,
            scale_calib=scale_calib,
            full_image_gray=full_image_gray,
            crop_box=crop_box,
            precomputed_sauvola=precomputed_sauvola,
        )
        H, W = support_mask.shape[:2]
        ppm = float(scale_calib.px_per_mm)
        mm_per_px = 1.0 / max(1e-4, ppm)

        if H < 2 or W < 2 or not np.any(support_mask):
            return {
                "word_strokes": [],
                "ink_field": ink_field,
                "support_mask": support_mask,
                "holes_mask": holes_mask,
                "serafini_gestemes": [],
            }

        # --- CODEX SERAPHINIANUS: Continuous Cursive Ribbon + Detached Diacritics ---
        if self.is_serafini:
            lbl_cc, num_cc = label(support_mask, structure=np.ones((3, 3), dtype=bool))
            w_nib_px = 0.42 * ppm
            bodies: List[np.ndarray] = []
            diacs: List[np.ndarray] = []
            for cid in range(1, num_cc + 1):
                ccm = (lbl_cc == cid)
                ys_i, xs_i = np.where(ccm)
                ai = len(xs_i)
                if ai < 3:
                    continue
                hi = int(ys_i.max() - ys_i.min()) + 1
                wi = int(xs_i.max() - xs_i.min()) + 1
                if ai <= 6.5 * (w_nib_px ** 2) and max(hi, wi) <= 4.5 * w_nib_px:
                    diacs.append(ccm)
                else:
                    bodies.append(ccm)

            if not bodies:
                bodies = diacs
                diacs = []

            bodies.sort(key=lambda bm: float(np.min(np.where(bm)[1])))
            diacs.sort(key=lambda dm: float(np.min(np.where(dm)[1])))

            word_strokes: List[Dict[str, Any]] = []
            all_gestemes: List[Dict[str, Any]] = []
            residual = ink_field.copy()

            for b_idx, bm in enumerate(bodies):
                ys_b, xs_b = np.where(bm)
                by0, by1 = int(ys_b.min()), int(ys_b.max()) + 1
                bx0, bx1 = int(xs_b.min()), int(xs_b.max()) + 1
                sub_bm = bm[by0:by1, bx0:bx1]
                bh_mm = (by1 - by0) * mm_per_px
                bw_mm = (bx1 - bx0) * mm_per_px
                b_fill = float(np.sum(sub_bm)) / max(1.0, float((by1 - by0) * (bx1 - bx0)))
                b_has_hole = bool(np.any(holes_mask[by0:by1, bx0:bx1]))
                # Compact round dot / period (no hole, near-circular, <= 1.95 mm, high fill): render as clean impact dot!
                b_aspect = min(bh_mm, bw_mm) / max(1e-4, max(bh_mm, bw_mm))
                if (not b_has_hole) and max(bh_mm, bw_mm) <= 1.95 and b_aspect >= 0.55 and b_fill >= 0.60:
                    cy_dot = float(np.mean(ys_b))
                    cx_dot = float(np.mean(xs_b))
                    r_dot = max(1.4, min(0.65 * ppm, 1.15 * math.sqrt(float(len(xs_b)) / math.pi)))
                    w_pts = [(round(cy_dot, 2), round(cx_dot, 2), round(r_dot, 2))]
                    ws_dict = {
                        "stroke_id": f"fg_s{len(word_strokes):02d}",
                        "order_index": len(word_strokes),
                        "body_group_id": b_idx,
                        "points": w_pts,
                        "length": 0.0,
                        "length_mm": 0.0,
                        "start": (w_pts[0][0], w_pts[0][1]),
                        "end": (w_pts[0][0], w_pts[0][1]),
                        "nib_angle_deg": self.nib_angle_deg,
                        "mean_width": round(r_dot, 2),
                        "mean_width_mm": round(r_dot * mm_per_px, 3),
                        "is_impact": True,
                        "is_dot": True,
                        "is_diacritic": True,
                        "px_per_mm": ppm,
                    }
                    word_strokes.append(ws_dict)
                    all_gestemes.append({
                        "points": w_pts,
                        "is_diacritic": True,
                        "body_group_id": b_idx,
                        "px_per_mm": ppm,
                    })
                    continue

                sts = self.cal_tracker.extract_calligraphic_ductus(
                    sub_bm, single_stroke_mode=True, max_strokes=3, scale_calib=scale_calib
                )
                body_strokes_word: List[Dict[str, Any]] = []
                for s in sts:
                    w_pts = [(p[0] + by0, p[1] + bx0, p[2]) for p in s.get("points", [])]
                    w_pts = self._refine_bezier_stroke_on_grayscale(w_pts, residual, ink_field, holes_mask, ppm)
                    pred_f = self.render_stroke_field(w_pts, (H, W), gain=1.0)
                    residual = np.maximum(0.0, residual - 0.95 * pred_f)
                    arc_mm = CalligraphicVectorizer._polyline_arc_mm(w_pts, mm_per_px)
                    mean_w = float(np.mean([p[2] for p in w_pts])) if w_pts else w_nib_px
                    ws_dict = {
                        "stroke_id": f"fg_s{len(word_strokes):02d}",
                        "order_index": len(word_strokes),
                        "body_group_id": b_idx,
                        "points": w_pts,
                        "length": float(len(w_pts)),
                        "length_mm": round(arc_mm, 3),
                        "start": (w_pts[0][0], w_pts[0][1]),
                        "end": (w_pts[-1][0], w_pts[-1][1]),
                        "nib_angle_deg": self.nib_angle_deg,
                        "mean_width": round(mean_w, 2),
                        "mean_width_mm": round(mean_w * mm_per_px, 3),
                        "is_impact": bool(s.get("is_impact", False)),
                        "is_dot": bool(s.get("is_dot", False)),
                        "is_diacritic": bool(s.get("is_diacritic", False)),
                        "px_per_mm": ppm,
                    }
                    word_strokes.append(ws_dict)
                    body_strokes_word.append(ws_dict)
                g_sub = self.split_serafini_ribbon_into_gestemes(body_strokes_word, ppm=ppm)
                for gs_item in g_sub:
                    gs_item["body_group_id"] = b_idx
                all_gestemes.extend(g_sub)

            for d_idx, dm in enumerate(diacs):
                ys_d, xs_d = np.where(dm)
                dy0, dy1 = int(ys_d.min()), int(ys_d.max()) + 1
                dx0, dx1 = int(xs_d.min()), int(xs_d.max()) + 1
                sub_dm = dm[dy0:dy1, dx0:dx1]
                dh_mm = (dy1 - dy0) * mm_per_px
                dw_mm = (dx1 - dx0) * mm_per_px
                d_fill = float(np.sum(sub_dm)) / max(1.0, float((dy1 - dy0) * (dx1 - dx0)))
                d_aspect = min(dh_mm, dw_mm) / max(1e-4, max(dh_mm, dw_mm))
                # Compact round dot ('.', diaeresis dot): emit clean stationary dot impact (zero artificial loops!)
                if max(dh_mm, dw_mm) <= 1.95 and d_aspect >= 0.54 and d_fill >= 0.55:
                    cy_d = float(np.mean(ys_d))
                    cx_d = float(np.mean(xs_d))
                    w_d = max(1.4, min(0.65 * ppm, 1.15 * math.sqrt(float(len(xs_d)) / math.pi)))
                    w_pts = [(round(cy_d, 2), round(cx_d, 2), round(w_d, 2))]
                    ws_dict = {
                        "stroke_id": f"fg_s{len(word_strokes):02d}",
                        "order_index": len(word_strokes),
                        "body_group_id": len(bodies) + d_idx,
                        "points": w_pts,
                        "length": 0.0,
                        "length_mm": 0.0,
                        "start": (w_pts[0][0], w_pts[0][1]),
                        "end": (w_pts[0][0], w_pts[0][1]),
                        "nib_angle_deg": self.nib_angle_deg,
                        "mean_width": round(w_d, 2),
                        "mean_width_mm": round(w_d * mm_per_px, 3),
                        "is_impact": True,
                        "is_dot": True,
                        "is_diacritic": True,
                        "px_per_mm": ppm,
                    }
                    word_strokes.append(ws_dict)
                    all_gestemes.append({
                        "points": w_pts,
                        "is_diacritic": True,
                        "body_group_id": len(bodies) + d_idx,
                        "px_per_mm": ppm,
                    })
                    continue

                sts_d = self.cal_tracker.extract_calligraphic_ductus(
                    sub_dm, single_stroke_mode=True, max_strokes=1, scale_calib=scale_calib
                )
                for s in sts_d:
                    w_pts = [(p[0] + dy0, p[1] + dx0, p[2]) for p in s.get("points", [])]
                    arc_mm = CalligraphicVectorizer._polyline_arc_mm(w_pts, mm_per_px)
                    mean_w = float(np.mean([p[2] for p in w_pts])) if w_pts else w_nib_px
                    ws_dict = {
                        "stroke_id": f"fg_s{len(word_strokes):02d}",
                        "order_index": len(word_strokes),
                        "body_group_id": len(bodies) + d_idx,
                        "points": w_pts,
                        "length": float(len(w_pts)),
                        "length_mm": round(arc_mm, 3),
                        "start": (w_pts[0][0], w_pts[0][1]),
                        "end": (w_pts[-1][0], w_pts[-1][1]),
                        "nib_angle_deg": self.nib_angle_deg,
                        "mean_width": round(mean_w, 2),
                        "mean_width_mm": round(mean_w * mm_per_px, 3),
                        "is_impact": bool(len(w_pts) <= 1),
                        "is_dot": bool(len(w_pts) <= 1),
                        "is_diacritic": True,
                        "px_per_mm": ppm,
                    }
                    word_strokes.append(ws_dict)
                    all_gestemes.append({
                        "points": w_pts,
                        "is_diacritic": True,
                        "body_group_id": len(bodies) + d_idx,
                        "px_per_mm": ppm,
                    })

            return {
                "word_strokes": word_strokes,
                "ink_field": ink_field,
                "support_mask": support_mask,
                "holes_mask": holes_mask,
                "serafini_gestemes": all_gestemes,
            }

        # --- VOYNICH MANUSCRIPT: Left-to-Right Word-Envelope Quill Pursuit (Zero Premature Box Cuts!) ---
        # Only coarse-split across wide connected multi-letter runs (> 3.85 mm) at deep hole-safe valleys
        # where NO tall gallows bridge spans the top, then extract & refine every 40° quill stroke on `residual`!
        lbl_w, num_w = label(support_mask, structure=np.ones((3, 3), dtype=bool))
        min_speck_px = max(3, int(round(scale_calib.area_mm2_to_px2(0.055))))
        work_regions: List[np.ndarray] = []

        for cid in range(1, num_w + 1):
            cm = (lbl_w == cid)
            if int(np.sum(cm)) < min_speck_px:
                continue
            ys_c, xs_c = np.where(cm)
            x0_c, x1_c = int(xs_c.min()), int(xs_c.max()) + 1
            y0_c, y1_c = int(ys_c.min()), int(ys_c.max()) + 1
            cw_mm = (x1_c - x0_c) * mm_per_px
            ch_mm = (y1_c - y0_c) * mm_per_px

            # Check if cm is a wide ligature chain (> 3.45 mm, or > 4.25 mm if tall gallows) with clean baseline valleys
            split_thr_mm = 4.25 if ch_mm >= 2.55 else 3.45
            if cw_mm > split_thr_mm:
                # Protect enclosed holes AND upper gallows bridges from valley cuts
                forb = np.zeros(W, dtype=bool)
                lbl_hc, n_hc = label(holes_mask & binary_fill_holes(np.pad(cm, 1))[1:-1, 1:-1])
                for hid_c in range(1, n_hc + 1):
                    hx = np.where(lbl_hc == hid_c)[1]
                    if len(hx) > 0:
                        forb[max(0, int(hx.min()) - 1) : min(W, int(hx.max()) + 2)] = True
                if ch_mm >= 2.55 and cw_mm <= 4.35:
                    y_top_lim = y0_c + max(2, int(round(0.42 * (y1_c - y0_c))))
                    top_occ = np.any(cm[y0_c:y_top_lim, x0_c:x1_c], axis=0)
                    tx_i = np.where(top_occ)[0]
                    if len(tx_i) >= 3 and float(np.mean(top_occ[tx_i.min():tx_i.max() + 1])) >= 0.78:
                        pad_g = max(1, int(round(0.22 * ppm)))
                        forb[x0_c + int(tx_i.min()) + pad_g : x0_c + int(tx_i.max()) - pad_g + 1] = True

                col_mass = np.sum(ink_field * cm, axis=0)
                sm_mass = gaussian_filter1d(col_mass, sigma=max(1.0, 0.14 * ppm))
                min_pitch_px = max(4, int(round(1.15 * ppm)))
                peak_w_px = max(5, int(round(1.55 * ppm)))
                cand_v = []
                for vx in range(x0_c + min_pitch_px, x1_c - min_pitch_px):
                    if forb[vx]:
                        continue
                    if sm_mass[vx] <= sm_mass[vx - 1] and sm_mass[vx] <= sm_mass[vx + 1]:
                        lp = float(np.max(sm_mass[max(x0_c, vx - peak_w_px) : vx]))
                        rp = float(np.max(sm_mass[vx + 1 : min(x1_c, vx + peak_w_px + 1)]))
                        mp = min(lp, rp)
                        if mp > 0.4 and (sm_mass[vx] / mp) <= 0.48 and np.sum(cm[:, vx]) <= 0.50 * ppm:
                            cand_v.append(vx)
                cand_v.sort(key=lambda v: sm_mass[v])
                kept_v: List[int] = []
                for vx in cand_v:
                    if all(abs(vx - kv) >= min_pitch_px for kv in kept_v):
                        kept_v.append(vx)
                kept_v.sort()
                if kept_v:
                    cur_cm = cm.copy()
                    for vx in kept_v:
                        seam = GlyphSegmenter._min_energy_seam(cur_cm, vx, window=max(2, int(round(0.22 * ppm))))
                        left_m = np.zeros_like(cur_cm)
                        for ry in range(H):
                            sx = seam[ry]
                            left_m[ry, :sx] = cur_cm[ry, :sx]
                            cur_cm[ry, :sx] = False
                        if int(np.sum(left_m)) >= min_speck_px:
                            work_regions.append(left_m)
                    if int(np.sum(cur_cm)) >= min_speck_px:
                        work_regions.append(cur_cm)
                    continue

            work_regions.append(cm)

        # Reject isolated sub-nib parchment specks (`span < 0.72 mm`) when genuine letter strokes exist in the word!
        if len(work_regions) > 1:
            substantive = [
                rm for rm in work_regions
                if (int(np.ptp(np.where(rm)[0])) + 1) * mm_per_px >= 0.72
                or (int(np.ptp(np.where(rm)[1])) + 1) * mm_per_px >= 0.72
            ]
            if substantive:
                work_regions = substantive

        # Sort active ink regions strictly Left-to-Right
        work_regions.sort(key=lambda rm: float(np.min(np.where(rm)[1])))

        word_strokes: List[Dict[str, Any]] = []
        residual = ink_field.copy()

        # Adaptive physical stroke budget (authentic 1-3 strokes per medieval letterform, zero scribbling!)
        word_w_mm = W * mm_per_px
        max_word_strokes = max(4, int(round(2.3 * (word_w_mm / 1.15) + 2.0)))

        for reg_idx, reg_m in enumerate(work_regions):
            ys_r, xs_r = np.where(reg_m)
            ry0, ry1 = int(ys_r.min()), int(ys_r.max()) + 1
            rx0, rx1 = int(xs_r.min()), int(xs_r.max()) + 1
            sub_m = reg_m[ry0:ry1, rx0:rx1]
            reg_w_mm = (rx1 - rx0) * mm_per_px
            reg_h_mm = (ry1 - ry0) * mm_per_px
            budget = max(2, min(6, int(round(max(reg_w_mm, reg_h_mm) / 0.72) + 1)))
            sts = self.cal_tracker.extract_calligraphic_ductus(
                sub_m, single_stroke_mode=False, max_strokes=budget, scale_calib=scale_calib
            )
            for s in sts:
                w_pts = [(p[0] + ry0, p[1] + rx0, p[2]) for p in s.get("points", [])]
                if not w_pts:
                    continue
                arc_mm = CalligraphicVectorizer._polyline_arc_mm(w_pts, mm_per_px)
                # Discard stationary impacts or micro-specks inside words (< 0.35 mm arc or <= 2 pts)
                if s.get("is_impact", False) or s.get("is_dot", False) or len(w_pts) <= 2 or arc_mm < 0.35:
                    continue

                # Refine Bézier control points & width against the live unexplained grayscale residual!
                if len(w_pts) >= 4:
                    w_pts = self._refine_bezier_stroke_on_grayscale(w_pts, residual, ink_field, holes_mask, ppm)

                pred_f = self.render_stroke_field(w_pts, (H, W), gain=1.0)
                # Verify stroke explains genuine remaining grayscale ink (reject ghost/retrace strokes!)
                explained_mass = float(np.sum(np.minimum(residual, pred_f)))
                pred_mass = max(1e-4, float(np.sum(pred_f)))
                if len(word_strokes) > 0:
                    # Strict anti-double-pass gate: never re-trace over already-covered ink!
                    if (explained_mass / pred_mass) < 0.30 and explained_mass < 0.14 * (ppm ** 2):
                        continue

                # Subtract explained ink from word residual!
                residual = np.maximum(0.0, residual - 1.10 * pred_f)
                arc_mm = CalligraphicVectorizer._polyline_arc_mm(w_pts, mm_per_px)
                mean_w = float(np.mean([p[2] for p in w_pts]))
                word_strokes.append({
                    "stroke_id": f"fg_s{len(word_strokes):02d}",
                    "order_index": len(word_strokes),
                    "region_id": reg_idx,
                    "points": w_pts,
                    "length": float(len(w_pts)),
                    "length_mm": round(arc_mm, 3),
                    "start": (w_pts[0][0], w_pts[0][1]),
                    "end": (w_pts[-1][0], w_pts[-1][1]),
                    "nib_angle_deg": self.nib_angle_deg,
                    "mean_width": round(mean_w, 2),
                    "mean_width_mm": round(mean_w * mm_per_px, 3),
                    "is_impact": False,
                    "is_dot": False,
                    "is_diacritic": False,
                    "is_loop": s.get("is_loop", False),
                    "is_stem": s.get("is_stem", False),
                    "px_per_mm": ppm,
                })

        # --- SINGLE ANTI-DOUBLE-PASS RESIDUAL PASS (Recovers ONLY genuinely missed ink islands!) ---
        min_u_px = max(6, int(round(0.085 * (ppm ** 2))))
        ones_3 = np.ones((3, 3), dtype=np.uint8)
        total_supp_px = max(1, int(np.sum(support_mask)))
        for _refine_iter in range(1):
            rendered_cov = np.zeros(support_mask.shape, dtype=np.uint8)
            for wst in word_strokes:
                pts_arr = wst.get("points", [])
                for pt in pts_arr:
                    cv2.circle(rendered_cov, (int(round(pt[1])), int(round(pt[0]))), max(1, int(round(0.55 * pt[2]))), 1, -1)
                for k in range(len(pts_arr) - 1):
                    p1 = (int(round(pts_arr[k][1])), int(round(pts_arr[k][0])))
                    p2 = (int(round(pts_arr[k+1][1])), int(round(pts_arr[k+1][0])))
                    th = max(2, int(round(0.55 * (pts_arr[k][2] + pts_arr[k+1][2]))))
                    cv2.line(rendered_cov, p1, p2, 1, th)

            unexp_mask = support_mask & (rendered_cov == 0)
            cur_recall = 1.0 - (float(np.sum(unexp_mask)) / float(total_supp_px))
            if cur_recall >= 0.88 or int(np.sum(unexp_mask)) < min_u_px:
                break
            lbl_u, num_u = label(unexp_mask, structure=np.ones((3, 3), dtype=bool))
            if num_u == 0:
                break
            cand_u = []
            for uid in range(1, num_u + 1):
                area_u = int(np.sum(lbl_u == uid))
                if area_u >= min_u_px:
                    cand_u.append((uid, area_u))
            cand_u.sort(key=lambda t: -t[1])
            added_u = 0
            for uid, _area in cand_u[:4]:
                um = (lbl_u == uid)
                grow_u = max(1, int(round(0.18 * ppm)))
                um_grown = (cv2.dilate(um.astype(np.uint8), ones_3, iterations=grow_u) > 0) & support_mask
                ys_u, xs_u = np.where(um_grown)
                if len(ys_u) < 4:
                    continue
                uy0, uy1 = int(ys_u.min()), int(ys_u.max()) + 1
                ux0, ux1 = int(xs_u.min()), int(xs_u.max()) + 1
                sub_u = um_grown[uy0:uy1, ux0:ux1]
                u_sts = self.cal_tracker.extract_calligraphic_ductus(
                    sub_u, single_stroke_mode=False, max_strokes=1, scale_calib=scale_calib
                )
                for us in u_sts:
                    uw_pts = [(p[0] + uy0, p[1] + ux0, p[2]) for p in us.get("points", [])]
                    u_arc = CalligraphicVectorizer._polyline_arc_mm(uw_pts, mm_per_px)
                    if len(uw_pts) < 3 or u_arc < 0.35:
                        continue
                    # Strictly forbid double-passing over existing strokes!
                    u_pred = self.render_stroke_field(uw_pts, (H, W), gain=1.0)
                    u_new_mass = float(np.sum(np.where(rendered_cov == 0, u_pred, 0.0)))
                    u_tot_mass = max(1e-4, float(np.sum(u_pred)))
                    if (u_new_mass / u_tot_mass) < 0.42:
                        continue
                    word_strokes.append({
                        "stroke_id": f"fg_s{len(word_strokes):02d}",
                        "order_index": len(word_strokes),
                        "region_id": len(work_regions) + uid,
                        "points": uw_pts,
                        "length": float(len(uw_pts)),
                        "length_mm": round(u_arc, 3),
                        "start": (uw_pts[0][0], uw_pts[0][1]),
                        "end": (uw_pts[-1][0], uw_pts[-1][1]),
                        "nib_angle_deg": self.nib_angle_deg,
                        "mean_width": round(float(np.mean([p[2] for p in uw_pts])), 2),
                        "mean_width_mm": round(float(np.mean([p[2] for p in uw_pts])) * mm_per_px, 3),
                        "is_impact": False,
                        "is_dot": False,
                        "is_diacritic": False,
                        "is_loop": us.get("is_loop", False),
                        "is_stem": us.get("is_stem", False),
                        "px_per_mm": ppm,
                    })
                    added_u += 1
            if added_u == 0:
                break

        # Word-Level Collinear Chaining: Mend broken dry-ink pieces of same continuous stroke
        if len(word_strokes) > 1:
            chained: List[Dict[str, Any]] = []
            for st in word_strokes:
                if not chained:
                    chained.append(st)
                    continue
                prev = chained[-1]
                gap_mm = math.hypot(st["start"][0] - prev["end"][0], st["start"][1] - prev["end"][1]) * mm_per_px
                # Collinear if gap <= 0.42 mm and neither is a loop
                if gap_mm <= 0.42 and not prev.get("is_loop") and not st.get("is_loop"):
                    cos_t = JunctionResolver._tangent_cosine(prev["points"], st["points"], k=max(2, int(round(0.28 * ppm))))
                    if cos_t >= 0.35:
                        comb_pts = prev["points"] + (st["points"][1:] if gap_mm < 0.08 else st["points"])
                        prev["points"] = comb_pts
                        prev["end"] = st["end"]
                        prev["length"] = float(len(comb_pts))
                        prev["length_mm"] = round(CalligraphicVectorizer._polyline_arc_mm(comb_pts, mm_per_px), 3)
                        continue
                chained.append(st)
            word_strokes = chained

        # If strokes exceed the global budget, prune the strokes with least explained mass (NEVER truncate spatially!)
        if len(word_strokes) > max_word_strokes:
            word_strokes.sort(key=lambda st: st.get("length_mm", 0.0) * st.get("mean_width_mm", 0.42), reverse=True)
            word_strokes = word_strokes[:max_word_strokes]

        # Order word strokes Left-to-Right (preserving stem-before-head order inside multi-stroke gallows)
        word_strokes.sort(
            key=lambda st: (
                int(st.get("region_id", 0)),
                int(st.get("order_index", 0)),
            )
        )
        for idx_f, st in enumerate(word_strokes):
            st["order_index"] = idx_f
            st["stroke_id"] = f"fg_s{idx_f:02d}"

        return {
            "word_strokes": word_strokes,
            "ink_field": ink_field,
            "support_mask": support_mask,
            "holes_mask": holes_mask,
            "serafini_gestemes": [],
        }
