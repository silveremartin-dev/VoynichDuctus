"""
Clean-Room Word-Level Ink Field & Stroke Extraction Engine (`forger_word_engine.py`).

Implements Stage 1 & Stage 2 of the pipeline cleanly with zero contradictory post-passes:
  1. `compute_word_ink_field`: Estimates smooth local paper background, MAD-normalized
     continuous ink field `I_ink(y, x) in [0, 1]`, clean `support_mask` (including faded
     iron-gall ink on Voynich without Sauvola halo truncation), and protected `holes_mask`.
  2. `reconstruct_word_strokes`:
     - **Seraphinianus (`is_serafini=True`)**: Separates continuous cursive word bodies from
       detached diacritics/dots, traces each body via `CalligraphicVectorizer(single_stroke_mode=True)`,
       and decomposes ribbons into curvature-inflection gestemes.
     - **Voynich (`is_serafini=False`)**: Splits wide multi-letter ligature chains (`> 3.6 mm`)
       at deep hole-safe valleys and traces each region in 1-4 honest 40° quill strokes.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter1d, label

from voynich_ductus.ingestion.glyph_segmenter import GlyphSegmenter
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.vectorizer.calligraphic_tracker import CalligraphicVectorizer


class ForgerWordEngine:
    """Clean-room word ink field and biomechanical stroke extraction engine."""

    def __init__(self, nib_angle_deg: float = 40.0, is_serafini: bool = False):
        self.nib_angle_deg = float(nib_angle_deg)
        self.nib_angle_rad = float(np.deg2rad(nib_angle_deg))
        self.is_serafini = bool(is_serafini)
        self.cal_tracker = CalligraphicVectorizer(nib_angle_deg=nib_angle_deg)

    @staticmethod
    def compute_word_ink_field(
        crop_rgb_or_gray: np.ndarray,
        scale_calib: MetricScaleCalibration,
        full_image_gray: Optional[np.ndarray] = None,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        precomputed_sauvola: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns `(ink_field, support_mask, holes_mask)` in a single clean pass."""
        if crop_rgb_or_gray is None or crop_rgb_or_gray.size == 0:
            z = np.zeros((0, 0), dtype=np.float32)
            zb = np.zeros((0, 0), dtype=bool)
            return z, zb, zb

        is_serafini = (scale_calib.manuscript_type == "seraphinianus")
        if crop_rgb_or_gray.ndim == 3:
            if is_serafini:
                gray = cv2.cvtColor(crop_rgb_or_gray, cv2.COLOR_RGB2GRAY).astype(np.float32)
            else:
                # Blue+green iron-gall paleography luminance (high contrast for faded brown ink)
                gray = (
                    0.12 * crop_rgb_or_gray[:, :, 0].astype(np.float32)
                    + 0.56 * crop_rgb_or_gray[:, :, 1].astype(np.float32)
                    + 0.32 * crop_rgb_or_gray[:, :, 2].astype(np.float32)
                )
        else:
            gray = crop_rgb_or_gray.astype(np.float32)
        if 0.0 < float(np.max(gray)) <= 1.0:
            gray *= 255.0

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
            k_bg = max(15, int(round(5.5 * ppm)) | 1)
            bg_surf = cv2.GaussianBlur(np.maximum(gpad, bg_p78 * 0.92), (k_bg, k_bg), 0)[(y0 - py0):(y1 - py0), (x0 - px0):(x1 - px0)]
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
        noise_floor = max(6.5 if not is_serafini else 8.0, min(11.0, mad_d * 2.35))
        ink_field = np.clip((raw_dark - noise_floor) / max(10.0, p96_d - noise_floor), 0.0, 1.0).astype(np.float32)

        support_mask = GlyphSegmenter.binarize_word_crop_hysteresis(
            gray,
            scale_calib=scale_calib,
            full_image_gray=full_image_gray,
            crop_box=crop_box,
            precomputed_sauvola=precomputed_sauvola,
        ).astype(bool)

        if is_serafini and np.any(support_mask) and H >= 5 and W >= 5:
            # Re-open genuinely bright enclosed eyes of tight cursive 'e' loops
            edt_s = distance_transform_edt(support_mask)
            local_min5 = cv2.erode(gray, np.ones((5, 5), dtype=np.uint8))
            med_ink_g = float(np.median(gray[support_mask]))
            bright_eye_thr = med_ink_g + 0.36 * np.maximum(20.0, bg_ref - med_ink_g)
            g_pad2 = np.pad(gray, 2, mode="edge")
            cardinal_dark = (
                ((gray - g_pad2[0:H, 2:W + 2]) >= 10.0)
                & ((gray - g_pad2[4:H + 4, 2:W + 2]) >= 10.0)
                & ((gray - g_pad2[2:H + 2, 0:W]) >= 10.0)
                & ((gray - g_pad2[2:H + 2, 4:W + 4]) >= 10.0)
            )
            eye_cand = support_mask & (edt_s >= max(1.65, 0.25 * ppm)) & (gray >= bright_eye_thr) & ((gray - local_min5) >= 20.0) & cardinal_dark
            if np.any(eye_cand):
                lbl_ec, n_ec = label(eye_cand)
                for ec_id in range(1, n_ec + 1):
                    em = (lbl_ec == ec_id)
                    if 1 <= int(np.sum(em)) <= max(14, int(round(0.50 * (ppm ** 2)))):
                        support_mask[em] = False
        elif not is_serafini:
            # Morphological Black Top-Hat (radius ~1.1 mm) strictly isolates fine 0.3-1.0 mm quill
            # strokes while eliminating broad parchment stains, vellum grain, and verso show-through!
            k_th = max(9, int(round(2.2 * ppm)) | 1)
            se_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_th, k_th))
            tophat = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_BLACKHAT, se_th).astype(np.float32)

            pad_s = np.pad(support_mask, 1, mode="constant", constant_values=False)
            prot_holes = (binary_fill_holes(pad_s) & (~pad_s))[1:-1, 1:-1] if np.any(support_mask) else np.zeros_like(support_mask)
            # Require genuine Black Top-Hat stroke contrast everywhere (rejects flat stains & noise!)
            strong_sup = support_mask & (tophat >= 13.0)
            faded_ink = (ink_field >= 0.36) & (tophat >= 16.0) & (~prot_holes)
            merged_sup = strong_sup | faded_ink
            closed_sup = (cv2.morphologyEx(merged_sup.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8)) > 0) & (tophat >= 11.0)
            closed_sup[prot_holes] = False
            cand_sup = GlyphSegmenter._clean_word_mask_border_bleed(merged_sup | closed_sup, scale_calib=scale_calib)

            # Reject low-contrast parchment stain components (strictly Top-Hat based, no noisy gradient loophole)
            lbl_st, n_st = label(cand_sup, structure=np.ones((3, 3), dtype=bool))
            min_comp_px = max(10, int(round(0.24 * (ppm ** 2))))
            if n_st >= 1:
                clean_st = np.zeros_like(cand_sup)
                for sid in range(1, n_st + 1):
                    sm = (lbl_st == sid)
                    if int(np.sum(sm)) >= min_comp_px and float(np.percentile(tophat[sm], 85)) >= 21.0:
                        clean_st |= sm
                support_mask = clean_st if np.any(clean_st) else cand_sup
            else:
                support_mask = cand_sup

        # Identify genuine enclosed character holes and fill 1px dark pinholes
        pad_m = np.pad(support_mask, 1, mode="constant", constant_values=False)
        raw_holes = (binary_fill_holes(pad_m) & (~pad_m))[1:-1, 1:-1]
        holes_mask = np.zeros_like(support_mask, dtype=bool)
        if np.any(raw_holes):
            lbl_h, num_h = label(raw_holes)
            min_h_px = 2 if is_serafini else max(3, int(round(0.05 * (ppm ** 2))))
            med_ink_h = float(np.median(gray[support_mask])) if np.any(support_mask) else 80.0
            for hid in range(1, num_h + 1):
                hm = (lbl_h == hid)
                h_area = int(np.sum(hm))
                if h_area >= min_h_px or (is_serafini and h_area == 1 and float(np.max(gray[hm])) >= med_ink_h + 36.0):
                    holes_mask |= hm
                    ink_field[hm] = 0.0
                else:
                    support_mask |= hm

        if not is_serafini and np.any(support_mask):
            min_speck_px = max(6, int(round(0.12 * (ppm ** 2))))
            lbl_s, num_s = label(support_mask, structure=np.ones((3, 3), dtype=bool))
            if num_s > 1:
                clean_s = np.zeros_like(support_mask)
                for sid in range(1, num_s + 1):
                    sm = (lbl_s == sid)
                    if int(np.sum(sm)) >= min_speck_px:
                        clean_s |= sm
                if np.any(clean_s):
                    support_mask = clean_s

        margin_px = max(2, int(round(0.28 * ppm)))
        active_zone = binary_dilation(support_mask, structure=np.ones((3, 3), dtype=bool), iterations=margin_px)
        ink_field = np.where(active_zone, ink_field, 0.0).astype(np.float32)
        return ink_field, support_mask, holes_mask

    def render_stroke_field(
        self,
        points: List[Tuple[float, float, float]],
        shape: Tuple[int, int],
        gain: float = 1.0,
    ) -> np.ndarray:
        """Renders a `(y, x, w)` stroke onto a `[0, 1]` anti-aliased float32 canvas."""
        H, W = shape
        canvas = np.zeros((H, W), dtype=np.float32)
        if not points:
            return canvas
        if len(points) == 1:
            cy, cx, w = points[0]
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), max(1, int(round(0.5 * w))), float(gain), -1, cv2.LINE_AA)
            return np.clip(canvas, 0.0, 1.0)
        for i in range(len(points) - 1):
            y0, x0, w0 = points[i]
            y1, x1, w1 = points[i + 1]
            th = max(1, int(round(0.5 * (w0 + w1))))
            cv2.line(canvas, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), float(gain), th, cv2.LINE_AA)
        return np.clip(canvas, 0.0, 1.0)

    @staticmethod
    def split_serafini_ribbon_into_gestemes(
        strokes: List[Dict[str, Any]],
        ppm: float,
    ) -> List[Dict[str, Any]]:
        """Splits a Seraphinianus ribbon into curvature-inflection sub-arcs."""
        gestemes: List[Dict[str, Any]] = []
        min_arc_px = max(3.0, 0.65 * ppm)
        for s in strokes:
            pts = s.get("points", [])
            if not pts:
                continue
            if s.get("is_impact", False) or s.get("is_diacritic", False) or len(pts) < 6:
                gestemes.append({"points": list(pts), "is_diacritic": bool(s.get("is_diacritic", False) or s.get("is_impact", False)), "px_per_mm": ppm})
                continue
            ys = gaussian_filter1d(np.array([float(p[0]) for p in pts]), sigma=1.1, mode="nearest")
            xs = gaussian_filter1d(np.array([float(p[1]) for p in pts]), sigma=1.1, mode="nearest")
            dy, dx = np.gradient(ys), np.gradient(xs)
            ddy, ddx = np.gradient(dy), np.gradient(dx)
            kappa = gaussian_filter1d((dx * ddy - dy * ddx) / np.maximum(1e-4, (dx * dx + dy * dy) ** 1.5), sigma=1.0, mode="nearest")
            cum_s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ys), np.diff(xs)))])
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
            for k in range(len(cuts) - 1):
                sub = pts[cuts[k]:cuts[k + 1] + 1]
                if len(sub) >= 2:
                    gestemes.append({"points": list(sub), "is_diacritic": False, "px_per_mm": ppm})
        return gestemes

    def reconstruct_word_strokes(
        self,
        word_crop_rgb: np.ndarray,
        scale_calib: MetricScaleCalibration,
        full_image_gray: Optional[np.ndarray] = None,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        precomputed_sauvola: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Clean single-pass word stroke extraction (no multi-pass scribbling)."""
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
            return {"word_strokes": [], "ink_field": ink_field, "support_mask": support_mask, "holes_mask": holes_mask, "serafini_gestemes": []}

        # --- SERAPHINIANUS: Continuous Cursive Ribbons + Detached Diacritics/Dots ---
        if self.is_serafini:
            # 2x bicubic upscaling + gentle unsharp contrast on lower-DPI scans (< 9 px/mm)
            # so tiny <1px cursive 'e' eyes open cleanly to ~2px before binarization & skeletonization!
            up_scale = 2.0 if ppm < 9.0 else 1.0
            if up_scale > 1.0:
                crop_up = cv2.resize(word_crop_rgb, (0, 0), fx=up_scale, fy=up_scale, interpolation=cv2.INTER_CUBIC)
                blur_up = cv2.GaussianBlur(crop_up, (0, 0), 1.1)
                crop_up = np.clip(1.35 * crop_up.astype(np.float32) - 0.35 * blur_up.astype(np.float32), 0, 255).astype(np.uint8)
                cal_up = MetricScaleCalibration(manuscript_type="seraphinianus", custom_px_per_mm=ppm * up_scale)
                ink_u, sup_u, holes_u = self.compute_word_ink_field(crop_up, scale_calib=cal_up)
                H_u, W_u = sup_u.shape[:2]
                ppm_u = ppm * up_scale
                mm_per_px_u = 1.0 / max(1e-4, ppm_u)
            else:
                cal_up, sup_u, holes_u = scale_calib, support_mask, holes_mask
                H_u, W_u, ppm_u, mm_per_px_u = H, W, ppm, mm_per_px

            lbl_s, num_s = label(sup_u, structure=np.ones((3, 3), dtype=bool))
            min_px = max(3, int(round(cal_up.area_mm2_to_px2(0.055))))
            comps = []
            for cid in range(1, num_s + 1):
                cm = (lbl_s == cid)
                area = int(np.sum(cm))
                if area < min_px:
                    continue
                ys, xs = np.where(cm)
                comps.append((area, float(np.mean(ys)), float(np.min(xs)), int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1, cm))
            if not comps:
                return {"word_strokes": [], "ink_field": ink_field, "support_mask": support_mask, "holes_mask": holes_mask, "serafini_gestemes": []}

            max_area = max(c[0] for c in comps)
            bodies, diacs = [], []
            for area, cy, _x0, y0, y1, x0, x1, cm in comps:
                h_mm, w_mm = (y1 - y0) * mm_per_px_u, (x1 - x0) * mm_per_px_u
                is_small_diac = (area < 0.25 * max_area) and (max(h_mm, w_mm) <= 2.35) and (cy < 0.45 * H_u or max(h_mm, w_mm) <= 1.85)
                if is_small_diac:
                    diacs.append((x0, y0, y1, x1, cm))
                else:
                    bodies.append((x0, y0, y1, x1, cm))
            if not bodies:
                bodies, diacs = diacs, []

            bodies.sort(key=lambda t: t[0])
            diacs.sort(key=lambda t: t[0])
            word_strokes: List[Dict[str, Any]] = []
            all_gestemes: List[Dict[str, Any]] = []
            inv_s = 1.0 / up_scale

            for b_idx, (bx0, by0, by1, bx1, bm) in enumerate(bodies):
                sub_bm = bm[by0:by1, bx0:bx1]
                bh_mm, bw_mm = (by1 - by0) * mm_per_px_u, (bx1 - bx0) * mm_per_px_u
                b_fill = float(np.sum(sub_bm)) / max(1.0, float((by1 - by0) * (bx1 - bx0)))
                b_aspect = min(bh_mm, bw_mm) / max(1e-4, max(bh_mm, bw_mm))
                if (not np.any(holes_u[by0:by1, bx0:bx1])) and max(bh_mm, bw_mm) <= 1.95 and b_aspect >= 0.55 and b_fill >= 0.58:
                    ys_b, xs_b = np.where(bm)
                    r_dot = max(1.4, min(0.62 * ppm, 1.12 * math.sqrt(float(len(xs_b)) / math.pi) * inv_s))
                    w_pts = [(round(float(np.mean(ys_b)) * inv_s, 2), round(float(np.mean(xs_b)) * inv_s, 2), round(r_dot, 2))]
                    ws = self._build_word_stroke(w_pts, len(word_strokes), b_idx, ppm, is_impact=True, is_diacritic=True)
                    word_strokes.append(ws)
                    all_gestemes.append({"points": w_pts, "is_diacritic": True, "body_group_id": b_idx, "px_per_mm": ppm})
                    continue

                sts = self.cal_tracker.extract_calligraphic_ductus(sub_bm, single_stroke_mode=True, max_strokes=2, scale_calib=cal_up)
                body_ws = []
                for s in sts:
                    w_pts = [(round((p[0] + by0) * inv_s, 2), round((p[1] + bx0) * inv_s, 2), round(p[2] * inv_s, 2)) for p in s.get("points", [])]
                    if not w_pts:
                        continue
                    ws = self._build_word_stroke(w_pts, len(word_strokes), b_idx, ppm, is_impact=bool(s.get("is_impact")), is_diacritic=False)
                    word_strokes.append(ws)
                    body_ws.append(ws)
                for gs in self.split_serafini_ribbon_into_gestemes(body_ws, ppm=ppm):
                    gs["body_group_id"] = b_idx
                    all_gestemes.append(gs)

            for d_idx, (dx0, dy0, dy1, dx1, dm) in enumerate(diacs):
                sub_dm = dm[dy0:dy1, dx0:dx1]
                dh_mm, dw_mm = (dy1 - dy0) * mm_per_px_u, (dx1 - dx0) * mm_per_px_u
                d_fill = float(np.sum(sub_dm)) / max(1.0, float((dy1 - dy0) * (dx1 - dx0)))
                d_aspect = min(dh_mm, dw_mm) / max(1e-4, max(dh_mm, dw_mm))
                if max(dh_mm, dw_mm) <= 1.95 and d_aspect >= 0.54 and d_fill >= 0.55:
                    ys_d, xs_d = np.where(dm)
                    w_d = max(1.4, min(0.62 * ppm, 1.12 * math.sqrt(float(len(xs_d)) / math.pi) * inv_s))
                    w_pts = [(round(float(np.mean(ys_d)) * inv_s, 2), round(float(np.mean(xs_d)) * inv_s, 2), round(w_d, 2))]
                    ws = self._build_word_stroke(w_pts, len(word_strokes), len(bodies) + d_idx, ppm, is_impact=True, is_diacritic=True)
                    word_strokes.append(ws)
                    all_gestemes.append({"points": w_pts, "is_diacritic": True, "body_group_id": len(bodies) + d_idx, "px_per_mm": ppm})
                else:
                    sts = self.cal_tracker.extract_calligraphic_ductus(sub_dm, single_stroke_mode=True, max_strokes=1, scale_calib=cal_up)
                    for s in sts:
                        w_pts = [(round((p[0] + dy0) * inv_s, 2), round((p[1] + dx0) * inv_s, 2), round(p[2] * inv_s, 2)) for p in s.get("points", [])]
                        if not w_pts:
                            continue
                        ws = self._build_word_stroke(w_pts, len(word_strokes), len(bodies) + d_idx, ppm, is_impact=len(w_pts) == 1, is_diacritic=True)
                        word_strokes.append(ws)
                        all_gestemes.append({"points": w_pts, "is_diacritic": True, "body_group_id": len(bodies) + d_idx, "px_per_mm": ppm})

            return {"word_strokes": word_strokes, "ink_field": ink_field, "support_mask": support_mask, "holes_mask": holes_mask, "serafini_gestemes": all_gestemes}

        # --- VOYNICH: Clean Region Split (hole-safe valleys) + 1-4 Honest Quill Strokes ---
        lbl_w, num_w = label(support_mask, structure=np.ones((3, 3), dtype=bool))
        min_speck_px = max(3, int(round(scale_calib.area_mm2_to_px2(0.05))))
        work_regions: List[np.ndarray] = []

        for cid in range(1, num_w + 1):
            cm = (lbl_w == cid)
            if int(np.sum(cm)) < min_speck_px:
                continue
            ys_c, xs_c = np.where(cm)
            x0_c, x1_c = int(xs_c.min()), int(xs_c.max()) + 1
            y0_c, y1_c = int(ys_c.min()), int(ys_c.max()) + 1
            cw_mm, ch_mm = (x1_c - x0_c) * mm_per_px, (y1_c - y0_c) * mm_per_px

            split_thr = 4.2 if ch_mm >= 2.55 else 3.45
            if cw_mm > split_thr:
                forb = np.zeros(W, dtype=bool)
                lbl_hc, n_hc = label(holes_mask & binary_fill_holes(np.pad(cm, 1))[1:-1, 1:-1])
                for hid_c in range(1, n_hc + 1):
                    hx = np.where(lbl_hc == hid_c)[1]
                    if len(hx) > 0:
                        forb[max(0, int(hx.min()) - 1):min(W, int(hx.max()) + 2)] = True
                col_mass = gaussian_filter1d(np.sum(ink_field * cm, axis=0), sigma=max(1.0, 0.14 * ppm))
                min_pitch = max(4, int(round(1.15 * ppm)))
                peak_w = max(5, int(round(1.55 * ppm)))
                cand_v = []
                for vx in range(x0_c + min_pitch, x1_c - min_pitch):
                    if forb[vx]:
                        continue
                    if col_mass[vx] <= col_mass[vx - 1] and col_mass[vx] <= col_mass[vx + 1]:
                        mp = min(float(np.max(col_mass[max(x0_c, vx - peak_w):vx])), float(np.max(col_mass[vx + 1:min(x1_c, vx + peak_w + 1)])))
                        if mp > 0.4 and (col_mass[vx] / mp) <= 0.48 and np.sum(cm[:, vx]) <= 0.50 * ppm:
                            cand_v.append(vx)
                kept_v: List[int] = []
                for vx in sorted(cand_v, key=lambda v: col_mass[v]):
                    if all(abs(vx - kv) >= min_pitch for kv in kept_v):
                        kept_v.append(vx)
                kept_v.sort()
                if kept_v:
                    cur_cm = cm.copy()
                    for vx in kept_v:
                        seam = GlyphSegmenter._min_energy_seam(cur_cm, vx, window=max(2, int(round(0.22 * ppm))))
                        left_m = np.zeros_like(cur_cm)
                        for ry in range(H):
                            left_m[ry, :seam[ry]] = cur_cm[ry, :seam[ry]]
                            cur_cm[ry, :seam[ry]] = False
                        if int(np.sum(left_m)) >= min_speck_px:
                            work_regions.append(left_m)
                    if int(np.sum(cur_cm)) >= min_speck_px:
                        work_regions.append(cur_cm)
                    continue
            work_regions.append(cm)

        if len(work_regions) > 1:
            substantive = [
                rm for rm in work_regions
                if (int(np.ptp(np.where(rm)[0])) + 1) * mm_per_px >= 0.45
                or (int(np.ptp(np.where(rm)[1])) + 1) * mm_per_px >= 0.45
            ]
            if substantive:
                work_regions = substantive

        work_regions.sort(key=lambda rm: float(np.min(np.where(rm)[1])))
        word_strokes = []
        for reg_idx, reg_m in enumerate(work_regions):
            ys_r, xs_r = np.where(reg_m)
            ry0, ry1 = int(ys_r.min()), int(ys_r.max()) + 1
            rx0, rx1 = int(xs_r.min()), int(xs_r.max()) + 1
            sub_m = reg_m[ry0:ry1, rx0:rx1]
            reg_span_mm = max((rx1 - rx0) * mm_per_px, (ry1 - ry0) * mm_per_px)
            budget = max(2, min(5, int(round(reg_span_mm / 0.85)) + 1))
            sts = self.cal_tracker.extract_calligraphic_ductus(sub_m, single_stroke_mode=False, max_strokes=budget, scale_calib=scale_calib)
            for s in sts:
                w_pts = [(round(p[0] + ry0, 2), round(p[1] + rx0, 2), p[2]) for p in s.get("points", [])]
                arc_mm = CalligraphicVectorizer._polyline_arc_mm(w_pts, mm_per_px)
                if s.get("is_impact", False) or len(w_pts) <= 2 or arc_mm < 0.25:
                    continue
                ws = self._build_word_stroke(w_pts, len(word_strokes), reg_idx, ppm, is_impact=False, is_diacritic=False, is_loop=bool(s.get("is_loop")), is_stem=bool(s.get("is_stem")))
                word_strokes.append(ws)

        return {"word_strokes": word_strokes, "ink_field": ink_field, "support_mask": support_mask, "holes_mask": holes_mask, "serafini_gestemes": []}

    def _build_word_stroke(
        self,
        w_pts: List[Tuple[float, float, float]],
        order_idx: int,
        group_idx: int,
        ppm: float,
        is_impact: bool = False,
        is_diacritic: bool = False,
        is_loop: bool = False,
        is_stem: bool = False,
    ) -> Dict[str, Any]:
        mm_per_px = 1.0 / max(1e-4, ppm)
        arc_mm = 0.0 if is_impact else CalligraphicVectorizer._polyline_arc_mm(w_pts, mm_per_px)
        mean_w = float(np.mean([p[2] for p in w_pts])) if w_pts else 0.42 * ppm
        return {
            "stroke_id": f"fg_s{order_idx:02d}",
            "order_index": order_idx,
            "region_id": group_idx,
            "body_group_id": group_idx,
            "points": w_pts,
            "length": 0.0 if is_impact else float(len(w_pts)),
            "length_mm": round(arc_mm, 3),
            "start": (w_pts[0][0], w_pts[0][1]),
            "end": (w_pts[-1][0], w_pts[-1][1]),
            "nib_angle_deg": self.nib_angle_deg,
            "mean_width": round(mean_w, 2),
            "mean_width_mm": round(mean_w * mm_per_px, 3),
            "is_impact": bool(is_impact),
            "is_dot": bool(is_impact),
            "is_diacritic": bool(is_diacritic),
            "is_loop": bool(is_loop),
            "is_stem": bool(is_stem),
            "px_per_mm": ppm,
        }
