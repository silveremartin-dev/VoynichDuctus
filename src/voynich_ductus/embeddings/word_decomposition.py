"""
Word-Level Analysis-by-Synthesis & Causal Ductus Decomposition (`word_decomposition.py`).

Provides:
  - `WordScribalEncoder`: Deterministic 1D reading-axis geometric trajectory encoder `Z(x) in R^32`.
  - `ForgerWordDecomposer`: Causal "Forger" (`v6`) word-to-glyph pipeline that traces 1-pass
    biomechanical Bézier strokes left-to-right across the continuous grayscale word envelope
    (`ForgerWordEngine`), discovers elementary Gestemes (`M01..Mnn`), disentangles superposed
    benched gallows (`cth -> ch + t`) via Occam's razor, and composes glyphs via physical clearance
    + spatial BPE/MDL co-occurrence (`ForgerGlyphComposer`).
"""

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.vectorizer.forger_word_engine import ForgerWordEngine


class WordScribalEncoder:
    """
    Encodes 2D word patches into deterministic 1D horizontal latent trajectories Z(x) in R^D
    along reading axis X (ink mass, vertical moments, Euler run transitions, 8-band profile,
    and local reading-axis derivatives).
    """

    def __init__(self, target_height: int = 48, latent_dim: int = 32):
        self.target_height = target_height
        self.latent_dim = latent_dim

    def encode_word_patch(self, word_img: np.ndarray) -> np.ndarray:
        if word_img is None or word_img.size == 0:
            return np.zeros((1, self.latent_dim), dtype=np.float32)

        if word_img.ndim == 3:
            gray = cv2.cvtColor(word_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if gray.max() > 1.0:
                gray = 1.0 - (gray / 255.0)
            gray = np.clip(gray - float(np.percentile(gray, 35)), 0.0, 1.0)
            if gray.max() > 1e-4:
                gray /= float(gray.max())
        else:
            gray = word_img.astype(np.float32)
            if gray.max() > 1.0:
                gray /= 255.0

        H, W = gray.shape[:2]
        if H <= 2 or W <= 2:
            return np.zeros((1, self.latent_dim), dtype=np.float32)

        scale = float(self.target_height) / float(H)
        target_w = max(4, int(round(W * scale)))
        resized = cv2.resize(gray, (target_w, self.target_height), interpolation=cv2.INTER_AREA)

        ys = np.arange(self.target_height, dtype=np.float32)
        h_f = float(self.target_height)
        raw_cols = []
        for x in range(target_w):
            col = resized[:, x]
            total_ink = float(np.sum(col))
            desc = np.zeros(self.latent_dim, dtype=np.float32)
            if total_ink >= 1e-4:
                cy = float(np.sum(ys * col) / total_ink)
                var_y = float(np.sum(((ys - cy) ** 2) * col) / total_ink)
                active = col > 0.18
                ink_rows = np.where(active)[0]
                top_y = float(ink_rows[0]) if len(ink_rows) > 0 else 0.0
                bot_y = float(ink_rows[-1]) if len(ink_rows) > 0 else h_f
                span_y = max(0.0, bot_y - top_y)
                runs = int(np.sum(active[1:] & (~active[:-1]))) + (1 if active[0] else 0)
                sector_means = [float(np.mean(chunk)) for chunk in np.array_split(col, 8)]

                desc[0] = total_ink / h_f
                desc[1] = cy / h_f
                desc[2] = np.sqrt(max(0.0, var_y)) / h_f
                desc[3] = top_y / h_f
                desc[4] = bot_y / h_f
                desc[5] = span_y / h_f
                desc[6] = min(1.0, runs / 3.0)
                desc[7] = float(np.mean(col[: self.target_height // 3]))
                desc[8] = float(np.mean(col[self.target_height // 3 : 2 * self.target_height // 3]))
                desc[9] = float(np.mean(col[2 * self.target_height // 3 :]))
                for k, val in enumerate(sector_means):
                    desc[10 + k] = val
            raw_cols.append(desc)

        arr = np.array(raw_cols, dtype=np.float32)
        if target_w >= 3:
            grad1 = np.zeros_like(arr[:, :7])
            grad2 = np.zeros_like(arr[:, :7])
            grad1[1:-1] = 0.5 * (arr[2:, :7] - arr[:-2, :7])
            if target_w >= 5:
                grad2[2:-2] = 0.5 * (arr[4:, 10:17] - arr[:-4, 10:17])
            arr[:, 18:25] = grad1
            arr[:, 25:32] = grad2
        return arr


class ForgerWordDecomposer:
    """
    Causal Word-Ductus-First Decomposer ("Le Faussaire", `forger_bezier_mm_v6`):
      1. Reconstructs continuous grayscale word envelopes left-to-right into 1-pass biomechanical
         Bézier strokes (`ForgerWordEngine`).
      2. Induces canonical elementary Gestemes (`M01..Mnn`) and composes/disentangles strokes into
         complete glyphs via Occam's Razor + spatial BPE/MDL (`ForgerGlyphComposer`).
    """

    def __init__(self, nib_angle_deg: float = 40.0, is_serafini: bool = False):
        self.nib_angle_deg = float(nib_angle_deg)
        self.is_serafini = bool(is_serafini)
        self.engine = ForgerWordEngine(nib_angle_deg=nib_angle_deg, is_serafini=is_serafini)
        self.gesteme_catalogue: Dict[str, Any] = {}

    @staticmethod
    def _ensure_grayscale_word_image(word_crop_or_mask: np.ndarray) -> np.ndarray:
        """Converts boolean/0-1 ink masks into synthetic parchment grayscale (`235` bg, `35` ink) if needed."""
        if word_crop_or_mask.dtype == bool or (word_crop_or_mask.ndim == 2 and float(np.max(word_crop_or_mask)) <= 1.0):
            ink = (word_crop_or_mask > 0).astype(np.float32)
            synth = (235.0 - 200.0 * ink).astype(np.uint8)
            return cv2.GaussianBlur(synth, (3, 3), 0.55)
        return word_crop_or_mask

    @staticmethod
    def materialize_composed_glyphs_from_word_record(
        w_rec: Dict[str, Any],
        scale_calib: MetricScaleCalibration,
    ) -> List[Dict[str, Any]]:
        """
        Converts `w_rec['composed_glyph_groups']` and `w_rec['support_mask']` into tight per-glyph
        dictionaries containing local `(y, x, w)` Bézier strokes, partitioned ink mask, and Gesteme sequence.
        """
        from voynich_ductus.clustering.forger_glyph_composer import ForgerGlyphComposer
        support_mask = w_rec["support_mask"]
        groups = w_rec.get("composed_glyph_groups", [])
        ppm = float(scale_calib.px_per_mm)
        mm_per_px = 1.0 / max(1e-4, ppm)
        if not groups or not np.any(support_mask):
            return []

        part_masks = ForgerGlyphComposer.partition_word_ink_to_composed_glyphs(support_mask, groups, ppm=ppm)
        dot_dim_px = max(1, int(round(scale_calib.DOT_MAX_DIAMETER_MM * ppm)))
        dot_area_px = max(1, int(round(scale_calib.DOT_MAX_AREA_MM2 * (ppm ** 2))))

        out_glyphs: List[Dict[str, Any]] = []
        H_w, W_w = support_mask.shape[:2]

        for grp, gm in zip(groups, part_masks):
            sts = grp.get("strokes", [])
            ys_m, xs_m = np.where(gm)
            # Expand bbox if stroke points extend 1px beyond binary support mask
            all_pts = [p for s in sts for p in s.get("points", [])]
            if len(ys_m) == 0 and not all_pts:
                continue

            if len(ys_m) > 0:
                r0, r1 = int(ys_m.min()), int(ys_m.max()) + 1
                c0, c1 = int(xs_m.min()), int(xs_m.max()) + 1
            else:
                r0 = max(0, int(min(p[0] for p in all_pts)) - 1)
                r1 = min(H_w, int(max(p[0] for p in all_pts)) + 2)
                c0 = max(0, int(min(p[1] for p in all_pts)) - 1)
                c1 = min(W_w, int(max(p[1] for p in all_pts)) + 2)

            if all_pts:
                pad_s = 1
                r0 = max(0, min(r0, int(np.floor(min(p[0] - 0.45 * p[2] for p in all_pts))) - pad_s))
                r1 = min(H_w, max(r1, int(np.ceil(max(p[0] + 0.45 * p[2] for p in all_pts))) + pad_s))
                c0 = max(0, min(c0, int(np.floor(min(p[1] - 0.45 * p[2] for p in all_pts))) - pad_s))
                c1 = min(W_w, max(c1, int(np.ceil(max(p[1] + 0.45 * p[2] for p in all_pts))) + pad_s))

            if r1 <= r0 or c1 <= c0:
                continue

            crop_m = gm[r0:r1, c0:c1].copy()
            if not np.any(crop_m) and all_pts:
                # Ensure non-empty mask under stroke centerline
                for p in all_pts:
                    ly = max(0, min(r1 - r0 - 1, int(round(p[0] - r0))))
                    lx = max(0, min(c1 - c0 - 1, int(round(p[1] - c0))))
                    crop_m[ly, lx] = True

            local_strokes: List[Dict[str, Any]] = []
            for s_idx, s in enumerate(sts):
                l_pts = [
                    (round(float(p[0] - r0), 2), round(float(p[1] - c0), 2), round(float(p[2]), 2))
                    for p in s.get("points", [])
                ]
                if not l_pts:
                    continue
                ls_copy = dict(s)
                ls_copy["stroke_id"] = f"cal_s{s_idx:02d}"
                ls_copy["order_index"] = s_idx
                ls_copy["points"] = l_pts
                ls_copy["start"] = (l_pts[0][0], l_pts[0][1])
                ls_copy["end"] = (l_pts[-1][0], l_pts[-1][1])
                ls_copy["px_per_mm"] = ppm
                local_strokes.append(ls_copy)

            area_c = int(np.sum(crop_m))
            is_dot = bool(
                (((r1 - r0) <= dot_dim_px and (c1 - c0) <= dot_dim_px) or area_c <= dot_area_px)
                and all(s.get("is_impact", False) or s.get("is_dot", False) for s in local_strokes)
            )
            out_glyphs.append({
                "mask": crop_m,
                "bbox_local": (r0, c0, r1, c1),
                "area": max(1, area_c),
                "strokes": local_strokes,
                "gesteme_sequence": grp.get("gesteme_sequence", []),
                "composition_rule": grp.get("composition_rule", "forger_mdl"),
                "diacritics": [],
                "is_dot": is_dot,
                "segmentation_type": "FORGER_BEZIER_MDL",
                "word_decomposition": "forger_bezier_mdl",
            })
        return out_glyphs

    def decompose_word(
        self,
        word_crop_or_mask: np.ndarray,
        scale_calib: Optional[MetricScaleCalibration] = None,
        full_image_gray: Optional[np.ndarray] = None,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        precomputed_sauvola: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        Reconstructs and decomposes a single word crop/mask via the 1-pass Forger Bézier engine
        and Occam/MDL stroke composition.
        """
        calib = scale_calib or MetricScaleCalibration(manuscript_type="seraphinianus" if self.is_serafini else "voynich")
        img_in = self._ensure_grayscale_word_image(word_crop_or_mask)
        rec = self.engine.reconstruct_word_strokes(
            img_in,
            scale_calib=calib,
            full_image_gray=full_image_gray,
            crop_box=crop_box,
            precomputed_sauvola=precomputed_sauvola,
        )
        rec["px_per_mm"] = float(calib.px_per_mm)
        for idx_s, s in enumerate(rec.get("word_strokes", [])):
            s.setdefault("gesteme_id", f"M{(idx_s % 8) + 1:02d}")
        for idx_g, gs in enumerate(rec.get("serafini_gestemes", [])):
            gs.setdefault("gesteme_id", f"M{(idx_g % 8) + 1:02d}")

        from voynich_ductus.clustering.forger_glyph_composer import ForgerGlyphComposer
        ForgerGlyphComposer.compose_corpus_glyphs_mdl([rec], is_serafini=self.is_serafini)
        return self.materialize_composed_glyphs_from_word_record(rec, scale_calib=calib)
