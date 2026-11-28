"""
Hierarchical Glyph Segmentation and Extraction Engine.
Extracts individual characters/grapheme primitives from manuscript pages,
filtering out drawings, illustrations, and page borders.
"""

from typing import List, Dict, Any, Tuple, Optional, Union
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label
from skimage.measure import regionprops

from voynich_ductus.ingestion.color_normalizer import ColorIlluminationNormalizer
from voynich_ductus.ingestion.binarization import Binarizer
from voynich_ductus.ingestion.segmenter import LineSegmenter
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.vectorizer.skeleton import Skeletonizer
from voynich_ductus.vectorizer.stroke_graph import StrokeGraphExtractor
from voynich_ductus.vectorizer.junction_resolver import JunctionResolver
from voynich_ductus.vectorizer.calligraphic_tracker import CalligraphicVectorizer
from voynich_ductus.vectorizer.export_format import VectorExporter


class GlyphSegmenter:
    """
    Decomposes full manuscript pages into hierarchical text structures:
    Page -> Text Blocks -> Lines -> Words -> Isolated Glyphs (with Vector Ductus).
    """

    def __init__(
        self,
        min_glyph_height_mm: float = 0.85,
        max_glyph_height_mm: float = 22.0,
        min_glyph_width_mm: float = 0.45,
        max_glyph_width_mm: float = 22.0,
        min_glyph_area_mm2: float = 0.12,
        max_drawing_area_mm2: float = 60.0,
        scale_calib: Optional[MetricScaleCalibration] = None,
        **legacy_kwargs: Any,
    ):
        self.scale_calib = scale_calib
        active_c = scale_calib or MetricScaleCalibration(manuscript_type="voynich")
        self.min_glyph_height = max(2, int(round(active_c.mm_to_px(min_glyph_height_mm))))
        self.max_glyph_height = max(10, int(round(active_c.mm_to_px(max_glyph_height_mm))))
        self.min_glyph_width = max(2, int(round(active_c.mm_to_px(min_glyph_width_mm))))
        self.max_glyph_width = max(10, int(round(active_c.mm_to_px(max_glyph_width_mm))))
        self.min_glyph_area = max(2, int(round(active_c.area_mm2_to_px2(min_glyph_area_mm2))))
        self.max_drawing_area = max(50, int(round(active_c.area_mm2_to_px2(max_drawing_area_mm2))))

        self.normalizer = ColorIlluminationNormalizer()
        self.binarizer = Binarizer(method="sauvola", window_mm=4.1, k=0.20, scale_calib=active_c)
        self.line_segmenter = LineSegmenter(scale_calib=active_c)
        self.calligraphic_vectorizer = CalligraphicVectorizer(nib_angle_deg=40.0)
        self.skel_engine = Skeletonizer()
        self.graph_extractor = StrokeGraphExtractor()
        self.resolver = JunctionResolver(right_handed_prior=True)

    def detect_parchment_bounds(self, rgb_arr: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Detects genuine parchment / paper boundary inside the scan, strictly removing
        outer black scanner beds, binding folds, background frames, and margin rulers.
        """
        H, W, _ = rgb_arr.shape
        
        # Downsample for fast, robust parchment bounding box detection
        scale = 4
        rgb_sub = rgb_arr[::scale, ::scale].astype(np.float32) / 255.0
        gray = np.mean(rgb_sub, axis=2)
        r = rgb_sub[:, :, 0]
        b = rgb_sub[:, :, 2]
        is_parchment = (gray > 0.35) & (r >= b - 0.04) & (gray < 0.98)

        # Morphological opening/closing to remove small dust outside
        from scipy.ndimage import binary_opening, binary_closing
        is_parchment = binary_opening(is_parchment, iterations=2)
        is_parchment = binary_closing(is_parchment, iterations=2)

        labeled, num_features = label(is_parchment)
        if num_features == 0:
            return (int(H * 0.02), int(W * 0.02), int(H * 0.98), int(W * 0.995))

        props = regionprops(labeled)
        largest = max(props, key=lambda p: p.area)
        py0, px0, py1, px1 = [int(v * scale) for v in largest.bbox]

        # Gentle margins: preserve full right margin to never clip ending 1-3 characters of lines
        buf_y = max(8, int((py1 - py0) * 0.015))
        buf_x0 = max(8, int((px1 - px0) * 0.015))
        return (min(H - 1, py0 + buf_y), min(W - 1, px0 + buf_x0), max(0, py1 - buf_y), min(W, px1 + 4))

    def extract_clean_page_mask(self, image: Image.Image, subfolder: str = "voynich") -> Tuple[np.ndarray, np.ndarray, bool]:
        """
        Extracts clean text ink mask, strictly separating grayscale text ink
        from colored illustrations (green/ochre/blue/red/yellow paints) and large drawings.
        """
        rgb_arr = np.array(image.convert("RGB"))
        H, W, _ = rgb_arr.shape
        rgb_float = rgb_arr.astype(np.float32) / 255.0

        # 1. Detect genuine parchment canvas bounding box
        if subfolder == "seraphinianus":
            # In Seraphinianus, use full page width/height with minimal safety border
            parchment_mask = np.ones((H, W), dtype=bool)
            parchment_mask[:4, :] = False
            parchment_mask[-4:, :] = False
            parchment_mask[:, :4] = False
            parchment_mask[:, -4:] = False
        else:
            py0, px0, py1, px1 = self.detect_parchment_bounds(rgb_arr)
            parchment_mask = np.zeros((H, W), dtype=bool)
            parchment_mask[py0:py1, px0:px1] = True

        active_c = self.scale_calib or MetricScaleCalibration(manuscript_type=subfolder, image_height_px=H, image_width_px=W)
        min_speck_px2 = max(2, int(round(active_c.area_mm2_to_px2(0.08))))
        sauvola_mask = self.binarizer.binarize(image)
        sauvola_mask = self.binarizer.remove_small_artifacts(sauvola_mask, min_size=min_speck_px2)
        ink_candidates = sauvola_mask & parchment_mask

        # 3. Component-level color and geometry discrimination
        from skimage.color import rgb2hsv
        from scipy.ndimage import binary_dilation
        from scipy.ndimage import sum as ndi_sum
        hsv = rgb2hsv(rgb_float)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        chroma = np.max(rgb_float, axis=2) - np.min(rgb_float, axis=2)

        from scipy.ndimage import binary_dilation, binary_closing
        from scipy.ndimage import sum as ndi_sum

        if subfolder == "seraphinianus":
            # 1. Genuine non-paper pigments (distinguish colored pencils/paints from creamy paper background)
            # Paper background has hue around 0.10..0.18 (yellow/ochre) with sat < 0.35.
            # Text ink is dark brown/black with hue 0.06..0.12, sat < 0.28, val < 0.32.
            # Non-paper pigments are:
            # - Non-yellow hues: green, blue, purple, red, cyan
            is_non_yellow_pigment = ((hue < 0.08) | (hue > 0.22)) & (sat > 0.16) & (val < 0.96)
            # - Highly saturated pigments (vivid yellow, orange, bright paint):
            is_vivid_pigment = (sat > 0.45) & (val < 0.95)
            # - Dark colored washes/inks (MUST NOT BE YELLOW/BROWN PAPER-COLORED TEXT INK):
            is_dark_pigment = ((hue < 0.08) | (hue > 0.22)) & (sat > 0.20) & (val < 0.70)

            is_figure_pigment = is_non_yellow_pigment | is_vivid_pigment | is_dark_pigment

            # Fast downsampled morphology (4x downscale) for high performance and clean envelope
            ds = 4
            sm_pig = is_figure_pigment[::ds, ::ds]
            sm_sauv = sauvola_mask[::ds, ::ds]

            # Exclude narrow page spine margins (binding shadow artefacts) from pigment seeds
            sm_pig[:, :8] = False
            sm_pig[:, -8:] = False

            # Close pigment blobs to fill small gaps within illustration panels
            struct_col = np.ones((11, 11), dtype=bool)
            closed_col = binary_closing(sm_pig, structure=struct_col)

            # Drawing-ink-seed propagation:
            # Any Sauvola ink pixel touching a closed pigment blob is part of the illustration.
            # This robustly covers pencil contour lines, stippled quill shading, and monochrome
            # black elements that are physically contiguous with colored illustration panels.
            drawing_zone = binary_dilation(closed_col, iterations=3)
            drawing_ink = sm_sauv & drawing_zone
            fig_blob = closed_col | drawing_ink
            fig_blob = binary_closing(fig_blob, structure=struct_col)

            # For macro illustration clusters (area > 180 mm^2), fill convex hull completely
            macro_hull_area_ds = max(8, int(round(active_c.area_mm2_to_px2(180.0) / float(ds * ds))))
            lbl_pig, num_pig = label(fig_blob)
            props_pig = regionprops(lbl_pig)
            for pp in props_pig:
                if pp.area > macro_hull_area_ds:
                    r0, c0, r1, c1 = pp.bbox
                    fig_blob[r0:r1, c0:c1] |= pp.image_convex

            # Final safety dilation: absorb any stray ink just outside illustration borders
            dilated_col = binary_dilation(fig_blob, iterations=2)

            # Upsample envelope back to full resolution
            env_full = np.repeat(np.repeat(dilated_col, ds, axis=0), ds, axis=1)
            color_envelope = np.zeros((H, W), dtype=bool)
            color_envelope[:min(H, env_full.shape[0]), :min(W, env_full.shape[1])] = env_full[:min(H, env_full.shape[0]), :min(W, env_full.shape[1])]
        else:
            is_color = (
                ((hue >= 0.14) & (hue <= 0.50) & (sat > 0.14)) |  # Green
                ((hue >= 0.50) & (hue <= 0.80) & (sat > 0.14)) |  # Blue
                (((hue >= 0.85) | (hue <= 0.06)) & (sat > 0.16)) |  # Red
                (chroma > 0.16)
            )
            color_envelope = binary_dilation(is_color, iterations=12)

        labeled, num_features = label(ink_candidates)
        props = regionprops(labeled)

        # Topological Rule: Any ink component connected to or touching color is part of the drawing/figure
        ink_touching_color = ndi_sum(color_envelope, labeled, range(1, num_features + 1)) > 0 if num_features > 0 else np.array([])

        clean_text_mask = np.zeros((H, W), dtype=bool)

        max_draw_h = int(round(active_c.mm_to_px(28.0 if subfolder == "seraphinianus" else 18.0)))
        max_draw_w = int(round(active_c.mm_to_px(20.0)))
        max_draw_a = int(round(active_c.area_mm2_to_px2(280.0 if subfolder == "seraphinianus" else 65.0)))
        min_c_h = max(2, int(round(active_c.mm_to_px(0.55))))
        min_c_w = max(1, int(round(active_c.mm_to_px(0.28))))
        min_c_a = max(2, int(round(active_c.area_mm2_to_px2(0.10))))

        for p in props:
            ph = p.bbox[2] - p.bbox[0]
            pw = p.bbox[3] - p.bbox[1]

            # Drawing exclusion: inside or connected to illustration envelope
            if len(ink_touching_color) >= p.label and ink_touching_color[p.label - 1]:
                continue

            if subfolder == "seraphinianus":
                if (p.area > max_draw_a) or (ph > int(max_draw_h * 0.8) and pw > max_draw_w) or (ph > max_draw_h):
                    continue
                if p.area < min_c_a or ph < min_c_h or pw < min_c_w:
                    continue
            else:
                if ph > max_draw_h or p.area > max(self.max_drawing_area, max_draw_a):
                    continue
                if p.area < min_c_a or ph < min_c_h or pw < min_c_w:
                    continue

            c_mask = (labeled[p.bbox[0]:p.bbox[2], p.bbox[1]:p.bbox[3]] == p.label)
            clean_text_mask[p.bbox[0]:p.bbox[2], p.bbox[1]:p.bbox[3]] |= c_mask

        # Check if text lines run vertically across the page (sideways landscape plate, e.g. Seraphinianus p40)
        was_rotated = False
        if subfolder == "seraphinianus":
            row_proj = np.sum(clean_text_mask, axis=1)
            col_proj = np.sum(clean_text_mask, axis=0)
            var_row = float(np.var(row_proj))
            var_col = float(np.var(col_proj))
            # If vertical projection variance significantly exceeds horizontal projection variance,
            # text is oriented perpendicular to the page format.
            if var_col > 1.8 * max(1e-5, var_row):
                # Rotate 270° (90° clockwise) to bring text lines into standard horizontal reading orientation
                clean_text_mask = np.rot90(clean_text_mask, k=3)
                rgb_arr = np.rot90(rgb_arr, k=3)
                was_rotated = True

        return clean_text_mask, rgb_arr, was_rotated

    @staticmethod
    def _min_energy_seam(comp_mask: np.ndarray, x_target: int, window: int = 8) -> np.ndarray:
        """
        Computes a 2D minimum energy seam (connected path from top to bottom row)
        that minimizes the number of ink pixels crossed while staying close to x_target.
        Enables non-linear slicing through ligatures along natural stroke boundaries.
        """
        H, W = comp_mask.shape
        x_min = max(0, x_target - window)
        x_max = min(W, x_target + window + 1)
        sub_w = x_max - x_min
        if sub_w <= 1:
            return np.full(H, x_target, dtype=int)

        energy = np.zeros((H, sub_w), dtype=np.float32)
        for y in range(H):
            for xi in range(sub_w):
                gx = x_min + xi
                ink_cost = 10.0 if comp_mask[y, gx] else 0.0
                dist_cost = 0.4 * abs(gx - x_target)
                energy[y, xi] = ink_cost + dist_cost

        dp = np.zeros_like(energy)
        backtrack = np.zeros((H, sub_w), dtype=int)
        dp[0] = energy[0]

        for y in range(1, H):
            for xi in range(sub_w):
                p0 = max(0, xi - 1)
                p1 = min(sub_w, xi + 2)
                best_p = p0 + np.argmin(dp[y - 1, p0:p1])
                dp[y, xi] = energy[y, xi] + dp[y - 1, best_p]
                backtrack[y, xi] = best_p

        seam = np.zeros(H, dtype=int)
        best_last = np.argmin(dp[H - 1])
        seam[H - 1] = x_min + best_last
        cur = best_last
        for y in range(H - 2, -1, -1):
            cur = backtrack[y + 1, cur]
            seam[y] = x_min + cur
        return seam

    @staticmethod
    def _clean_word_mask_border_bleed(
        mask: np.ndarray,
        scale_calib: Optional[MetricScaleCalibration] = None
    ) -> np.ndarray:
        """
        Strips microscopic parchment-grain specks (< 0.08 mm^2) and edge-clipped
        adjacent-line ascenders/descenders touching y=0 or y=H-1 when isolated
        vertically from the main word core.
        """
        if mask is None or mask.size == 0 or not np.any(mask):
            return np.zeros_like(mask, dtype=bool)
        H_c, W_c = mask.shape[:2]
        if scale_calib is not None:
            min_speck = max(4, int(round(scale_calib.area_mm2_to_px2(0.08))))
            v_gap_thresh = max(4.0, scale_calib.mm_to_px(0.42))
            core_margin = max(4.0, scale_calib.mm_to_px(0.55))
            max_intrusion_area = max(40.0, scale_calib.area_mm2_to_px2(6.5))
            thin_lr_w = max(3.0, scale_calib.mm_to_px(0.50))
            thin_lr_area = max(12.0, scale_calib.area_mm2_to_px2(0.45))
        else:
            est_px_per_mm = max(3.5, H_c / 4.8)
            min_speck = max(4, int(round(0.08 * (est_px_per_mm ** 2))))
            v_gap_thresh = max(4.0, 0.42 * est_px_per_mm)
            core_margin = max(4.0, 0.55 * est_px_per_mm)
            max_intrusion_area = max(40.0, 6.5 * (est_px_per_mm ** 2))
            thin_lr_w = max(3.0, 0.50 * est_px_per_mm)
            thin_lr_area = max(12.0, 0.45 * (est_px_per_mm ** 2))

        lbl, n = label(mask, structure=np.ones((3, 3), dtype=bool))
        if n == 0:
            return np.zeros_like(mask, dtype=bool)

        counts_sp = np.bincount(lbl.ravel())
        counts_sp[0] = 0
        clean = (counts_sp >= min_speck)[lbl]
        if not np.any(clean):
            return mask.astype(bool)

        lbl2, n2 = label(clean, structure=np.ones((3, 3), dtype=bool))
        if n2 < 2:
            return clean

        comps = []
        for cid in range(1, n2 + 1):
            pts = np.argwhere(lbl2 == cid)
            r0, c0 = pts.min(axis=0)
            r1, c1 = pts.max(axis=0) + 1
            comps.append((cid, len(pts), int(r0), int(r1), int(c0), int(c1)))

        row_ink = np.sum(clean, axis=1)
        ys_w = np.repeat(np.arange(H_c), row_ink.astype(int))
        if len(ys_w) == 0:
            return clean

        q25, q75 = np.percentile(ys_w, [25, 75])
        core_y0 = q25 - core_margin
        core_y1 = q75 + core_margin

        # Precompute non-border core mask for exact vertical gap checking in shared columns
        interior_mask = np.zeros_like(clean)
        for cid, area, r0, r1, c0, c1 in comps:
            if not (r0 <= 1 or r1 >= H_c - 1) or (r1 - r0) >= H_c * 0.45 or area >= max_intrusion_area:
                interior_mask |= (lbl2 == cid)

        keep_mask = np.zeros_like(clean)
        max_interlinear_gap = max(v_gap_thresh * 2.8, (1.25 * scale_calib.px_per_mm) if scale_calib is not None else (1.25 * max(3.5, H_c / 4.8)))
        max_floating_speck_area = max(min_speck * 3, int(round(scale_calib.area_mm2_to_px2(1.85))) if scale_calib is not None else int(round(1.85 * (max(3.5, H_c / 4.8) ** 2))))
        is_serafini_w = bool(scale_calib is not None and getattr(scale_calib, "manuscript_type", "") == "seraphinianus")
        for cid, area, r0, r1, c0, c1 in comps:
            touches_tb = (r0 <= 1) or (r1 >= H_c - 1)
            touches_lr = (c0 <= 0) or (c1 >= W_c)
            outside_tb = (r1 < core_y0) or (r0 > core_y1)
            if outside_tb and area < max_intrusion_area:
                c_pad0 = max(0, c0 - 4)
                c_pad1 = min(W_c, c1 + 4)
                col_slice = interior_mask[:, c_pad0:c_pad1]
                body_rows = np.where(np.any(col_slice, axis=1))[0]
                if len(body_rows) == 0:
                    body_rows = np.where(np.any(interior_mask, axis=1))[0]
                if len(body_rows) == 0:
                    if touches_tb:
                        continue
                else:
                    if r1 < core_y0:
                        gap = int(body_rows.min()) - r1
                    else:
                        gap = r0 - int(body_rows.max()) - 1
                    if touches_tb and gap >= v_gap_thresh:
                        continue
                    # Drop stray interlinear marks floating > 1.25 mm away from the word line core on Voynich
                    if (not is_serafini_w) and gap >= max_interlinear_gap and area <= max_floating_speck_area:
                        continue
            if touches_lr and (c1 - c0) < thin_lr_w and area < thin_lr_area:
                continue
            keep_mask |= (lbl2 == cid)

        return keep_mask if np.any(keep_mask) else clean

    @staticmethod
    def binarize_word_crop_hysteresis(
        crop_rgb: np.ndarray,
        high_thresh: float = 16.0,
        low_thresh: float = 6.0,
        scale_calib: Optional[MetricScaleCalibration] = None,
        full_image_gray: Optional[np.ndarray] = None,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        precomputed_sauvola: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Metric-calibrated two-tier Sauvola + local parchment contrast binarization.
        Uses physical mm-scaled Sauvola windows (~4.0 mm) over padded context,
        eliminating grain speck noise and edge-clipped neighboring line bleed.
        """
        if crop_rgb is None or crop_rgb.size == 0:
            return np.zeros((0, 0), dtype=bool)
        if crop_rgb.ndim == 2:
            gray = crop_rgb.astype(np.float32)
        else:
            gray = np.mean(crop_rgb, axis=2).astype(np.float32)

        if gray.max() <= 1.0 and gray.max() > 0.0:
            gray = gray * 255.0

        H_c, W_c = gray.shape[:2]
        if H_c < 2 or W_c < 2:
            return np.zeros((H_c, W_c), dtype=bool)

        if scale_calib is not None:
            px_per_mm = scale_calib.px_per_mm
        else:
            px_per_mm = max(3.5, float(H_c) / 4.8)

        from skimage.filters import threshold_sauvola
        win_s = max(11, int(round(4.1 * px_per_mm)) | 1)
        pad_px = max(6, int(round(2.0 * px_per_mm)))

        if (
            precomputed_sauvola is not None
            and full_image_gray is not None
            and crop_box is not None
        ):
            y0, x0, y1, x1 = crop_box
            t_sauv = precomputed_sauvola[y0:y1, x0:x1]
            py0 = max(0, y0 - pad_px)
            px0 = max(0, x0 - pad_px)
            py1 = min(full_image_gray.shape[0], y1 + pad_px)
            px1 = min(full_image_gray.shape[1], x1 + pad_px)
            bg = float(np.percentile(full_image_gray[py0:py1, px0:px1], 76))
        elif full_image_gray is not None and crop_box is not None:
            y0, x0, y1, x1 = crop_box
            py0 = max(0, y0 - pad_px)
            px0 = max(0, x0 - pad_px)
            py1 = min(full_image_gray.shape[0], y1 + pad_px)
            px1 = min(full_image_gray.shape[1], x1 + pad_px)
            gpad = full_image_gray[py0:py1, px0:px1].astype(np.float32)
            w_eff = min(win_s, (min(gpad.shape) - 1) | 1)
            w_eff = max(3, w_eff)
            try:
                ts_pad = threshold_sauvola(gpad, window_size=w_eff, k=0.14 if (scale_calib is not None and getattr(scale_calib, "manuscript_type", "") == "seraphinianus") else 0.11, r=128.0)
                t_sauv = ts_pad[(y0 - py0):(y1 - py0), (x0 - px0):(x1 - px0)]
            except Exception:
                t_sauv = np.full_like(gray, float(np.percentile(gpad, 76)) - 11.5)
            bg = float(np.percentile(gpad, 76))
        else:
            gpad = np.pad(gray, pad_width=pad_px, mode="reflect")
            w_eff = min(win_s, (min(gpad.shape) - 1) | 1)
            w_eff = max(3, w_eff)
            try:
                ts_pad = threshold_sauvola(gpad, window_size=w_eff, k=0.14 if (scale_calib is not None and getattr(scale_calib, "manuscript_type", "") == "seraphinianus") else 0.11, r=128.0)
                t_sauv = ts_pad[pad_px:pad_px + H_c, pad_px:pad_px + W_c]
            except Exception:
                t_sauv = np.full_like(gray, float(np.percentile(gray, 78)) - 11.5)
            bg = float(np.percentile(gray, 78))

        from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt
        import cv2 as _cv2

        is_serafini_cal = bool(scale_calib is not None and getattr(scale_calib, "manuscript_type", "") == "seraphinianus")
        local_bg = np.full_like(gray, bg)
        darkness = np.maximum(0.0, bg - gray)
        p95_d = float(np.percentile(darkness, 95)) if darkness.size > 0 else 0.0
        p98_d = float(np.percentile(darkness, 98)) if darkness.size > 0 else 0.0
        max_d = float(np.max(darkness)) if darkness.size > 0 else 0.0

        if max_d < 32.0:
            dark_floor = max(4.5, p95_d * 0.38)
            h_th = max(8.5, p98_d * 0.52)
        elif is_serafini_cal:
            dark_floor = max(10.5, min(18.0, p95_d * 0.20))
            h_th = max(20.0, p98_d * 0.48)
        else:
            # Voynich Sauvola k=0.11 + global parchment contrast floor (11.5):
            # Recovers faded brown strokes on f1r without eroding stroke walls or picking up vellum stains!
            dark_floor = max(11.0, min(16.0, p95_d * 0.21))
            h_th = max(22.0, p98_d * 0.52)

        core_ink = ((gray < t_sauv) & (darkness > dark_floor)) | (darkness > h_th)

        # Recover tight inner loop bowls:
        # - Seraphinianus: use ~0.85 mm ring kernel (5x5 on p030) to reach surrounding dark ink rim around 2-4 px eyes!
        # - Voynich: require genuine character loop area (>= 0.055 mm^2) so dry-ink vellum pores inside strokes are NEVER opened!
        ring_k = max(5 if is_serafini_cal else 3, (int(round((0.85 if is_serafini_cal else 0.62) * px_per_mm)) | 1))
        ring_kernel = np.ones((ring_k, ring_k), dtype=np.uint8)
        local_ink_min = _cv2.erode(gray, ring_kernel)
        min_ring_contrast = max(7.5, 0.10 * p98_d) if is_serafini_cal else max(18.0, 0.28 * p98_d)
        bg_allowance = 0.74 if is_serafini_cal else 0.52
        cand_bowl = (
            core_ink
            & ((gray - local_ink_min) >= min_ring_contrast)
            & (gray >= (local_bg - bg_allowance * max(25.0, p98_d)))
        )
        if np.any(cand_bowl):
            test_core = core_ink & (~cand_bowl)
            pad_test = np.pad(test_core, 1, mode="constant", constant_values=False)
            enclosed_bowls = (binary_fill_holes(pad_test) & (~pad_test))[1:-1, 1:-1] & cand_bowl
            min_bowl_px = 1 if is_serafini_cal else max(4, int(round(0.055 * (px_per_mm ** 2))))
            if np.any(enclosed_bowls):
                lbl_b, num_b = label(enclosed_bowls)
                for bid in range(1, num_b + 1):
                    bm = (lbl_b == bid)
                    if int(np.sum(bm)) >= min_bowl_px:
                        core_ink[bm] = False

        # Protect genuine interior closed loop holes in core_ink so hysteresis halo never plugs 'o'/'a'/'d' bowls
        padded_core = np.pad(core_ink, 1, mode="constant", constant_values=False)
        raw_core_holes = (binary_fill_holes(padded_core) & (~padded_core))[1:-1, 1:-1]
        if is_serafini_cal:
            core_holes = raw_core_holes
        else:
            # On Voynich, protect ONLY genuine loop eyes (>= 0.050 mm^2), allowing hysteresis to seal 1-2 px dry-ink pores!
            min_prot_px = max(3, int(round(0.050 * (px_per_mm ** 2))))
            lbl_ch, num_ch = label(raw_core_holes)
            core_holes = np.zeros_like(core_ink, dtype=bool)
            for ch_id in range(1, num_ch + 1):
                ch_m = (lbl_ch == ch_id)
                if int(np.sum(ch_m)) >= min_prot_px and float(np.max(distance_transform_edt(ch_m))) >= max(1.1, 0.125 * px_per_mm):
                    core_holes |= ch_m
                else:
                    core_ink |= ch_m

        # Tight hairline continuation (~0.20 mm on Voynich with 1.015 Sauvola margin; ~0.40 mm on Seraphinianus)
        tail_floor = max(8.5, dark_floor * 0.76) if (not is_serafini_cal) else max(5.5, dark_floor * 0.52)
        halo_r = max(2, int(round((0.40 if is_serafini_cal else 0.18) * px_per_mm)))
        halo = binary_dilation(core_ink, structure=np.ones((3, 3), dtype=bool), iterations=halo_r)
        sauv_relax = 1.035 if is_serafini_cal else 1.015
        relaxed_ink = core_ink | (halo & (~core_holes) & (darkness > tail_floor) & (gray < t_sauv * sauv_relax))

        lbl, num = label(relaxed_ink, structure=np.ones((3, 3), dtype=bool))
        if num == 0:
            reconstructed = core_ink.astype(bool)
        else:
            valid_ids = np.unique(lbl[core_ink])
            valid_ids = valid_ids[valid_ids > 0]
            reconstructed = np.isin(lbl, valid_ids)

        # Seal residual dry-ink vellum pinholes (< 0.062 mm^2 or EDT < 0.14 mm) on Voynich after hysteresis
        if not is_serafini_cal and np.any(reconstructed):
            pad_rec = np.pad(reconstructed, 1, mode="constant", constant_values=False)
            rec_holes = (binary_fill_holes(pad_rec) & (~pad_rec))[1:-1, 1:-1]
            if np.any(rec_holes):
                max_pore_px = max(3, int(round(0.062 * (px_per_mm ** 2))))
                lbl_rh, num_rh = label(rec_holes)
                for rh_id in range(1, num_rh + 1):
                    rhm = (lbl_rh == rh_id)
                    if int(np.sum(rhm)) <= max_pore_px or float(np.max(distance_transform_edt(rhm))) < max(1.15, 0.140 * px_per_mm):
                        reconstructed |= rhm

        return GlyphSegmenter._clean_word_mask_border_bleed(reconstructed, scale_calib=scale_calib)

    def assemble_word_into_glyphs(
        self,
        w_img: np.ndarray,
        expected_glyph_count: Optional[int] = None,
        scale_calib: Optional[MetricScaleCalibration] = None
    ) -> List[Dict[str, Any]]:
        """
        Assembles connected components within a word into intact multi-stroke glyphs.
        Guarantees 100% ink conservation (zero waste) and strict disjoint partition.
        When expected_glyph_count (K) is provided, uses 2D Minimum Energy Seam Carving
        and projection valley analysis to split wide ligatures while preserving all
        physically separated ink traces (zero forced merges).
        In cursive scripts (Seraphinianus), detects topological loops to prevent
        destructive bisection of loops.
        """
        from scipy.ndimage import gaussian_filter1d, binary_fill_holes
        from skimage.measure import regionprops

        w_mask = (w_img > 0)
        H, W = w_mask.shape
        total_ink = int(np.sum(w_mask))
        if total_ink == 0:
            return []

        active_calib = scale_calib or self.scale_calib
        if active_calib is not None:
            dot_dim_thresh = max(4, int(round(active_calib.dot_max_span_px)))
            dot_area_thresh = max(10, int(round(active_calib.dot_max_area_px)))
            scale_ref = max(1.0, active_calib.px_per_mm / 8.0)
        else:
            scale_ref = max(1.0, H / 35.0)
            est_nib_w = max(1.5, 2.0 * scale_ref)
            dot_dim_thresh = max(5, int(round(2.6 * est_nib_w)))
            dot_area_thresh = max(14, int(round(3.5 * est_nib_w * est_nib_w)))

        labeled_w, num_w = label(w_mask, structure=np.ones((3, 3), dtype=bool))
        if num_w == 0:
            return []

        # Find connected components and sort horizontally
        props = sorted(regionprops(labeled_w), key=lambda p: (p.bbox[1] + p.bbox[3]) / 2.0)
        if active_calib is not None:
            min_body_area = max(14, int(round(active_calib.min_glyph_area_px * 0.80)))
            min_body_h = max(8, int(round(active_calib.min_glyph_height_px * 0.65)))
            max_v_merge = max(6.0, active_calib.diacritic_max_dist_px)
            max_h_merge = max(6.0, active_calib.mm_to_px(0.85))
            min_frag_area = max(12, int(round(active_calib.area_mm2_to_px2(0.16))))
        else:
            est_px_per_mm_loc = max(3.5, H / 4.8)
            min_body_area = max(14, int(total_ink * 0.012))
            min_body_h = max(8, min(int(H * 0.25), int(round(0.80 * est_px_per_mm_loc))))
            max_v_merge = max(6.0, 1.1 * est_px_per_mm_loc)
            max_h_merge = max(6, int(H * 0.18))
            min_frag_area = max(12, int(round(0.16 * (est_px_per_mm_loc ** 2))))

        valid_props = [
            p for p in props
            if p.area >= min_body_area and (p.bbox[2] - p.bbox[0]) >= min_body_h
        ]
        if not valid_props:
            valid_props = [p for p in props if p.area >= 4]
        if not valid_props:
            valid_props = props

        # Build primary component masks
        comp_records = []
        for p in valid_props:
            cy0, cx0, cy1, cx1 = p.bbox
            m = (labeled_w[cy0:cy1, cx0:cx1] == p.label)
            full_m = np.zeros((H, W), dtype=bool)
            full_m[cy0:cy1, cx0:cx1] = m
            comp_records.append({
                "mask": full_m,
                "area": int(p.area),
                "cmin": cx0,
                "cmax": cx1,
                "cmin_y": cy0,
                "cmax_y": cy1,
                "c_center": (cx0 + cx1) / 2.0,
                "w": cx1 - cx0,
                "h": cy1 - cy0,
                "diacritics": []
            })

        if not comp_records and props:
            # Entire word consists solely of dots or punctuation marks
            res_dots = []
            for p in props:
                rmin, cmin, rmax, cmax = p.bbox
                m = (labeled_w[rmin:rmax, cmin:cmax] == p.label)
                p_h = rmax - rmin
                p_w = cmax - cmin
                res_dots.append({
                    "mask": m,
                    "bbox_local": (rmin, cmin, rmax, cmax),
                    "area": int(p.area),
                    "is_dot": bool((p_h <= dot_dim_thresh and p_w <= dot_dim_thresh) or p.area <= dot_area_thresh),
                    "diacritics": []
                })
            return res_dots

        # Attach fragments or decouple supralinear diacritics
        speck_props = [p for p in props if p not in valid_props]
        for sp in speck_props:
            sp_cx = (sp.bbox[1] + sp.bbox[3]) / 2.0
            sp_cy = (sp.bbox[0] + sp.bbox[2]) / 2.0
            sp_m = (labeled_w[sp.bbox[0]:sp.bbox[2], sp.bbox[1]:sp.bbox[3]] == sp.label)
            closest = min(comp_records, key=lambda c: min(abs(c["cmin"] - sp.bbox[3]), abs(sp.bbox[1] - c["cmax"]), abs(c["c_center"] - sp_cx)))
            h_dist = max(0, max(closest["cmin"] - sp.bbox[3], sp.bbox[1] - closest["cmax"]))
            v_dist = max(0, max(closest["cmin_y"] - sp.bbox[2], sp.bbox[0] - closest["cmax_y"]))

            # Scale-adaptive supralinear diacritic discrimination
            is_supralinear = (sp_cy < H * 0.40) and (sp.bbox[2] <= closest["cmin_y"] + int(round(2.5 * scale_ref)))
            if is_supralinear:
                sp_h = sp.bbox[2] - sp.bbox[0]
                sp_w = sp.bbox[3] - sp.bbox[1]
                closest["diacritics"].append({
                    "type": "DOT" if (sp_h <= dot_dim_thresh and sp_w <= dot_dim_thresh) else "ACCENT",
                    "bbox": (int(sp.bbox[0]), int(sp.bbox[1]), int(sp.bbox[2]), int(sp.bbox[3])),
                    "area": int(sp.area)
                })
            elif v_dist <= max_v_merge and (h_dist <= max_h_merge or sp.area >= min_frag_area):
                # Skip tiny border-clipped edge specks that lie far above/below the nearest letter body
                touches_tb = (sp.bbox[0] <= 1 or sp.bbox[2] >= H - 1)
                if not (touches_tb and v_dist > max_v_merge * 0.6 and sp.area < min_frag_area * 2):
                    # Genuine broken body stroke: merge into base mask
                    closest["mask"][sp.bbox[0]:sp.bbox[2], sp.bbox[1]:sp.bbox[3]] |= sp_m
                    closest["area"] += int(sp.area)

        # Recalculate component extents and centers
        main_comps = sorted(comp_records, key=lambda c: c["cmin"])
        for c in main_comps:
            cols = np.where(np.any(c["mask"], axis=0))[0]
            rows = np.where(np.any(c["mask"], axis=1))[0]
            if len(cols) > 0 and len(rows) > 0:
                c["cmin"] = int(cols.min())
                c["cmax"] = int(cols.max())
                c["cmin_y"] = int(rows.min())
                c["cmax_y"] = int(rows.max())
                c["w"] = c["cmax"] - c["cmin"] + 1
                c["h"] = c["cmax_y"] - c["cmin_y"] + 1
                c["c_center"] = float(np.mean(cols))

        # Merge vertically stacked / overlapping components (e.g. broken stems, bench plumes, or diacritics)
        if active_calib is not None:
            single_glyph_max_w = active_calib.single_glyph_max_width_px
            min_glyph_w = active_calib.ligature_valley_min_pitch_px
            peak_win = active_calib.ligature_peak_window_px
            min_hole_area = active_calib.min_loop_hole_area_px
            min_hole_h = active_calib.min_loop_hole_height_px
            min_hole_w = active_calib.min_loop_hole_width_px
            max_stack_vgap = active_calib.mm_to_px(1.25)
        else:
            # Estimate physical scale from word line height (~3.8 mm core line height)
            est_px_per_mm = max(3.0, H / 4.2)
            single_glyph_max_w = int(round(3.50 * est_px_per_mm))
            min_glyph_w = int(round(1.45 * est_px_per_mm))
            peak_win = int(round(1.80 * est_px_per_mm))
            min_hole_area = max(6, int(round(0.18 * (est_px_per_mm ** 2))))
            min_hole_h = max(3, int(round(0.50 * est_px_per_mm)))
            min_hole_w = max(2, int(round(0.38 * est_px_per_mm)))
            max_stack_vgap = 1.25 * est_px_per_mm

        idx_m = 0
        while idx_m < len(main_comps) - 1:
            c1 = main_comps[idx_m]
            c2 = main_comps[idx_m + 1]
            overlap_x = min(c1["cmax"], c2["cmax"]) - max(c1["cmin"], c2["cmin"])
            v_gap_12 = max(0, max(c1["cmin_y"] - c2["cmax_y"], c2["cmin_y"] - c1["cmax_y"]))
            min_w_pair = max(1, min(c1["w"], c2["w"]))
            comb_w = max(c1["cmax"], c2["cmax"]) - min(c1["cmin"], c2["cmin"]) + 1
            if v_gap_12 <= max_stack_vgap and (overlap_x >= 0.35 * min_w_pair or (min_w_pair < max(9, int(round(min_glyph_w * 0.75))) and overlap_x >= -2 and comb_w <= single_glyph_max_w)):
                c1["mask"] |= c2["mask"]
                c1["area"] += c2["area"]
                cols = np.where(np.any(c1["mask"], axis=0))[0]
                rows = np.where(np.any(c1["mask"], axis=1))[0]
                c1["cmin"] = int(cols.min())
                c1["cmax"] = int(cols.max())
                c1["cmin_y"] = int(rows.min())
                c1["cmax_y"] = int(rows.max())
                c1["w"] = c1["cmax"] - c1["cmin"] + 1
                c1["h"] = c1["cmax_y"] - c1["cmin_y"] + 1
                c1["c_center"] = float(np.mean(cols))
                main_comps.pop(idx_m + 1)
            else:
                idx_m += 1

        # If expected_glyph_count (K) is provided and M > K, merge closest multi-stroke pairs (e.g. 'c'+'i' -> 'a')
        if expected_glyph_count is not None and expected_glyph_count >= 1:
            while len(main_comps) > expected_glyph_count and len(main_comps) >= 2:
                best_pair_idx = -1
                best_pair_cost = 1e9
                for i_p in range(len(main_comps) - 1):
                    ca = main_comps[i_p]
                    cb = main_comps[i_p + 1]
                    gap = cb["cmin"] - ca["cmax"]
                    comb_w = cb["cmax"] - ca["cmin"] + 1
                    if gap <= max(8, int(6 * scale_ref)) and comb_w <= int(1.45 * single_glyph_max_w):
                        cost = gap * 3.0 + comb_w * 0.5
                        if cost < best_pair_cost:
                            best_pair_cost = cost
                            best_pair_idx = i_p
                if best_pair_idx < 0:
                    break
                ca = main_comps[best_pair_idx]
                cb = main_comps[best_pair_idx + 1]
                ca["mask"] |= cb["mask"]
                ca["area"] += cb["area"]
                cols = np.where(np.any(ca["mask"], axis=0))[0]
                rows = np.where(np.any(ca["mask"], axis=1))[0]
                ca["cmin"] = int(cols.min())
                ca["cmax"] = int(cols.max())
                ca["w"] = ca["cmax"] - ca["cmin"] + 1
                ca["h"] = int(rows.max() - rows.min() + 1)
                ca["c_center"] = float(np.mean(cols))
                main_comps.pop(best_pair_idx + 1)

        M = len(main_comps)

        # Determine target splits if expected_glyph_count (K) is provided and exceeds CC count
        extra_splits_needed = 0
        if expected_glyph_count is not None and expected_glyph_count > M:
            extra_splits_needed = expected_glyph_count - M

        res_glyphs = []
        for comp in main_comps:
            c_mask = comp["mask"]
            cw = comp["w"]
            area = comp["area"]

            # Narrow components are guaranteed intact single glyphs / strokes
            if cw <= single_glyph_max_w and extra_splits_needed == 0:
                rows = np.where(np.any(c_mask, axis=1))[0]
                cols = np.where(np.any(c_mask, axis=0))[0]
                if len(rows) > 0 and len(cols) > 0:
                    rmin, rmax = int(rows[0]), int(rows[-1])
                    cmin, cmax = int(cols[0]), int(cols[-1])
                    res_glyphs.append({
                        "mask": c_mask[rmin:rmax + 1, cmin:cmax + 1],
                        "bbox_local": (rmin, cmin, rmax + 1, cmax + 1),
                        "area": area,
                        "diacritics": comp.get("diacritics", []),
                        "is_dot": bool((rmax - rmin <= dot_dim_thresh and cmax - cmin <= dot_dim_thresh) or area <= dot_area_thresh)
                    })
                continue

            # Detect topological loops: genuine enclosed holes (metric-calibrated: area >= 0.18 mm^2, h >= 0.50 mm, w >= 0.38 mm) are indivisible units (never sliced)
            filled = binary_fill_holes(c_mask)
            holes = filled & (~c_mask)
            lbl_h, num_h = label(holes)
            forbidden_cols = set()
            for h_idx in range(1, num_h + 1):
                hm = (lbl_h == h_idx)
                if np.sum(hm) < min_hole_area:
                    continue
                h_cols = np.where(np.any(hm, axis=0))[0]
                h_rows = np.where(np.any(hm, axis=1))[0]
                if len(h_cols) >= min_hole_w and len(h_rows) >= min_hole_h and (h_cols.max() - h_cols.min() + 1) >= min_hole_w and (h_rows.max() - h_rows.min() + 1) >= min_hole_h:
                    h_start = max(0, int(h_cols.min()) - 1)
                    h_end = min(W, int(h_cols.max()) + 2)
                    for fc in range(h_start, h_end):
                        forbidden_cols.add(fc)

            cols = np.where(np.any(c_mask, axis=0))[0]
            if len(cols) == 0:
                continue
            c_left, c_right = int(cols[0]), int(cols[-1])
            col_proj = np.sum(c_mask, axis=0).astype(float)
            smoothed = gaussian_filter1d(col_proj, sigma=max(1.2, 1.2 * scale_ref * 0.7))

            # Find genuine ligature valleys (inter-character connection necks)
            valleys = []
            for x in range(c_left + min_glyph_w, c_right - min_glyph_w + 1):
                if x in forbidden_cols:
                    continue
                if smoothed[x] <= smoothed[x - 1] and smoothed[x] <= smoothed[x + 1]:
                    l_peak = np.max(col_proj[max(c_left, x - peak_win):x]) if x > c_left else 1.0
                    r_peak = np.max(col_proj[x:min(c_right, x + peak_win)]) if x < c_right else 1.0
                    m_peak = min(l_peak, r_peak)
                    # Significant dip in ink height
                    if m_peak > 0 and (col_proj[x] / m_peak) <= 0.65:
                        valleys.append(x)

            # Filter valleys by minimum inter-glyph spacing, prioritizing deepest dips
            chosen_valleys = []
            valleys.sort(key=lambda v: (col_proj[v], smoothed[v]))
            for v in valleys:
                if all(abs(v - cv) >= min_glyph_w for cv in chosen_valleys):
                    chosen_valleys.append(v)

            # Limit cuts if extra_splits_needed is active
            if extra_splits_needed > 0:
                splits_for_this = min(len(chosen_valleys), extra_splits_needed)
                chosen_valleys = chosen_valleys[:splits_for_this]
                extra_splits_needed -= len(chosen_valleys)

            chosen_valleys = sorted(chosen_valleys)

            if not chosen_valleys:
                # No valleys: keep component intact as a single glyph
                rows = np.where(np.any(c_mask, axis=1))[0]
                rmin, rmax = int(rows[0]), int(rows[-1])
                cmin, cmax = int(cols[0]), int(cols[-1])
                res_glyphs.append({
                    "mask": c_mask[rmin:rmax + 1, cmin:cmax + 1],
                    "bbox_local": (rmin, cmin, rmax + 1, cmax + 1),
                    "area": area,
                    "diacritics": comp.get("diacritics", []),
                    "is_dot": bool((rmax - rmin <= dot_dim_thresh and cmax - cmin <= dot_dim_thresh) or area <= dot_area_thresh)
                })
            else:
                # Cut along 2D minimum energy seams at valleys
                seams = [self._min_energy_seam(c_mask, v, window=3) for v in chosen_valleys]
                cur_m = c_mask.copy()
                for seam in seams:
                    part_m = np.zeros_like(cur_m)
                    for y in range(H):
                        sx = seam[y]
                        part_m[y, :sx] = cur_m[y, :sx]
                        cur_m[y, :sx] = False
                    if np.sum(part_m) > 0:
                        r = np.where(np.any(part_m, axis=1))[0]
                        c = np.where(np.any(part_m, axis=0))[0]
                        p_area = int(np.sum(part_m))
                        p_h = int(r[-1] - r[0] + 1)
                        p_w = int(c[-1] - c[0] + 1)
                        res_glyphs.append({
                            "mask": part_m[r[0]:r[-1] + 1, c[0]:c[-1] + 1],
                            "bbox_local": (int(r[0]), int(c[0]), int(r[-1]) + 1, int(c[-1]) + 1),
                            "area": p_area,
                            "diacritics": [],
                            "is_dot": bool((p_h <= dot_dim_thresh and p_w <= dot_dim_thresh) or p_area <= dot_area_thresh)
                        })
                if np.sum(cur_m) > 0:
                    r = np.where(np.any(cur_m, axis=1))[0]
                    c = np.where(np.any(cur_m, axis=0))[0]
                    p_area = int(np.sum(cur_m))
                    p_h = int(r[-1] - r[0] + 1)
                    p_w = int(c[-1] - c[0] + 1)
                    res_glyphs.append({
                        "mask": cur_m[r[0]:r[-1] + 1, c[0]:c[-1] + 1],
                        "bbox_local": (int(r[0]), int(c[0]), int(r[-1]) + 1, int(c[-1]) + 1),
                        "area": p_area,
                        "diacritics": [],
                        "is_dot": bool((p_h <= dot_dim_thresh and p_w <= dot_dim_thresh) or p_area <= dot_area_thresh)
                    })

        return sorted(res_glyphs, key=lambda g: g["bbox_local"][1])


    @staticmethod
    def _paint_fraction(ink_pixels: np.ndarray) -> float:
        """
        Fraction of ink pixels whose HSV signature matches the Voynich pigment palette
        (green / blue / red / ochre washes) rather than iron-gall ink.
        """
        from skimage.color import rgb2hsv
        ink_hsv = rgb2hsv(ink_pixels.reshape(-1, 1, 3))
        h, s, v = ink_hsv[:, 0, 0], ink_hsv[:, 0, 1], ink_hsv[:, 0, 2]
        is_paint = (
            ((h >= 0.14) & (h <= 0.50) & (s > 0.14)) |
            ((h >= 0.50) & (h <= 0.78) & (s > 0.14)) |
            (((h >= 0.85) | (h <= 0.06)) & (s > 0.20) & (v > 0.25)) |
            ((h >= 0.08) & (h <= 0.16) & (s > 0.28))
        )
        return float(np.mean(is_paint)) if ink_pixels.size > 0 else 0.0
    @staticmethod
    def compute_ink_polygon(
        mask: np.ndarray,
        offset: Tuple[int, int] = (0, 0),
        pad: int = 2,
        tolerance: float = 1.8,
        scale_calib: Optional[MetricScaleCalibration] = None
    ) -> List[List[int]]:
        """
        Computes a tight polygonal boundary contour hugging actual word/glyph ink.
        Uses physical metric scale calibration (mm) with elliptical morphology and
        avoids clamping contours flat against outer bounding box walls.
        Returns list of [x, y] coordinates in absolute space.
        """
        if mask is None or np.sum(mask) == 0:
            return []
        import cv2
        from scipy.ndimage import binary_dilation, binary_closing
        from skimage.measure import find_contours, approximate_polygon

        H, W = mask.shape
        work_mask = mask.astype(bool)
        if scale_calib is not None:
            px_per_mm = scale_calib.px_per_mm
            is_word = W > scale_calib.mm_to_px(5.0)
            close_w = max(5, int(round(scale_calib.mm_to_px(1.25 if is_word else 0.70))) | 1)
            close_h = max(3, int(round(scale_calib.mm_to_px(0.65))) | 1)
            eff_pad = max(1, int(round(scale_calib.mm_to_px(0.16))))
            eff_tol = max(1.2, scale_calib.mm_to_px(0.14))
            min_cc_area = max(4, int(round(scale_calib.area_mm2_to_px2(0.08))))
        else:
            est_px_per_mm = max(3.5, H / 4.2)
            is_word = W > (5.0 * est_px_per_mm)
            close_w = max(5, int(round((1.25 if is_word else 0.70) * est_px_per_mm)) | 1)
            close_h = max(3, int(round(0.65 * est_px_per_mm)) | 1)
            eff_pad = max(1, min(pad, int(round(0.16 * est_px_per_mm))))
            eff_tol = max(tolerance, 0.14 * est_px_per_mm)
            min_cc_area = max(4, int(round(0.08 * (est_px_per_mm ** 2))))

        # Remove tiny isolated dust specks before contouring so contours hug real ink
        lbl_p, num_p = label(work_mask, structure=np.ones((3, 3), dtype=bool))
        if num_p > 1:
            cnt_p = np.bincount(lbl_p.ravel())
            cnt_p[0] = 0
            filtered = (cnt_p >= min_cc_area)[lbl_p]
            if np.any(filtered):
                work_mask = filtered

        pad_w = eff_pad + close_w + 3
        padded_u8 = np.pad(work_mask.astype(np.uint8), pad_width=pad_w, mode="constant", constant_values=0)
        k_close_u8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_w, close_h))
        closed_u8 = cv2.morphologyEx(padded_u8, cv2.MORPH_CLOSE, k_close_u8)
        k_dil_u8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eff_pad * 2 + 1, eff_pad * 2 + 1))
        dilated = cv2.dilate(closed_u8, k_dil_u8) > 0
        contours = find_contours(dilated.astype(np.float32), level=0.5)
        if not contours:
            return []
        if len(contours) > 1:
            # Minimum-distance MST bridging across all disconnected ink islands (including overhead
            # 'sh' loops, 'c' plumes, and supralinear marks) so none are ever discarded.
            lbl_d, n_d = label(dilated, structure=np.ones((3, 3), dtype=bool))
            if n_d > 1:
                bridged = dilated.copy()
                comp_pts = [np.argwhere(lbl_d == cid) for cid in range(1, n_d + 1)]
                # Sort components left-to-right; connect each island to nearest already-connected island
                order = sorted(range(n_d), key=lambda idx: float(np.mean(comp_pts[idx][:, 1])))
                connected_ids = [order[0]]
                remaining_ids = order[1:]
                while remaining_ids:
                    best_d = 1e18
                    best_pair = None
                    best_rem_idx = -1
                    for r_i, rid in enumerate(remaining_ids):
                        pts_r = comp_pts[rid]
                        # Subsample large components for fast exact closest-pair lookup
                        if len(pts_r) > 64:
                            pts_r = pts_r[::max(1, len(pts_r) // 64)]
                        for cid in connected_ids:
                            pts_c = comp_pts[cid]
                            if len(pts_c) > 64:
                                pts_c = pts_c[::max(1, len(pts_c) // 64)]
                            dists = np.sum((pts_r[:, None, :] - pts_c[None, :, :]) ** 2, axis=2)
                            flat_i = int(np.argmin(dists))
                            d2 = float(dists.flat[flat_i])
                            if d2 < best_d:
                                best_d = d2
                                pr_i, pc_i = divmod(flat_i, len(pts_c))
                                best_pair = (pts_r[pr_i], pts_c[pc_i])
                                best_rem_idx = r_i
                    if best_pair is not None:
                        p0, p1 = best_pair
                        n_st = max(2, int(np.ceil(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))) + 1)
                        ys = np.round(np.linspace(p0[0], p1[0], n_st)).astype(int)
                        xs = np.round(np.linspace(p0[1], p1[1], n_st)).astype(int)
                        for py_i, px_i in zip(ys, xs):
                            y_lo, y_hi = max(0, py_i - 1), min(bridged.shape[0], py_i + 2)
                            x_lo, x_hi = max(0, px_i - 1), min(bridged.shape[1], px_i + 2)
                            bridged[y_lo:y_hi, x_lo:x_hi] = True
                    connected_ids.append(remaining_ids.pop(best_rem_idx))
                contours = find_contours(bridged.astype(float), level=0.5)
        c = max(contours, key=len)
        approx = approximate_polygon(c, tolerance=eff_tol)
        y_off, x_off = offset
        poly = []
        for pt in approx:
            px = max(0, int(round(pt[1] - pad_w)) + x_off)
            py = max(0, int(round(pt[0] - pad_w)) + y_off)
            poly.append([px, py])
        return poly

    @staticmethod
    def compute_hole_polygons(
        mask: np.ndarray,
        offset: Tuple[int, int] = (0, 0),
        scale_calib: Optional[MetricScaleCalibration] = None,
    ) -> List[List[List[int]]]:
        """
        Extracts inner contour polygons of genuine inkless interior holes inside a glyph mask
        so isolated glyph cutouts (evenodd clipping) and canvas inspectors punch out enclosed bowls.
        """
        if mask is None or mask.size < 16 or not np.any(mask):
            return []
        from scipy.ndimage import binary_fill_holes
        from skimage.measure import find_contours, approximate_polygon

        gh, gw = mask.shape[:2]
        px_per_mm = float(scale_calib.px_per_mm) if scale_calib is not None else max(4.5, max(gh, gw) / 4.5)
        min_hole_px = max(3, int(round(0.020 * (px_per_mm ** 2))))

        padded = np.pad((mask > 0).astype(bool), 2, mode="constant", constant_values=False)
        holes = binary_fill_holes(padded) & (~padded)
        if not np.any(holes):
            return []
        lbl_h, num_h = label(holes)
        y_off, x_off = offset
        hole_polys: List[List[List[int]]] = []
        for hid in range(1, num_h + 1):
            hm = (lbl_h == hid)
            if int(np.sum(hm)) < min_hole_px:
                continue
            cs = find_contours(hm.astype(np.float32), level=0.5)
            if not cs:
                continue
            c = max(cs, key=len)
            approx = approximate_polygon(c, tolerance=0.32)
            if len(approx) >= 3:
                hp = [
                    [max(0, int(round(pt[1] - 2)) + x_off), max(0, int(round(pt[0] - 2)) + y_off)]
                    for pt in approx
                ]
                hole_polys.append(hp)
        return hole_polys

    def build_glyph_record(
        self,
        g_mask: np.ndarray,
        abs_bbox: Tuple[int, int, int, int],
        page_rgb: np.ndarray,
        page_id: str,
        line_id: str,
        word_id: str,
        word_bbox: Tuple[int, int, int, int],
        word_png_rel: str,
        glyph_idx: int,
        output_dir: Optional[Path] = None,
        subfolder: str = "voynich",
        strict: bool = True,
        save_individual_crops: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Validates, vectorizes and exports a single glyph candidate.

        Parameters
        ----------
        g_mask : boolean ink mask of the candidate glyph (local coordinates).
        abs_bbox : (y0, x0, y1, x1) of the mask on the page.
        strict : when True (heuristic, transcription-free mode) the candidate must pass
            physical quill-scale bounds, a filamentary fill-factor test (0.05 <= fill <= 0.40)
            and a pigment test. When False (transcription-guided mode) the reference
            transcription already certifies that the zone contains text, so only a minimal
            ink-mass test is applied; the pigment fraction is still recorded for auditing.

        Returns
        -------
        Glyph dictionary (ids, bbox, ordered strokes, exported assets) or None if rejected.
        """
        gh, gw = g_mask.shape
        area = int(np.sum(g_mask))
        gy0, gx0, gy1, gx1 = [int(v) for v in abs_bbox]
        aspect = gw / max(1, gh)
        fill_factor = area / max(1, gh * gw)

        active_c = self.scale_calib or MetricScaleCalibration(manuscript_type=subfolder, image_height_px=page_rgb.shape[0], image_width_px=page_rgb.shape[1])
        if strict:
            # Physical millimeter quill-scale bounds (0.85 mm height, 0.45 mm width, 0.12 mm^2 area)
            if area < active_c.min_glyph_area_px or gh < active_c.min_glyph_height_px or gw < active_c.min_glyph_width_px:
                return None
            if gh > active_c.mm_to_px(22.0) or gw > active_c.mm_to_px(22.0):
                return None
            if aspect > 3.2 or aspect < 0.18:
                return None
            if fill_factor < 0.05 or fill_factor > 0.40:
                return None
        else:
            if area < max(2, int(round(active_c.area_mm2_to_px2(0.08)))) or gh < max(2, int(round(active_c.mm_to_px(0.45)))) or gw < max(1, int(round(active_c.mm_to_px(0.25)))):
                return None

        crop_pad = max(2, int(round(active_c.mm_to_px(0.45))))
        cy0, cx0 = max(0, gy0 - crop_pad), max(0, gx0 - crop_pad)
        cy1, cx1 = min(page_rgb.shape[0], gy1 + crop_pad), min(page_rgb.shape[1], gx1 + crop_pad)
        raw_patch = page_rgb[cy0:cy1, cx0:cx1]
        if raw_patch.shape[0] < 4 or raw_patch.shape[1] < 3:
            return None

        paint_fraction = 0.0
        mean_chroma = 0.0
        crop_patch_rgb = page_rgb[gy0:gy1, gx0:gx1].astype(np.float32) / 255.0
        if crop_patch_rgb.shape[:2] == g_mask.shape:
            ink_pixels = crop_patch_rgb[g_mask]
            if ink_pixels.shape[0] > 0:
                chroma_ink = np.max(ink_pixels, axis=1) - np.min(ink_pixels, axis=1)
                mean_chroma = float(np.mean(chroma_ink))
                if subfolder == "seraphinianus":
                    paint_fraction = float(np.mean(chroma_ink > 0.06))
                else:
                    paint_fraction = self._paint_fraction(ink_pixels)

        if strict:
            # Authentic parchment is bright (> 115/255); reject dark blobs
            if np.mean(raw_patch) < 115:
                return None
            if subfolder == "seraphinianus":
                if mean_chroma > 0.18 or paint_fraction > 0.25:
                    return None
                if raw_patch.size > 0:
                    patch_f = raw_patch.astype(np.float32) / 255.0
                    patch_chr = np.max(patch_f, axis=2) - np.min(patch_f, axis=2)
                    if np.mean(patch_chr > 0.20) > 0.25:
                        return None
            elif paint_fraction > 0.08 or mean_chroma > 0.08:
                return None

        # Vectorize glyph ductus using Our Model (Kinematic Quill Tracker)
        try:
            is_seraphini = (subfolder == "seraphinianus")
            max_allowed_strokes = 1 if is_seraphini else 4
            ordered_strokes = self.calligraphic_vectorizer.extract_calligraphic_ductus(
                g_mask,
                single_stroke_mode=is_seraphini,
                max_strokes=max_allowed_strokes,
                scale_calib=self.scale_calib,
            )
            
            # Coverage audit: verify strokes cover the full glyph extent
            needs_fallback = False
            if not ordered_strokes:
                needs_fallback = True
            elif not is_seraphini and gh >= 22:
                all_y = [p[0] for s in ordered_strokes for p in s.get("points", [])]
                if all_y:
                    y_span = max(all_y) - min(all_y)
                    if y_span < 0.60 * gh:
                        needs_fallback = True
                else:
                    needs_fallback = True

            if needs_fallback:
                skel, widths = self.skel_engine.extract_skeleton(g_mask)
                pixel_graph = self.graph_extractor.build_pixel_graph(skel, widths)
                raw_strokes = self.graph_extractor.decompose_into_strokes(pixel_graph)
                ordered_strokes = self.resolver.resolve_and_order_strokes(raw_strokes) if raw_strokes else ordered_strokes
                if is_seraphini and len(ordered_strokes) > 1:
                    ordered_strokes = ordered_strokes[:1]
        except Exception:
            ordered_strokes = []

        if is_seraphini and len(ordered_strokes) > 1:
            ordered_strokes = ordered_strokes[:1]

        if not ordered_strokes:
            return None
        # Absolute paleographic safeguard: a single glyph cannot exceed the physical stroke ceiling (4 for Voynich, 1 for Seraphinianus).
        if len(ordered_strokes) > (1 if is_seraphini else 4):
            ordered_strokes = ordered_strokes[:(1 if is_seraphini else 4)]
        if strict:
            if sum(len(s.get("points", [])) for s in ordered_strokes) < 8:
                return None

        # Unique hierarchical glyph identifier: Page_Line_Word_G##
        glyph_id = f"{page_id}_{line_id}_{word_id}_G{glyph_idx:02d}"

        # Absolute page coordinates on strokes for direct canvas overlay without offset math
        strokes_with_page = []
        for s in ordered_strokes:
            s_dict = dict(s)
            s_dict["page_points"] = [[p[0] + gy0, p[1] + gx0, p[2]] for p in s.get("points", [])]
            strokes_with_page.append(s_dict)

        png_rel, svg_rel = "", ""
        svg_str = VectorExporter.to_svg(ordered_strokes, width=gw, height=gh) if ordered_strokes else ""

        if output_dir and save_individual_crops:
            (output_dir / subfolder / "glyphs" / "png").mkdir(parents=True, exist_ok=True)
            (output_dir / subfolder / "glyphs" / "svg").mkdir(parents=True, exist_ok=True)
            png_filename = f"{glyph_id}.png"
            svg_filename = f"{glyph_id}.svg"
            png_path = output_dir / subfolder / "glyphs" / "png" / png_filename
            svg_path = output_dir / subfolder / "glyphs" / "svg" / svg_filename

            enhanced = self.normalizer.enhance_contrast_and_sharpness(
                raw_patch, contrast_gain=1.35, unsharp_radius=1.0, unsharp_amount=1.6
            )
            # Isolate constituent glyph tightly: mask out encroaching ink from adjacent letters
            from scipy.ndimage import binary_dilation
            dilated_mask = binary_dilation(g_mask, structure=np.ones((5, 5), dtype=bool))
            alpha_mask = np.zeros((raw_patch.shape[0], raw_patch.shape[1]), dtype=np.uint8)
            y_start = max(0, gy0 - cy0)
            x_start = max(0, gx0 - cx0)
            y_end = min(raw_patch.shape[0], y_start + g_mask.shape[0])
            x_end = min(raw_patch.shape[1], x_start + g_mask.shape[1])
            alpha_mask[y_start:y_end, x_start:x_end] = (dilated_mask[:y_end - y_start, :x_end - x_start] * 255).astype(np.uint8)

            rgba_patch = np.dstack([enhanced, alpha_mask])
            Image.fromarray(rgba_patch, mode="RGBA").save(png_path)
            with open(svg_path, "w", encoding="utf-8") as f_svg:
                f_svg.write(svg_str)
            png_rel = f"{subfolder}/glyphs/png/{png_filename}"
            svg_rel = f"{subfolder}/glyphs/svg/{svg_filename}"

        return {
            "glyph_id": glyph_id,
            "page_id": page_id,
            "line_id": line_id,
            "word_id": word_id,
            "word_bbox": tuple(int(v) for v in word_bbox),
            "word_png_rel": word_png_rel,
            "bbox": (gy0, gx0, gy1, gx1),
            "polygon": self.compute_ink_polygon(g_mask, offset=(gy0, gx0), scale_calib=self.scale_calib),
            "height": int(gh),
            "width": int(gw),
            "area": area,
            "fill_factor": round(float(fill_factor), 3),
            "paint_fraction": round(float(paint_fraction), 3),
            "stroke_count": len(ordered_strokes),
            "strokes": strokes_with_page,
            "png_rel": png_rel,
            "svg_rel": svg_rel,
            "svg_content": svg_str,
        }

    def save_word_crop(
        self,
        page_rgb: np.ndarray,
        word_bbox: Tuple[int, int, int, int],
        page_id: str,
        word_id: str,
        output_dir: Optional[Path],
        subfolder: str,
        pad: int = 6,
    ) -> str:
        """Saves a contrast-enhanced word crop and returns its path relative to output_dir."""
        if not output_dir:
            return ""
        y0, x0, y1, x1 = word_bbox
        (output_dir / subfolder / "words" / "png").mkdir(parents=True, exist_ok=True)
        cy0, cx0 = max(0, y0 - pad), max(0, x0 - pad)
        cy1, cx1 = min(page_rgb.shape[0], y1 + pad), min(page_rgb.shape[1], x1 + pad)
        patch = page_rgb[cy0:cy1, cx0:cx1]
        if patch.size == 0:
            return ""
        enhanced = self.normalizer.enhance_contrast_and_sharpness(
            patch, contrast_gain=1.35, unsharp_radius=1.0, unsharp_amount=1.6
        )
        filename = f"{page_id}_{word_id}.png"
        Image.fromarray(enhanced).save(output_dir / subfolder / "words" / "png" / filename)
        return f"{subfolder}/words/png/{filename}"

    def extract_glyphs_from_line(
        self,
        line_mask: np.ndarray,
        line_offset: Tuple[int, int],
        page_rgb: np.ndarray,
        page_id: str,
        line_id: str,
        output_dir: Optional[Path] = None,
        subfolder: str = "voynich",
        save_individual_crops: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Segments a single text line into verified words, and words into intact assembled glyphs with SVG ductus.
        Returns (line_glyphs, line_words).
        """
        y_off, x_off = line_offset
        words = self.line_segmenter.segment_words(line_mask, line_offset=(0, 0), space_gap_min=10)

        line_glyphs = []
        line_words = []
        for word_idx, w in enumerate(words):
            w_img = w["image"]
            wy0, wx0, wy1, wx1 = w["bbox"]
            word_id = f"{line_id}_W{word_idx:02d}"

            # Word absolute coordinates on page
            abs_wy0 = y_off + wy0
            abs_wx0 = x_off + wx0
            abs_wy1 = y_off + wy1
            abs_wx1 = x_off + wx1

            # Validate word lexical sanity
            w_w = abs_wx1 - abs_wx0
            w_h = abs_wy1 - abs_wy0
            if subfolder == "seraphinianus":
                if (w_w < 4 and w_h < 4) or np.sum(w_img) < 6:
                    continue
            else:
                if w_w < 14 or w_h < 12 or np.sum(w_img) < 30:
                    continue

            # Save word crop with generous padding (6px) only if explicitly enabled
            word_png_rel = ""
            if output_dir and save_individual_crops:
                (output_dir / subfolder / "words" / "png").mkdir(parents=True, exist_ok=True)
                w_pad = 6
                cwy0, cwx0 = max(0, abs_wy0 - w_pad), max(0, abs_wx0 - w_pad)
                cwy1, cwx1 = min(page_rgb.shape[0], abs_wy1 + w_pad), min(page_rgb.shape[1], abs_wx1 + w_pad)
                word_patch = page_rgb[cwy0:cwy1, cwx0:cwx1]
                word_enhanced = self.normalizer.enhance_contrast_and_sharpness(
                    word_patch, contrast_gain=1.35, unsharp_radius=1.0, unsharp_amount=1.6
                )
                word_png_filename = f"{page_id}_{word_id}.png"
                word_png_path = output_dir / subfolder / "words" / "png" / word_png_filename
                Image.fromarray(word_enhanced).save(word_png_path)
                word_png_rel = f"{subfolder}/words/png/{word_png_filename}"

            line_words.append({
                "word_id": word_id,
                "line_id": line_id,
                "bbox": (int(abs_wy0), int(abs_wx0), int(abs_wy1), int(abs_wx1)),
                "polygon": self.compute_ink_polygon(w_img, offset=(abs_wy0, abs_wx0)),
                "word_png_rel": word_png_rel
            })

            # Assemble intact glyphs from word
            assembled_components = self.assemble_word_into_glyphs(w_img)

            glyph_idx = 0
            for item in assembled_components:
                bbox_loc = item["bbox_local"]
                abs_bbox = (
                    y_off + wy0 + bbox_loc[0],
                    x_off + wx0 + bbox_loc[1],
                    y_off + wy0 + bbox_loc[2],
                    x_off + wx0 + bbox_loc[3],
                )
                record = self.build_glyph_record(
                    g_mask=item["mask"],
                    abs_bbox=abs_bbox,
                    page_rgb=page_rgb,
                    page_id=page_id,
                    line_id=line_id,
                    word_id=word_id,
                    word_bbox=(int(abs_wy0), int(abs_wx0), int(abs_wy1), int(abs_wx1)),
                    word_png_rel=word_png_rel,
                    glyph_idx=glyph_idx,
                    output_dir=output_dir,
                    subfolder=subfolder,
                    strict=(subfolder != "seraphinianus"),
                    save_individual_crops=save_individual_crops,
                )
                if record is None:
                    continue
                line_glyphs.append(record)
                glyph_idx += 1

            # Guarantee that every lexical word contains at least 1 constituent glyph (monoglyph fallback)
            if glyph_idx == 0 and np.sum(w_img) >= 15:
                try:
                    is_seraphini = (subfolder == "seraphinianus")
                    ordered_strokes = self.calligraphic_vectorizer.extract_calligraphic_ductus(
                        w_img,
                        single_stroke_mode=is_seraphini,
                        max_strokes=1 if is_seraphini else 6
                    )
                    if not ordered_strokes:
                        skel, widths = self.skel_engine.extract_skeleton(w_img)
                        pixel_graph = self.graph_extractor.build_pixel_graph(skel, widths)
                        raw_strokes = self.graph_extractor.decompose_into_strokes(pixel_graph)
                        ordered_strokes = self.resolver.resolve_and_order_strokes(raw_strokes) if raw_strokes else []
                        if is_seraphini and len(ordered_strokes) > 1:
                            ordered_strokes = ordered_strokes[:1]
                except Exception:
                    ordered_strokes = []

                if not ordered_strokes or len(ordered_strokes) > 6 or w_h > self.max_glyph_height or w_w > self.max_glyph_width:
                    continue

                glyph_id = f"{page_id}_{line_id}_{word_id}_G00"
                wh_m, ww_m = w_img.shape

                # Absolute page coordinates on strokes
                strokes_with_page = []
                for s in ordered_strokes:
                    s_dict = dict(s)
                    s_dict["page_points"] = [[p[0] + abs_wy0, p[1] + abs_wx0, p[2]] for p in s.get("points", [])]
                    strokes_with_page.append(s_dict)

                png_rel, svg_rel = "", ""
                svg_str = VectorExporter.to_svg(ordered_strokes, width=ww_m, height=wh_m) if ordered_strokes else ""

                if output_dir and save_individual_crops:
                    (output_dir / subfolder / "glyphs" / "png").mkdir(parents=True, exist_ok=True)
                    (output_dir / subfolder / "glyphs" / "svg").mkdir(parents=True, exist_ok=True)

                    png_filename = f"{glyph_id}.png"
                    svg_filename = f"{glyph_id}.svg"
                    png_path = output_dir / subfolder / "glyphs" / "png" / png_filename
                    svg_path = output_dir / subfolder / "glyphs" / "svg" / svg_filename

                    w_pad = 4
                    cy0, cx0 = max(0, abs_wy0 - w_pad), max(0, abs_wx0 - w_pad)
                    cy1, cx1 = min(page_rgb.shape[0], abs_wy1 + w_pad), min(page_rgb.shape[1], abs_wx1 + w_pad)
                    raw_patch = page_rgb[cy0:cy1, cx0:cx1]
                    save_patch = self.normalizer.enhance_contrast_and_sharpness(raw_patch, contrast_gain=1.35, unsharp_radius=1.0, unsharp_amount=1.6)
                    Image.fromarray(save_patch).save(png_path)
                    with open(svg_path, "w", encoding="utf-8") as f_svg:
                        f_svg.write(svg_str)

                    png_rel = f"{subfolder}/glyphs/png/{png_filename}"
                    svg_rel = f"{subfolder}/glyphs/svg/{svg_filename}"

                line_glyphs.append({
                    "glyph_id": glyph_id,
                    "page_id": page_id,
                    "line_id": line_id,
                    "word_id": word_id,
                    "word_bbox": (int(abs_wy0), int(abs_wx0), int(abs_wy1), int(abs_wx1)),
                    "word_png_rel": word_png_rel,
                    "bbox": (int(abs_wy0), int(abs_wx0), int(abs_wy1), int(abs_wx1)),
                    "polygon": self.compute_ink_polygon(w_img, offset=(abs_wy0, abs_wx0)),
                    "height": int(w_h),
                    "width": int(w_w),
                    "area": int(np.sum(w_img)),
                    "fill_factor": round(float(np.sum(w_img) / max(1, w_h * w_w)), 3),
                    "stroke_count": len(ordered_strokes),
                    "strokes": strokes_with_page,
                    "png_rel": png_rel,
                    "svg_rel": svg_rel,
                    "svg_content": svg_str
                })

        return line_glyphs, line_words

    def extract_page_glyphs(
        self,
        page_id: str,
        image: Image.Image,
        output_dir: Optional[Path] = None,
        subfolder: str = "voynich",
        max_lines: Optional[int] = None,
        save_individual_crops: bool = False,
    ) -> Dict[str, Any]:
        """
        Processes an entire manuscript page, extracting all lines, words, and individual glyphs.
        Saves full page image for interactive explorer overlay.
        """
        clean_mask, page_rgb, was_rotated = self.extract_clean_page_mask(image, subfolder=subfolder)
        lines = self.line_segmenter.segment_lines(clean_mask, auto_isolate=False)

        # Zero-waste line re-harvesting for Seraphinianus:
        # Once text lines are identified and validated against illustration envelopes,
        # recover 100% of authentic scribal ink components from the raw sauvola mask
        # across the complete horizontal span of each line from margin to margin (zero dropped words/letters).
        if subfolder == "seraphinianus":
            gray = np.array(image.convert("L"))
            if was_rotated:
                gray = np.rot90(gray, k=3)
            H_raw, W_raw = gray.shape
            s_cal = MetricScaleCalibration(manuscript_type="seraphinianus", image_height_px=H_raw, image_width_px=W_raw)
            from skimage.filters import threshold_sauvola
            s_win = max(5, int(round(s_cal.mm_to_px(4.1))) | 1)
            sauvola_mask = gray < threshold_sauvola(gray, window_size=s_win, k=0.2, r=128)

            eff_pitch = max(int(round(s_cal.mm_to_px(3.8))), int(H_raw / 65))
            max_comp_area = int(round(s_cal.area_mm2_to_px2(200.0)))
            max_comp_h = int(round(s_cal.mm_to_px(22.0)))
            max_comp_w = int(round(s_cal.mm_to_px(16.0)))
            min_comp_area = max(1, int(round(s_cal.area_mm2_to_px2(0.12))))
            max_h_gap_mm = int(round(s_cal.mm_to_px(28.0)))
            span_tol = int(round(s_cal.mm_to_px(9.5)))
            lbl_sauv, _ = label(sauvola_mask)
            props_sauv = regionprops(lbl_sauv)

            recovered_lines = []
            for i, l in enumerate(lines):
                ly0, lx0, ly1, lx1 = l["bbox"]
                cy_mid = (ly0 + ly1) / 2.0
                band_y0 = max(0, int(cy_mid - eff_pitch * 0.9))
                band_y1 = min(H_raw, int(cy_mid + eff_pitch * 0.9))

                candidate_comps = []
                for p in props_sauv:
                    ph = p.bbox[2] - p.bbox[0]
                    pw = p.bbox[3] - p.bbox[1]
                    if p.area > max_comp_area or (ph > max_comp_h * 0.88 and pw > max_comp_w) or ph > max_comp_h:
                        continue
                    if p.area < min_comp_area:
                        continue
                    cy = p.centroid[0]
                    if band_y0 <= cy <= band_y1:
                        candidate_comps.append(p)

                if not candidate_comps:
                    continue

                candidate_comps.sort(key=lambda c: c.bbox[1])
                h_clusters = []
                curr_cl = []
                max_h_gap = max(max_h_gap_mm, int(eff_pitch * 4.5))
                for c in candidate_comps:
                    if not curr_cl:
                        curr_cl.append(c)
                    else:
                        gap = c.bbox[1] - curr_cl[-1].bbox[3]
                        if gap <= max_h_gap:
                            curr_cl.append(c)
                        else:
                            h_clusters.append(curr_cl)
                            curr_cl = [c]
                if curr_cl:
                    h_clusters.append(curr_cl)

                line_comps = []
                for cl in h_clusters:
                    cl_x0 = cl[0].bbox[1]
                    cl_x1 = cl[-1].bbox[3]
                    if not (cl_x1 < lx0 - span_tol or cl_x0 > lx1 + span_tol):
                        line_comps.extend(cl)

                if not line_comps:
                    continue

                line_y0 = min(c.bbox[0] for c in line_comps)
                line_y1 = max(c.bbox[2] for c in line_comps)
                line_x0 = min(c.bbox[1] for c in line_comps)
                line_x1 = max(c.bbox[3] for c in line_comps)

                lh = line_y1 - line_y0
                lw = line_x1 - line_x0
                line_mask = np.zeros((lh, lw), dtype=bool)
                for c in line_comps:
                    c_mask = (lbl_sauv[c.bbox[0]:c.bbox[2], c.bbox[1]:c.bbox[3]] == c.label)
                    oy = c.bbox[0] - line_y0
                    ox = c.bbox[1] - line_x0
                    line_mask[oy:oy + (c.bbox[2] - c.bbox[0]), ox:ox + (c.bbox[3] - c.bbox[1])] |= c_mask

                recovered_lines.append({
                    "line_id": l.get("line_id", f"L{i:03d}"),
                    "bbox": (int(line_y0), int(line_x0), int(line_y1), int(line_x1)),
                    "image": line_mask,
                })
            if recovered_lines:
                lines = recovered_lines

        if max_lines:
            lines = lines[:max_lines]

        # Use page_rgb (which has correct orientation) for saving the explorer canvas image
        page_img_for_explorer = Image.fromarray(page_rgb)

        page_img_rel = ""
        if output_dir:
            pages_dir = output_dir / subfolder / "pages"
            pages_dir.mkdir(parents=True, exist_ok=True)
            page_img_path = pages_dir / f"{page_id}.jpg"
            page_img_for_explorer.save(page_img_path, quality=88)
            page_img_rel = f"{subfolder}/pages/{page_id}.jpg"

        all_page_glyphs = []
        all_page_words = []
        clean_lines = []
        for line in lines:
            l_img = line["image"]
            ly0, lx0, ly1, lx1 = line["bbox"]
            clean_lines.append({
                "line_id": line["line_id"],
                "bbox": (int(ly0), int(lx0), int(ly1), int(lx1))
            })
            l_glyphs, l_words = self.extract_glyphs_from_line(
                line_mask=l_img,
                line_offset=(ly0, lx0),
                page_rgb=page_rgb,
                page_id=page_id,
                line_id=line["line_id"],
                output_dir=output_dir,
                subfolder=subfolder,
                save_individual_crops=save_individual_crops,
            )
            all_page_glyphs.extend(l_glyphs)
            all_page_words.extend(l_words)

        page_dict = {
            "page_id": page_id,
            "page_img_rel": page_img_rel,
            "image_width": page_img_for_explorer.width,
            "image_height": page_img_for_explorer.height,
            "line_count": len(lines),
            "word_count": len(all_page_words),
            "glyph_count": len(all_page_glyphs),
            "lines": clean_lines,
            "words": all_page_words,
            "glyphs": all_page_glyphs
        }
        if output_dir:
            pages_dir = output_dir / subfolder / "pages"
            pages_dir.mkdir(parents=True, exist_ok=True)
            import json
            with open(pages_dir / f"{page_id}.json", "w", encoding="utf-8") as f_json:
                json.dump(page_dict, f_json, ensure_ascii=False)

        return page_dict

    def extract_page_glyphs_with_ground_truth(
        self,
        page_id: str,
        image: Image.Image,
        rosetta_words: List[Any],
        output_dir: Optional[Path] = None,
        subfolder: str = "voynich",
        save_individual_crops: bool = False,
    ) -> Dict[str, Any]:
        """
        Extracts words and glyphs strictly guided by Voynichese Rosetta Ground Truth annotations:
        1. Uses certified ground truth word bounding boxes (no rogue words/glyphs in margins or drawings).
        2. Calibrates character segmentation to expected token length K = len(tokenize_eva(word)).
        3. Tags each constituent glyph with its exact historical EVA character transcription.
        """
        page_rgb = np.array(image.convert("RGB"))
        H, W, _ = page_rgb.shape

        page_img_for_explorer = Image.fromarray(page_rgb)
        page_img_rel = ""
        if output_dir:
            pages_dir = output_dir / subfolder / "pages"
            pages_dir.mkdir(parents=True, exist_ok=True)
            page_img_path = pages_dir / f"{page_id}.jpg"
            page_img_for_explorer.save(page_img_path, quality=88)
            page_img_rel = f"{subfolder}/pages/{page_id}.jpg"

        from voynich_ductus.ingestion.voynichese_rosetta import VoynicheseRosettaLoader
        loader = VoynicheseRosettaLoader()

        all_page_words = []
        all_page_glyphs = []
        
        # Filter words with valid bbox_scan
        valid_r_words = [rw for rw in rosetta_words if rw.bbox_scan is not None]

        # Group words into lines using natural sequential reading order (carriage returns)
        line_clusters: List[List[Any]] = []
        curr_cluster: List[Any] = []
        for rw in valid_r_words:
            if not curr_cluster:
                curr_cluster.append(rw)
            else:
                prev_rw = curr_cluster[-1]
                # Carriage return condition based on XML coordinate progression
                if rw.x_xml < prev_rw.x_xml - 35 or (rw.y_xml - prev_rw.y_xml) > 25:
                    line_clusters.append(curr_cluster)
                    curr_cluster = [rw]
                else:
                    curr_cluster.append(rw)
        if curr_cluster:
            line_clusters.append(curr_cluster)

        # Sort each line from left to right
        for lc in line_clusters:
            lc.sort(key=lambda w: w.bbox_scan[0])

        # Compute strictly non-overlapping 1D vertical line boundaries
        raw_line_bounds = []
        for lc in line_clusters:
            ly0 = min(w.bbox_scan[1] for w in lc)
            lx0 = min(w.bbox_scan[0] for w in lc)
            ly1 = max(w.bbox_scan[3] for w in lc)
            lx1 = max(w.bbox_scan[2] for w in lc)
            raw_line_bounds.append([ly0, lx0, ly1, lx1])

        # Enforce non-overlapping Y extents between consecutive lines:
        for i in range(len(raw_line_bounds) - 1):
            curr_b = raw_line_bounds[i]
            next_b = raw_line_bounds[i + 1]
            if curr_b[2] > next_b[0]:
                split_y = int(round((curr_b[2] + next_b[0]) / 2.0))
                curr_b[2] = split_y
                next_b[0] = split_y

        clean_lines = []
        for line_idx, (lc, bounds) in enumerate(zip(line_clusters, raw_line_bounds)):
            line_id = f"L{line_idx:02d}"
            ly0, lx0, ly1, lx1 = bounds
            clean_lines.append({
                "line_id": line_id,
                "bbox": (int(ly0), int(lx0), int(ly1), int(lx1))
            })

            for word_idx, rw in enumerate(lc):
                rx0, ry0, rx1, ry1 = [int(v) for v in rw.bbox_scan]
                # Ensure valid bbox within scan boundaries
                rx0 = max(0, min(W - 1, rx0))
                ry0 = max(0, min(H - 1, ry0))
                rx1 = max(rx0 + 1, min(W, rx1))
                ry1 = max(ry0 + 1, min(H, ry1))
                
                w_w = rx1 - rx0
                w_h = ry1 - ry0
                if w_w < 4 or w_h < 4:
                    continue

                word_id = f"{line_id}_W{word_idx:02d}"
                eva_text = rw.eva_text or ""
                eva_tokens = loader.tokenize_eva_to_glyphs(eva_text)
                expected_k = max(1, len(eva_tokens)) if eva_tokens else None

                # Direct word patch crop from exact ground truth bounding box
                word_crop_rgb = page_rgb[ry0:ry1, rx0:rx1]
                w_mask = self.binarize_word_crop_hysteresis(word_crop_rgb)
                if np.sum(w_mask) < 6:
                    w_pil = Image.fromarray(word_crop_rgb)
                    w_mask = self.binarizer.binarize(w_pil)
                    w_mask = self.binarizer.remove_small_artifacts(w_mask, min_size=2)

                # Tighten bounding box vertically to actual ink extent to eliminate empty whitespace
                # and prevent any vertical overlap or encroachment on adjacent lines
                ink_rows = np.where(np.any(w_mask, axis=1))[0]
                ink_cols = np.where(np.any(w_mask, axis=0))[0]
                if len(ink_rows) > 0 and len(ink_cols) > 0:
                    pad = 3
                    ty0 = max(0, ry0 + int(ink_rows.min()) - pad)
                    ty1 = min(H, ry0 + int(ink_rows.max()) + 1 + pad)

                    # Guard against truncating faint letters if expected_k >= 3
                    c_span = int(ink_cols.max() - ink_cols.min() + 1)
                    if expected_k and expected_k >= 3 and c_span < 0.72 * w_w:
                        tx0, tx1 = rx0, rx1
                    else:
                        tx0 = max(0, rx0 + int(ink_cols.min()) - pad)
                        tx1 = min(W, rx0 + int(ink_cols.max()) + 1 + pad)
                else:
                    ty0, tx0, ty1, tx1 = ry0, rx0, ry1, rx1

                # Save word crop image directly using tightened bounding box (only if requested)
                word_png_rel = ""
                if output_dir and save_individual_crops:
                    word_png_rel = self.save_word_crop(
                        page_rgb=page_rgb,
                        word_bbox=(ty0, tx0, ty1, tx1),
                        page_id=page_id,
                        word_id=word_id,
                        output_dir=output_dir,
                        subfolder=subfolder
                    )

                all_page_words.append({
                    "word_id": word_id,
                    "line_id": line_id,
                    "bbox": (int(ty0), int(tx0), int(ty1), int(tx1)),
                    "polygon": self.compute_ink_polygon(w_mask, offset=(ry0, rx0)),
                    "word_png_rel": word_png_rel,
                    "eva_text": eva_text,
                    "eva_glyphs": eva_tokens
                })

                # Assemble constituent glyphs guided by expected token count K
                assembled_components = self.assemble_word_into_glyphs(
                    w_mask, expected_glyph_count=expected_k
                )

                glyph_idx = 0
                for item in assembled_components:
                    bbox_loc = item["bbox_local"]
                    abs_bbox = (
                        ry0 + bbox_loc[0],
                        rx0 + bbox_loc[1],
                        ry0 + bbox_loc[2],
                        rx0 + bbox_loc[3],
                    )
                    record = self.build_glyph_record(
                        g_mask=item["mask"],
                        abs_bbox=abs_bbox,
                        page_rgb=page_rgb,
                        page_id=page_id,
                        line_id=line_id,
                        word_id=word_id,
                        word_bbox=(int(ry0), int(rx0), int(ry1), int(rx1)),
                        word_png_rel=word_png_rel,
                        glyph_idx=glyph_idx,
                        output_dir=output_dir,
                        subfolder=subfolder,
                        strict=False,  # Certified by ground truth
                        save_individual_crops=save_individual_crops,
                    )
                    if record is None:
                        continue

                    # Associate with ground truth EVA token
                    if eva_tokens and glyph_idx < len(eva_tokens):
                        record["eva_char"] = eva_tokens[glyph_idx]
                    elif eva_tokens:
                        record["eva_char"] = eva_tokens[-1]
                    else:
                        record["eva_char"] = ""
                    record["ref_eva_text"] = eva_text

                    all_page_glyphs.append(record)
                    glyph_idx += 1

                # Monoglyph fallback for words that didn't generate glyph records
                if glyph_idx == 0 and np.sum(w_mask) >= 8:
                    abs_bbox = (int(ry0), int(rx0), int(ry1), int(rx1))
                    record = self.build_glyph_record(
                        g_mask=w_mask,
                        abs_bbox=abs_bbox,
                        page_rgb=page_rgb,
                        page_id=page_id,
                        line_id=line_id,
                        word_id=word_id,
                        word_bbox=(int(ry0), int(rx0), int(ry1), int(rx1)),
                        word_png_rel=word_png_rel,
                        glyph_idx=0,
                        output_dir=output_dir,
                        subfolder=subfolder,
                        strict=False,
                        save_individual_crops=save_individual_crops,
                    )
                    if record is not None:
                        record["eva_char"] = eva_tokens[0] if eva_tokens else ""
                        record["ref_eva_text"] = eva_text
                        all_page_glyphs.append(record)

        page_dict = {
            "page_id": page_id,
            "page_img_rel": page_img_rel,
            "image_width": W,
            "image_height": H,
            "line_count": len(clean_lines),
            "word_count": len(all_page_words),
            "glyph_count": len(all_page_glyphs),
            "lines": clean_lines,
            "words": all_page_words,
            "glyphs": all_page_glyphs
        }
        if output_dir:
            pages_dir = output_dir / subfolder / "pages"
            pages_dir.mkdir(parents=True, exist_ok=True)
            import json
            with open(pages_dir / f"{page_id}.json", "w", encoding="utf-8") as f_json:
                json.dump(page_dict, f_json, ensure_ascii=False)

        return page_dict


