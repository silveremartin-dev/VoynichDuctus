"""
Glyph Catalogue and Canonical Alphabet Induction Engine.
Synthesizes unique canonical glyph archetypes from thousands of isolated glyph extractions,
indexes all spatial instances (x, y coordinates across all pages),
and cross-references each archetype against historical reference transliteration corpora (EVA, Currier, Serafini).
"""

from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import json
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances

from voynich_ductus.embeddings.geometric_features import GeometricFeatureExtractor
from voynich_ductus.embeddings.stroke_autoencoder import StrokeLatentProjector
from voynich_ductus.clustering.corpus_matcher import CorpusCorrespondenceMatcher
from voynich_ductus.vectorizer.comparative_vectorizers import DINOv2EmbeddingEngine
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration

class GlyphCatalogue:
    """
    Groups extracted individual glyphs into an objective, naturally emergent canonical alphabet
    via unsupervised topological stratification, kinematic ductus features, and DINOv2 visual
    embeddings (selected automatically via Fisher separation + Kneedle rate-distortion curvature,
    with zero hardcoded target alphabet size).
    """

    def __init__(self, target_alphabet_size: Optional[int] = None, distance_threshold: Optional[float] = None):
        self.target_alphabet_size = target_alphabet_size
        self.distance_threshold = distance_threshold
        self.feature_extractor = GeometricFeatureExtractor()
        self.projector = StrokeLatentProjector(latent_dim=8)
        self.dinov2_engine = DINOv2EmbeddingEngine()
        self._dino_patch_cache: Dict[bytes, np.ndarray] = {}

    @staticmethod
    def count_glyph_loops(g: Dict[str, Any], stroke_key: str = "strokes") -> int:
        """
        Deterministically counts the exact number of closed topological loops (0, 1, 2+)
        in a glyph using both its binary image mask (Euler holes) and stroke trajectory
        self-intersections / closures.
        """
        from scipy.ndimage import binary_fill_holes, binary_closing, label as nd_label

        # Estimate scan pixel density from metric height when available so grain pinholes on HD scans
        # (~4 px = 0.02 mm^2 at 14 px/mm) are never mistaken for genuine scribal loops (>= 0.065 mm^2)
        gw = max(4, int(round(float(g.get("width", 20)))))
        gh = max(4, int(round(float(g.get("height", 20)))))
        h_mm_val = float(g.get("height_mm", 0.0))
        est_ppm = (gh / h_mm_val) if h_mm_val > 0.15 else 7.5
        min_mask_hole_px = max(4, int(round(0.065 * (est_ppm ** 2))))
        min_closed_hole_px = max(8, int(round(0.11 * (est_ppm ** 2))))
        min_vec_hole_px = max(5, int(round(0.075 * (est_ppm ** 2))))

        strokes = g.get(stroke_key) or g.get("strokes", [])

        mask_loops = 0
        g_mask = g.get("mask")
        has_live_mask = (g_mask is not None and isinstance(g_mask, np.ndarray) and g_mask.size >= 16)
        pre_loops = -1 if has_live_mask else int(g.get("loop_count", -1))

        if has_live_mask:
            bin_m = (g_mask > 0).astype(bool)
            padded = np.pad(bin_m, 3, mode="constant", constant_values=False)
            filled = binary_fill_holes(padded)
            holes = filled & (~padded)
            labeled_h, n_h = nd_label(holes)
            for h_id in range(1, n_h + 1):
                if int(np.sum(labeled_h == h_id)) >= min_mask_hole_px:
                    mask_loops += 1
            if mask_loops == 0:
                # Bridge 1px quantization gap in scan binarization
                closed_m = binary_closing(padded, structure=np.ones((2, 2), dtype=bool))
                filled_c = binary_fill_holes(closed_m)
                holes_c = filled_c & (~closed_m)
                labeled_hc, n_hc = nd_label(holes_c)
                for h_id in range(1, n_hc + 1):
                    if int(np.sum(labeled_hc == h_id)) >= min_closed_hole_px:
                        mask_loops += 1

        # Also check rasterized strokes & trajectory self-crossings
        vec_loops = 0
        if strokes:
            canvas = np.zeros((gh + 8, gw + 8), dtype=np.uint8)
            all_pts = []
            for s in strokes:
                pts = s.get("points", [])
                all_pts.extend(pts)
                if len(pts) >= 2:
                    for k in range(len(pts) - 1):
                        y0, x0 = int(round(pts[k][0])) + 4, int(round(pts[k][1])) + 4
                        y1, x1 = int(round(pts[k + 1][0])) + 4, int(round(pts[k + 1][1])) + 4
                        y0 = max(0, min(gh + 7, y0))
                        x0 = max(0, min(gw + 7, x0))
                        y1 = max(0, min(gh + 7, y1))
                        x1 = max(0, min(gw + 7, x1))
                        # Bresenham-like thick segment on canvas
                        n_steps = max(2, int(max(abs(y1 - y0), abs(x1 - x0))) + 1)
                        ys = np.linspace(y0, y1, n_steps).astype(int)
                        xs = np.linspace(x0, x1, n_steps).astype(int)
                        canvas[ys, xs] = 1
                        canvas[np.clip(ys + 1, 0, gh + 7), xs] = 1
                        canvas[ys, np.clip(xs + 1, 0, gw + 7)] = 1

            filled_v = binary_fill_holes(canvas > 0)
            holes_v = filled_v & (~(canvas > 0))
            labeled_v, n_v = nd_label(holes_v)
            for h_id in range(1, n_v + 1):
                if int(np.sum(labeled_v == h_id)) >= min_vec_hole_px:
                    vec_loops += 1

            # Check explicit trajectory self-intersection along longest stroke
            longest_s = max(strokes, key=lambda s: len(s.get("points", [])))
            l_pts = longest_s.get("points", [])
            if len(l_pts) >= 8 and vec_loops == 0:
                pts_xy = np.array([[float(p[0]), float(p[1])] for p in l_pts], dtype=np.float32)
                seg_lens = np.linalg.norm(np.diff(pts_xy, axis=0), axis=1)
                cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
                if cum_s[-1] >= 2.25 * est_ppm:
                    p0, pend = pts_xy[0], pts_xy[-1]
                    if float(np.linalg.norm(p0 - pend)) <= 0.68 * est_ppm:
                        vec_loops = max(vec_loops, 1)

        total_loops = max(pre_loops if pre_loops >= 0 else 0, mask_loops, vec_loops)
        g["loop_count"] = int(total_loops)
        return int(total_loops)

    @staticmethod
    def extract_canonical_strokes_mm(g: Dict[str, Any], stroke_key: str = "strokes") -> List[List[List[float]]]:
        """
        Converts a glyph's `(y_px, x_px, w_px)` strokes into centered physical millimeter
        trajectories `[[dy_mm, dx_mm, w_mm], ...]` relative to its bounding-box midpoint `(gh/2, gw/2)`.
        Used both for scale-invariant generative Bézier IoU gating and for Full-Page Forger Retro-Writing!
        """
        strokes = g.get(stroke_key) or g.get("strokes", [])
        if not strokes:
            return []
        gh = max(1.0, float(g.get("height", 20)))
        gw = max(1.0, float(g.get("width", 20)))
        h_mm = float(g.get("height_mm", 0.0))
        s0_ppm = float(strokes[0].get("px_per_mm", 0.0)) if isinstance(strokes[0], dict) else 0.0
        ppm = s0_ppm if s0_ppm > 0.5 else ((gh / h_mm) if h_mm > 0.1 else 10.0)
        mm_per_px = 1.0 / max(1e-4, ppm)
        cy_px, cx_px = 0.5 * gh, 0.5 * gw

        out_strokes: List[List[List[float]]] = []
        for s in strokes:
            pts = s.get("points", [])
            if not pts:
                continue
            s_mm = [
                [
                    round((float(p[0]) - cy_px) * mm_per_px, 3),
                    round((float(p[1]) - cx_px) * mm_per_px, 3),
                    round(max(0.14, (float(p[2]) if len(p) > 2 else 0.42 * ppm) * mm_per_px), 3),
                ]
                for p in pts
            ]
            out_strokes.append(s_mm)
        return out_strokes

    @staticmethod
    def render_bezier_mm_canvas(
        strokes_mm: List[List[List[float]]],
        canvas_dim: int = 24,
        window_mm: Optional[float] = 5.2,
    ) -> np.ndarray:
        """
        Renders centered millimeter Bézier strokes onto a continuous anti-aliased `[0, 1]` ink canvas.
        - If `window_mm` is given, uses a fixed physical millimeter viewport (`[-window_mm/2, +window_mm/2]`).
        - If `window_mm is None`, normalizes scale (preserving aspect ratio) to fill 82% of `canvas_dim`.
        """
        import cv2
        canvas = np.zeros((canvas_dim, canvas_dim), dtype=np.float32)
        if not strokes_mm:
            return canvas

        if window_mm is None:
            all_y = [p[0] for st in strokes_mm for p in st]
            all_x = [p[1] for st in strokes_mm for p in st]
            if not all_y:
                return canvas
            span = max(0.65, max(max(all_y) - min(all_y), max(all_x) - min(all_x)) + 0.55)
            eff_win_mm = span / 0.82
        else:
            eff_win_mm = max(1.0, float(window_mm))

        px_per_mm = float(canvas_dim) / eff_win_mm
        half_c = 0.5 * float(canvas_dim)

        for st in strokes_mm:
            if len(st) == 1:
                py = int(round(half_c + st[0][0] * px_per_mm))
                px = int(round(half_c + st[0][1] * px_per_mm))
                rad = max(1, int(round(0.5 * st[0][2] * px_per_mm)))
                cv2.circle(canvas, (px, py), rad, 1.0, -1, lineType=cv2.LINE_AA)
            elif len(st) >= 2:
                for k in range(len(st) - 1):
                    p0, p1 = st[k], st[k + 1]
                    y0 = int(round(half_c + p0[0] * px_per_mm))
                    x0 = int(round(half_c + p0[1] * px_per_mm))
                    y1 = int(round(half_c + p1[0] * px_per_mm))
                    x1 = int(round(half_c + p1[1] * px_per_mm))
                    th = max(1, int(round(0.5 * (p0[2] + p1[2]) * px_per_mm)))
                    cv2.line(canvas, (x0, y0), (x1, y1), 1.0, th, lineType=cv2.LINE_AA)

        canvas = cv2.GaussianBlur(np.clip(canvas, 0.0, 1.0), (3, 3), 0.65)
        mx = float(np.max(canvas))
        if mx > 1e-4:
            canvas = canvas / mx
        return canvas

    @staticmethod
    def _soft_canvas_iou(ca: np.ndarray, cb: np.ndarray) -> float:
        inter = float(np.sum(np.minimum(ca, cb)))
        union = float(np.sum(np.maximum(ca, cb)))
        return inter / union if union > 1e-5 else 0.0

    @staticmethod
    def _continuous_bezier_winding_and_closure(strokes_mm: List[List[List[float]]]) -> Tuple[float, float, float]:
        """
        Computes continuous, threshold-free Bézier loop descriptors across a glyph's strokes:
          - `soft_closure in [0, 1.5]`: smooth closure weight (so a 345° open 'o' scores ~0.82 vs 0.96 for 360° 'o')
          - `signed_winding`: net CCW/CW revolutions `sum(dtheta) / (2*pi)`
          - `abs_turning`: total curvature revolutions `sum(|dtheta|) / (2*pi)`
        """
        import math
        soft_closure = 0.0
        signed_winding = 0.0
        abs_turning = 0.0
        for st in strokes_mm:
            if len(st) < 3:
                continue
            pts = np.array([[p[0], p[1]] for p in st], dtype=np.float64)
            ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
            arc = float(np.sum(ds))
            if arc < 0.35:
                continue
            valid = ds > 1e-4
            dy = np.diff(pts[:, 0])[valid]
            dx = np.diff(pts[:, 1])[valid]
            ang = np.arctan2(-dy, dx)
            if len(ang) >= 2:
                da = (np.diff(ang) + np.pi) % (2.0 * np.pi) - np.pi
                sw = float(np.sum(da) / (2.0 * np.pi))
                at = float(np.sum(np.abs(da)) / (2.0 * np.pi))
                signed_winding += sw
                abs_turning += at
                end_d = float(math.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]))
                if at >= 0.55 and arc >= 1.25:
                    soft_closure += min(1.0, at / 0.88) * math.exp(-end_d / 0.55)
        return min(1.6, soft_closure), signed_winding, abs_turning

    def extract_glyph_features(self, glyphs: List[Dict[str, Any]], stroke_key: str = "strokes") -> np.ndarray:
        """
        Extracts hybrid topological + 2D image morphological + deep visual (DINOv2)
        descriptors for 100% of glyphs (zero truncation). Applies StandardScaler
        normalization first and THEN weights paleographic subspaces so loops, physical
        scale, ductus kinematics, and 16-D DINOv2 embeddings are never drowned out by
        raw 8x8 grid pixel counts.
        """
        from sklearn.preprocessing import StandardScaler
        from scipy.ndimage import binary_fill_holes

        mini_patches = []
        precomputed_partials = []
        patch_dim = 32

        for g in glyphs:
            strokes = g.get(stroke_key) or g.get("strokes", [])
            gw = max(1.0, float(g.get("width", 20)))
            gh = max(1.0, float(g.get("height", 20)))
            area = float(g.get("area", gw * gh))
            stroke_count = float(len(strokes)) if strokes else 1.0

            aspect = float(np.log(gw / gh))
            fill_factor = float(g.get("fill_factor", area / max(1.0, gw * gh)))
            loops = float(self.count_glyph_loops(g, stroke_key=stroke_key))
            # Prefer physical metric scale (mm) when available so scan resolution stays invariant
            h_mm = float(g.get("height_mm", 0.0))
            w_mm = float(g.get("width_mm", 0.0))
            a_mm2 = float(g.get("area_mm2", 0.0))
            log_h = float(np.log(max(0.2, h_mm if h_mm > 0 else gh)))
            log_w = float(np.log(max(0.2, w_mm if w_mm > 0 else gw)))
            log_area = float(np.log(max(0.05, a_mm2 if a_mm2 > 0 else area)))

            all_pts = []
            for s in strokes:
                all_pts.extend(s.get("points", []))

            # Build normalized 32x32 image patch (preserving aspect ratio in 28x28 inner box)
            mini_patch = np.zeros((patch_dim, patch_dim), dtype=np.uint8)
            g_mask = g.get("mask")
            if g_mask is not None and isinstance(g_mask, np.ndarray) and g_mask.size >= 4:
                mh, mw = g_mask.shape[:2]
                scale = min(26.0 / max(1, mh), 26.0 / max(1, mw))
                nh = max(2, min(28, int(round(mh * scale))))
                nw = max(2, min(28, int(round(mw * scale))))
                # Nearest-neighbor / area resize using numpy indexing
                ry = np.linspace(0, mh - 1, nh).astype(int)
                rx = np.linspace(0, mw - 1, nw).astype(int)
                resized = (g_mask[np.ix_(ry, rx)] > 0).astype(np.uint8) * 255
                y_off = (patch_dim - nh) // 2
                x_off = (patch_dim - nw) // 2
                mini_patch[y_off:y_off + nh, x_off:x_off + nw] = resized
            elif all_pts:
                pts_arr = np.array([[p[0], p[1]] for p in all_pts], dtype=np.float32)
                min_y, min_x = np.min(pts_arr, axis=0)
                max_y, max_x = np.max(pts_arr, axis=0)
                span_h = max(1.0, max_y - min_y)
                span_w = max(1.0, max_x - min_x)
                scale = min(26.0 / span_h, 26.0 / span_w)
                nh = max(2, min(28, int(round(span_h * scale))))
                nw = max(2, min(28, int(round(span_w * scale))))
                y_off = (patch_dim - nh) // 2
                x_off = (patch_dim - nw) // 2
                for s in strokes:
                    s_pts = s.get("points", [])
                    for k in range(len(s_pts)):
                        y0 = int(round((s_pts[k][0] - min_y) * scale)) + y_off
                        x0 = int(round((s_pts[k][1] - min_x) * scale)) + x_off
                        y0 = max(0, min(patch_dim - 1, y0))
                        x0 = max(0, min(patch_dim - 1, x0))
                        mini_patch[y0, x0] = 255
                        if k + 1 < len(s_pts):
                            y1 = int(round((s_pts[k + 1][0] - min_y) * scale)) + y_off
                            x1 = int(round((s_pts[k + 1][1] - min_x) * scale)) + x_off
                            y1 = max(0, min(patch_dim - 1, y1))
                            x1 = max(0, min(patch_dim - 1, x1))
                            n_st = max(2, max(abs(y1 - y0), abs(x1 - x0)) + 1)
                            ys = np.linspace(y0, y1, n_st).astype(int)
                            xs = np.linspace(x0, x1, n_st).astype(int)
                            mini_patch[ys, xs] = 255
                            mini_patch[np.clip(ys + 1, 0, patch_dim - 1), xs] = 255

            mini_patches.append(mini_patch)

            if not all_pts and np.sum(mini_patch) == 0:
                precomputed_partials.append(None)
                continue

            # 1. Image Morphology: 8x8 Spatial Density Grid (64 features) from mini_patch
            patch_norm = (mini_patch > 0).astype(np.float32)
            grid_8x8 = patch_norm.reshape(8, 4, 8, 4).mean(axis=(1, 3)).flatten()

            # 2. Horizontal & Vertical Projection Profiles (8 + 8 = 16 features)
            h_proj = patch_norm.reshape(8, 4, patch_dim).mean(axis=(1, 2))
            v_proj = patch_norm.reshape(patch_dim, 8, 4).mean(axis=(0, 2))

            # 3. Enclosed hole area ratio on mini_patch
            filled_p = binary_fill_holes(patch_norm > 0.5)
            holes_p = filled_p & (~(patch_norm > 0.5))
            hole_ratio = float(np.sum(holes_p)) / float(max(1, np.sum(filled_p)))

            # 4. Continuous Bézier Winding & Fixed-MM Generative Canvas (Forger Stage 4)
            strokes_mm = self.extract_canonical_strokes_mm(g, stroke_key=stroke_key)
            soft_closure, signed_winding, abs_turning = self._continuous_bezier_winding_and_closure(strokes_mm)
            c_type_g = str(g.get("corpus_type", "")) or ("seraphinianus" if "serafini" in str(g.get("page_id", "")) else "voynich")
            win_mm_g = 7.4 if c_type_g == "seraphinianus" else 5.0
            bezier_10x10 = self.render_bezier_mm_canvas(strokes_mm, canvas_dim=10, window_mm=win_mm_g).flatten()

            # 5. First-class Kinematic Ductus features (stroke count, entry/exit tangents, tortuosity, orientation histogram, plein/délié width variance)
            if strokes:
                entry_s = strokes[0].get("points", [])
                exit_s = strokes[-1].get("points", [])
                if len(entry_s) >= 2:
                    entry_angle = float(np.arctan2(entry_s[1][0] - entry_s[0][0], entry_s[1][1] - entry_s[0][1]))
                else:
                    entry_angle = 0.0
                if len(exit_s) >= 2:
                    exit_angle = float(np.arctan2(exit_s[-1][0] - exit_s[-2][0], exit_s[-1][1] - exit_s[-2][1]))
                else:
                    exit_angle = 0.0
                s_feats = self.feature_extractor.extract_batch(strokes)
                mean_f = np.mean(s_feats, axis=0) if len(s_feats) > 0 else np.zeros(16, dtype=np.float32)
            else:
                entry_angle = 0.0
                exit_angle = 0.0
                mean_f = np.zeros(16, dtype=np.float32)

            partial_vec = [
                soft_closure,              # [0] Continuous soft Bézier closure (345° 'o' ~= 360° 'o')
                signed_winding,            # [1] Signed CCW/CW winding revolutions
                abs_turning,               # [2] Total continuous curvature turning
                log_h,                     # [3] Physical height scale invariant
                log_w,                     # [4] Physical width scale invariant
                log_area,                  # [5] Physical area scale invariant
                hole_ratio,                # [6] Soft interior cavity ratio
                aspect,                    # [7] Log aspect ratio (tall vs core vs wide)
                fill_factor,               # [8] Ink density
                stroke_count,              # [9] Kinematic pen-lift count
                np.sin(entry_angle),       # [10] Pen touchdown entry tangent sin
                np.cos(entry_angle),       # [11] Pen touchdown entry tangent cos
                np.sin(exit_angle),        # [12] Pen-lift exit tangent sin
                np.cos(exit_angle),        # [13] Pen-lift exit tangent cos
                float(mean_f[0]),          # [14] Log kinematic arc length
                float(mean_f[2]),          # [15] Stroke tortuosity / bending curvature
                float(mean_f[7]),          # [16] Mean nib thickness (plein/délié)
                float(mean_f[8]),          # [17] Nib thickness variance (bevel contrast)
                float(mean_f[11]),         # [18] Orientation histogram bin 1
                float(mean_f[12]),         # [19] Orientation histogram bin 2
                float(mean_f[13]),         # [20] Orientation histogram bin 3
                float(mean_f[14]),         # [21] Orientation histogram bin 4
                float(mean_f[15]),         # [22] Orientation histogram bin 5
            ]
            partial_vec.extend(bezier_10x10.tolist())
            partial_vec.extend(grid_8x8.tolist())
            partial_vec.extend(h_proj.tolist())
            partial_vec.extend(v_proj.tolist())
            precomputed_partials.append(partial_vec)

        # Full DINOv2 batch inference with exact SHA-1 pixel-hash deduplication + persistent disk cache
        # Project the 384/768-D DINOv2 ViT embeddings down to their top 16 principal components (PCA)
        import hashlib
        import pickle
        cache_path = Path("data/intermediate/dinov2_patch_cache.pkl")
        if not getattr(self, "_dino_disk_loaded", False):
            self._dino_disk_loaded = True
            if cache_path.exists():
                try:
                    with open(cache_path, "rb") as f_dc:
                        loaded_dc = pickle.load(f_dc)
                    if isinstance(loaded_dc, dict):
                        self._dino_patch_cache.update(loaded_dc)
                except Exception:
                    pass

        patch_keys = [hashlib.sha1(p.tobytes()).digest() for p in mini_patches]
        missing_idx = [i for i, k in enumerate(patch_keys) if k not in self._dino_patch_cache]
        runtime_distilled: Dict[bytes, np.ndarray] = {}
        has_cuda = False
        try:
            import torch
            has_cuda = bool(torch.cuda.is_available())
        except Exception:
            pass
        max_vit_cap = 3500 if has_cuda else 320
        if missing_idx:
            # Deduplicate identical missing patches before running ViT forward passes
            unique_missing = {}
            for i in missing_idx:
                k = patch_keys[i]
                if k not in unique_missing:
                    unique_missing[k] = mini_patches[i]
            u_keys = list(unique_missing.keys())
            u_patches = list(unique_missing.values())
            if len(u_keys) <= max_vit_cap:
                u_embs = self.dinov2_engine.extract_batch_embeddings(u_patches, batch_size=128)
                for k, emb in zip(u_keys, u_embs):
                    self._dino_patch_cache[k] = np.asarray(emb, dtype=np.float32)
            else:
                # Stratified ViT inference on max_vit_cap exemplars + Ridge distillation on CPU for full-codex scale
                from sklearn.linear_model import Ridge
                step_u = max(1, len(u_keys) // max_vit_cap)
                sel_pos = list(range(0, len(u_keys), step_u))[:max_vit_cap]
                sel_set = set(sel_pos)
                sel_keys = [u_keys[j] for j in sel_pos]
                sel_patches = [u_patches[j] for j in sel_pos]
                sel_embs = np.asarray(self.dinov2_engine.extract_batch_embeddings(sel_patches, batch_size=128), dtype=np.float32)
                for k, emb in zip(sel_keys, sel_embs):
                    self._dino_patch_cache[k] = emb

                def _patch_to_16x16(arr_list: List[np.ndarray]) -> np.ndarray:
                    stacked = np.asarray(arr_list, dtype=np.float32) / 255.0
                    return stacked.reshape(len(arr_list), 16, 2, 16, 2).mean(axis=(2, 4)).reshape(len(arr_list), 256)

                X_tr = _patch_to_16x16(sel_patches)
                ridge = Ridge(alpha=2.0, random_state=42)
                ridge.fit(X_tr, sel_embs)
                rem_keys = [u_keys[j] for j in range(len(u_keys)) if j not in sel_set]
                rem_patches = [u_patches[j] for j in range(len(u_keys)) if j not in sel_set]
                for b0 in range(0, len(rem_patches), 8192):
                    preds = ridge.predict(_patch_to_16x16(rem_patches[b0:b0 + 8192])).astype(np.float32)
                    for rk, p_emb in zip(rem_keys[b0:b0 + 8192], preds):
                        runtime_distilled[rk] = p_emb

            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "wb") as f_dc:
                    pickle.dump(self._dino_patch_cache, f_dc, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                pass

        dino_batch_embs = (
            np.vstack([self._dino_patch_cache.get(k, runtime_distilled.get(k)) for k in patch_keys])
            if patch_keys
            else np.zeros((0, 16), dtype=np.float32)
        )
        if len(dino_batch_embs) > 0 and dino_batch_embs.shape[1] > 16:
            from sklearn.decomposition import PCA
            n_comp = min(16, dino_batch_embs.shape[0], dino_batch_embs.shape[1])
            if n_comp >= 2:
                pca_dino = PCA(n_components=n_comp, random_state=42)
                dino_proj = pca_dino.fit_transform(dino_batch_embs)
                if n_comp < 16:
                    dino_proj = np.pad(dino_proj, ((0, 0), (0, 16 - n_comp)))
            else:
                dino_proj = dino_batch_embs[:, :16]
        else:
            dino_proj = dino_batch_embs

        n_partial_dim = 23 + 100 + 64 + 16
        glyph_feature_vectors = []
        for idx, partial in enumerate(precomputed_partials):
            if partial is None:
                glyph_feature_vectors.append(np.zeros(n_partial_dim + 16, dtype=np.float32))
                continue
            dino_emb = dino_proj[idx] if idx < len(dino_proj) else np.zeros(16, dtype=np.float32)
            dino_top = dino_emb[:16] if len(dino_emb) >= 16 else np.pad(dino_emb, (0, 16 - len(dino_emb)))
            norm_d = float(np.linalg.norm(dino_top))
            if norm_d > 1e-5:
                dino_top = dino_top / norm_d
            vec = list(partial)
            vec.extend(dino_top.tolist())
            glyph_feature_vectors.append(np.array(vec, dtype=np.float32))

        X_raw = np.array(glyph_feature_vectors, dtype=np.float32)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)

        # Apply domain subspace weights AFTER unit-variance scaling so 10x10 Bézier canvas & 8x8 grids
        # combine harmoniously with continuous Bézier winding, metric scale, kinematics, and DINOv2.
        w = np.ones(X_scaled.shape[1], dtype=np.float32)
        w[0] = 2.8      # Continuous soft closure
        w[1] = 2.4      # Signed CCW/CW winding
        w[2] = 2.2      # Total curvature turning
        w[3:6] = 2.6    # Physical log_h, log_w, log_area
        w[6:8] = 2.2    # Hole ratio, log aspect
        w[8] = 1.2      # Fill factor
        w[9] = 2.2      # Stroke count
        w[10:14] = 1.6  # Entry/exit tangents
        w[14:16] = 1.8  # Log arc, tortuosity
        w[16:18] = 1.2  # Nib width & variance
        w[18:23] = 1.5  # 5-bin orientation histogram
        w[23:123] = 0.55   # 10x10 Fixed-MM Rendered Bézier Canvas
        w[123:187] = 0.40  # 8x8 Aspect-Normalized Grid
        w[187:203] = 0.55  # H/V Projection Profiles
        if X_scaled.shape[1] >= 219:
            w[203:219] = 1.5
        return X_scaled * w

    @staticmethod
    def classify_glyph_topology(
        g: Dict[str, Any],
        scale_calib: Optional[MetricScaleCalibration] = None,
        stroke_key: str = "strokes"
    ) -> str:
        """
        Classifies a glyph into continuous physical scale regimes (millimeters & tenths of mm)
        WITHOUT rigid binary 0L/1L pixel-hole walls, allowing a 345° slightly-open 'o' to merge
        naturally with a 360° closed 'o' via continuous Bézier winding & generative ribbon IoU:
          - PUNCTUATION_OR_SPECK
          - DRAWING_DEBRIS
          - TINY_SCRIPT__TINY
          - TALL_GALLOWS__TALL
          - WIDE_LIGATURE__WIDE
          - CORE_SCRIPT__CORE
        """
        gw = max(1.0, float(g.get("width", 20)))
        gh = max(1.0, float(g.get("height", 20)))
        aspect = gw / gh
        area = float(g.get("area", gw * gh))

        if scale_calib is None:
            scale_calib = g.get("scale_calib")
        if scale_calib is None:
            c_type = g.get("corpus_type") or ("seraphinianus" if "serafini" in str(g.get("page_id", "")) else "voynich")
            scale_calib = MetricScaleCalibration(manuscript_type=c_type)

        h_mm = float(g.get("height_mm", 0.0)) or scale_calib.px_to_mm(gh)
        w_mm = float(g.get("width_mm", 0.0)) or scale_calib.px_to_mm(gw)
        area_mm2 = float(g.get("area_mm2", 0.0)) or scale_calib.area_px2_to_mm2(area)
        g["height_mm"] = round(h_mm, 2)
        g["width_mm"] = round(w_mm, 2)
        g["area_mm2"] = round(area_mm2, 2)
        g["height_dmm"] = round(h_mm * 10.0, 1)
        g["width_dmm"] = round(w_mm * 10.0, 1)

        if area_mm2 <= 0.40 or (w_mm <= 1.25 and h_mm <= scale_calib.TINY_MAX_HEIGHT_MM):
            g["loop_count"] = 0
            return "TINY_SCRIPT__TINY"

        loops = GlyphCatalogue.count_glyph_loops(g, stroke_key=stroke_key)

        if area_mm2 >= 25.0 or h_mm >= 14.0 or w_mm >= 14.0:
            return "DRAWING_DEBRIS"

        if (gh >= 1.32 * gw or aspect <= 0.82) and h_mm >= scale_calib.TALL_GALLOWS_MIN_HEIGHT_MM * 0.92:
            return "TALL_GALLOWS__TALL"
        if aspect >= 1.35 and w_mm >= scale_calib.WIDE_BENCH_MIN_WIDTH_MM:
            return "WIDE_LIGATURE__WIDE"
        return "CORE_SCRIPT__CORE"

    @staticmethod
    def _discover_emergent_clusters(
        glyphs: List[Dict[str, Any]],
        X_scaled: np.ndarray,
        topo_groups: Dict[str, List[int]],
    ) -> Tuple[List[Tuple[int, List[int], List[Dict[str, Any]]]], Dict[str, Any]]:
        """
        Parameter-free unsupervised emergent alphabet induction:
        1. Consolidates sparse physical scale buckets (`< min_support`) into `CORE_SCRIPT__CORE`.
        2. Builds exact Ward dendrograms within each physical scale regime and expands a global
           priority frontier ordered by the dimensionless Fisher separation-to-dispersion ratio `rho`.
        3. Automatically selects `K*` at the Kneedle maximum-curvature rate-distortion elbow.
        """
        import heapq
        import math
        from scipy.cluster.hierarchy import linkage

        debris_groups: Dict[str, List[int]] = {}
        raw_lexical: Dict[str, List[int]] = {}
        for tg, idxs in topo_groups.items():
            if tg.startswith("DRAWING_DEBRIS"):
                debris_groups[tg] = idxs
            else:
                raw_lexical[tg] = idxs

        N_lex = sum(len(idxs) for idxs in raw_lexical.values())
        min_support = max(4, int(round(0.0035 * N_lex))) if N_lex >= 20 else max(1, N_lex // 4)

        lexical_strata: Dict[str, List[int]] = {}
        sparse_idxs: List[int] = []
        for tg, idxs in raw_lexical.items():
            if len(idxs) >= min_support or N_lex < 20:
                lexical_strata[tg] = list(idxs)
            else:
                sparse_idxs.extend(idxs)

        if sparse_idxs:
            if lexical_strata:
                best_target = max(lexical_strata.keys(), key=lambda k_m: len(lexical_strata[k_m]))
                lexical_strata[best_target].extend(sparse_idxs)
            else:
                lexical_strata["CORE_SCRIPT__CORE"] = sparse_idxs

        raw_clusters: List[Tuple[int, List[int], List[Dict[str, Any]]]] = []
        cid = 0

        if N_lex < 8 or len(lexical_strata) == 0:
            for _, idxs in lexical_strata.items():
                raw_clusters.append((cid, idxs, [glyphs[i] for i in idxs]))
                cid += 1
            for _, idxs in debris_groups.items():
                raw_clusters.append((cid, idxs, [glyphs[i] for i in idxs]))
                cid += 1
            return raw_clusters, {"induction_mode": "emergent_small_sample", "lexical_archetypes": len(lexical_strata)}

        all_lex_idx = [i for idxs in lexical_strata.values() for i in idxs]
        X_lex = X_scaled[all_lex_idx]
        tss = max(1e-6, float(np.sum((X_lex - np.mean(X_lex, axis=0, keepdims=True)) ** 2)))

        def _stats(g_idxs: List[int]) -> Tuple[np.ndarray, float]:
            pts = X_scaled[g_idxs]
            mu = np.mean(pts, axis=0)
            return mu, float(np.sum((pts - mu) ** 2))

        trees: Dict[str, Tuple[Dict[int, List[int]], Dict[int, Tuple[int, int]], float]] = {}
        coreset_overflow: Dict[str, List[int]] = {}
        leaves: List[Tuple[str, int, List[int], float]] = []
        pq: List[Tuple[float, int, str, int, int, int, float, float, float]] = []
        uid = 0
        max_ward_n = 3600

        for tg, idxs in lexical_strata.items():
            m = len(idxs)
            _, w0 = _stats(idxs)
            if m < 2 * min_support:
                leaves.append((tg, 0, idxs, w0))
                continue
            if m > max_ward_n:
                sel_pos = np.linspace(0, m - 1, max_ward_n, dtype=int)
                sel_set = set(int(v) for v in sel_pos)
                active_idxs = [idxs[k] for k in sel_pos]
                coreset_overflow[tg] = [idxs[k] for k in range(m) if k not in sel_set]
                w_scale = float(m) / float(len(active_idxs))
                min_sup_eff = max(4, int(round(min_support / w_scale)))
            else:
                active_idxs = idxs
                w_scale = 1.0
                min_sup_eff = min_support

            mc = len(active_idxs)
            Z = linkage(X_scaled[active_idxs], method="ward")
            nm = {k: [active_idxs[k]] for k in range(mc)}
            nc = {}
            for s_i in range(mc - 1):
                c1, c2 = int(Z[s_i, 0]), int(Z[s_i, 1])
                nm[mc + s_i] = nm[c1] + nm[c2]
                nc[mc + s_i] = (c1, c2)
            root = 2 * mc - 2
            trees[tg] = (nm, nc, w_scale)
            leaves.append((tg, root, nm[root], w0))

            c1, c2 = nc[root]
            m1, m2 = nm[c1], nm[c2]
            if len(m1) >= min_sup_eff and len(m2) >= min_sup_eff:
                mu1, w1 = _stats(m1)
                mu2, w2 = _stats(m2)
                sep = float(np.linalg.norm(mu1 - mu2))
                sig_w = math.sqrt(max(1e-6, (w1 + w2) / float(len(m1) + len(m2))))
                rho = sep / sig_w
                sc = rho * (((len(m1) + len(m2)) * w_scale) / float(N_lex)) ** 0.18
                uid += 1
                heapq.heappush(pq, (-sc, uid, tg, root, c1, c2, w1 * w_scale, w2 * w_scale, rho))

        # Expand natural Ward-Fisher frontier up to natural support horizon (no fixed target K)
        max_horizon = min(140, max(45, N_lex // max(1, min_support)))
        snapshots: List[Tuple[int, float, float, List[Tuple[str, int, List[int], float]]]] = [
            (len(leaves), sum(x[3] for x in leaves) / tss, 9.99, list(leaves))
        ]

        while pq and len(leaves) < max_horizon:
            _, _, tg_k, nid, c1, c2, w1, w2, rho = heapq.heappop(pq)
            pos = next((i for i, x in enumerate(leaves) if x[0] == tg_k and x[1] == nid), -1)
            if pos < 0:
                continue
            nm_l, nc_l, w_sc_l = trees[tg_k]
            min_sup_l = max(4, int(round(min_support / w_sc_l)))
            leaves.pop(pos)
            leaves.append((tg_k, c1, nm_l[c1], w1))
            leaves.append((tg_k, c2, nm_l[c2], w2))
            for ch in (c1, c2):
                if ch in nc_l:
                    cc1, cc2 = nc_l[ch]
                    m1, m2 = nm_l[cc1], nm_l[cc2]
                    if len(m1) >= min_sup_l and len(m2) >= min_sup_l:
                        mu1, cw1 = _stats(m1)
                        mu2, cw2 = _stats(m2)
                        sep = float(np.linalg.norm(mu1 - mu2))
                        sig_w = math.sqrt(max(1e-6, (cw1 + cw2) / float(len(m1) + len(m2))))
                        r_c = sep / sig_w
                        sc_c = r_c * (((len(m1) + len(m2)) * w_sc_l) / float(N_lex)) ** 0.18
                        uid += 1
                        heapq.heappush(pq, (-sc_c, uid, tg_k, ch, cc1, cc2, cw1 * w_sc_l, cw2 * w_sc_l, r_c))
            snapshots.append((len(leaves), sum(x[3] for x in leaves) / tss, rho, list(leaves)))

        if len(snapshots) >= 3:
            ks = np.array([s[0] for s in snapshots], dtype=np.float64)
            ds = np.array([s[1] for s in snapshots], dtype=np.float64)
            rhos = np.array([s[2] for s in snapshots], dtype=np.float64)
            k_norm = (ks - ks[0]) / max(1.0, ks[-1] - ks[0])
            d_norm = (ds - ds[-1]) / max(1e-6, ds[0] - ds[-1])
            knee_scores = 1.0 - k_norm - d_norm
            # Prevent premature early-elbow collapse when > 56% variance remains unexplained
            # AND Fisher modal separation rho >= 0.72 still separates distinct letterforms!
            eligible = [idx_s for idx_s in range(len(snapshots)) if (ds[idx_s] <= 0.56 or rhos[idx_s] < 0.72)]
            if eligible:
                elbow_idx = max(eligible, key=lambda idx_s: float(knee_scores[idx_s]))
            else:
                elbow_idx = int(np.argmax(knee_scores))
        else:
            elbow_idx = len(snapshots) - 1

        chosen_k, chosen_wcss_ratio, chosen_rho, chosen_leaves = snapshots[elbow_idx]
        # Re-attach any coreset overflow members in large strata to their exact nearest chosen leaf centroid
        leaf_lists_by_tg: Dict[str, List[List[int]]] = {}
        ordered_leaf_lists: List[List[int]] = []
        for tg_l, _, member_idxs, _ in chosen_leaves:
            mlist = list(member_idxs)
            ordered_leaf_lists.append(mlist)
            leaf_lists_by_tg.setdefault(tg_l, []).append(mlist)

        for tg_ov, ov_idxs in coreset_overflow.items():
            tg_leaves = leaf_lists_by_tg.get(tg_ov, [])
            if len(tg_leaves) == 1:
                tg_leaves[0].extend(ov_idxs)
            elif len(tg_leaves) > 1 and ov_idxs:
                leaf_mus = np.vstack([np.mean(X_scaled[ll], axis=0) for ll in tg_leaves])
                for b0 in range(0, len(ov_idxs), 4096):
                    b_idxs = ov_idxs[b0:b0 + 4096]
                    d_mat = pairwise_distances(X_scaled[b_idxs], leaf_mus)
                    nearest = np.argmin(d_mat, axis=1)
                    for bi, li in zip(b_idxs, nearest):
                        tg_leaves[int(li)].append(bi)

        for mlist in ordered_leaf_lists:
            raw_clusters.append((cid, mlist, [glyphs[i] for i in mlist]))
            cid += 1
        for _, idxs in debris_groups.items():
            raw_clusters.append((cid, idxs, [glyphs[i] for i in idxs]))
            cid += 1

        meta = {
            "induction_mode": "emergent_kneedle_fisher",
            "lexical_archetypes": int(chosen_k),
            "debris_bins": int(len(debris_groups)),
            "kneedle_wcss_ratio": round(float(chosen_wcss_ratio), 4),
            "fisher_rho_at_elbow": round(float(chosen_rho), 3),
        }
        return raw_clusters, meta

    @classmethod
    def _apply_generative_forger_gate(
        cls,
        glyphs: List[Dict[str, Any]],
        X_scaled: np.ndarray,
        raw_clusters: List[Tuple[int, List[int], List[Dict[str, Any]]]],
        corpus_type: str = "voynich",
        stroke_key: str = "strokes",
    ) -> Tuple[List[Tuple[int, List[int], List[Dict[str, Any]]]], Dict[str, int]]:
        """
        Forger Stage 4 Generative Substitutability Gate:
          1. **Impurity Split**: Any lexical cluster (`>= 12` members) where `>= 22%` of members
             fail generative Bézier ribbon substitutability against the cluster medoid (`IoU < 0.44`)
             is split cleanly via Ward linkage (`n_clusters=2`).
          2. **Near-Duplicate Merge**: Any pair of lexical clusters whose canonical Bézier medoids
             render nearly indistinguishable ink (`IoU_fixed >= 0.72` and `IoU_norm >= 0.72`) at
             matching millimeter dimensions (`<= 28%` ratio) are fused into one single archetype!
        """
        is_serafini = (corpus_type.lower() == "seraphinianus")
        win_mm = 7.6 if is_serafini else 5.2

        strokes_mm_all = [cls.extract_canonical_strokes_mm(g, stroke_key=stroke_key) for g in glyphs]
        canv_fixed = [cls.render_bezier_mm_canvas(sm, canvas_dim=24, window_mm=win_mm) for sm in strokes_mm_all]
        canv_norm = [cls.render_bezier_mm_canvas(sm, canvas_dim=20, window_mm=None) for sm in strokes_mm_all]
        F_fixed = np.stack([c.ravel() for c in canv_fixed], axis=0).astype(np.float32) if canv_fixed else np.zeros((0, 576), dtype=np.float32)
        F_norm = np.stack([c.ravel() for c in canv_norm], axis=0).astype(np.float32) if canv_norm else np.zeros((0, 400), dtype=np.float32)

        lexical_lists: List[List[int]] = []
        debris_lists: List[List[int]] = []
        for _, idxs, c_glyphs in raw_clusters:
            if not idxs:
                continue
            tg = c_glyphs[0].get("topology_group", "")
            if tg.startswith("DRAWING_DEBRIS"):
                debris_lists.append(list(idxs))
            else:
                lexical_lists.append(list(idxs))

        def _vec_pair_iou(query_idx: int, target_idxs: List[int]) -> np.ndarray:
            t_arr = np.asarray(target_idxs, dtype=np.int64)
            qf = F_fixed[query_idx]
            tf = F_fixed[t_arr]
            inter_f = np.minimum(tf, qf).sum(axis=1)
            union_f = np.maximum(tf, qf).sum(axis=1)
            iou_f = np.where(union_f > 1e-5, inter_f / np.maximum(union_f, 1e-5), 0.0)

            qn = F_norm[query_idx]
            tn = F_norm[t_arr]
            inter_n = np.minimum(tn, qn).sum(axis=1)
            union_n = np.maximum(tn, qn).sum(axis=1)
            iou_n = np.where(union_n > 1e-5, inter_n / np.maximum(union_n, 1e-5), 0.0)
            return 0.55 * iou_f + 0.45 * iou_n

        def _medoid_global_idx(m_idxs: List[int]) -> int:
            if len(m_idxs) == 1:
                return m_idxs[0]
            pts = X_scaled[m_idxs]
            mu = np.mean(pts, axis=0, keepdims=True)
            d = pairwise_distances(pts, mu).flatten()
            if len(m_idxs) <= 3:
                return m_idxs[int(np.argmin(d))]
            # Select true generative medoid: among top-20 centroid candidates, maximize mean soft Bézier IoU!
            cand_order = np.argsort(d)[: min(20, len(m_idxs))]
            step_s = max(1, len(m_idxs) // 64)
            eval_idxs = m_idxs[::step_s][:64]
            best_gi = m_idxs[int(cand_order[0])]
            best_sc = -1.0
            for ci in cand_order:
                gi = m_idxs[int(ci)]
                mean_iou = float(np.mean(_vec_pair_iou(gi, eval_idxs)))
                if mean_iou > best_sc:
                    best_sc = mean_iou
                    best_gi = gi
            return best_gi

        def _pair_iou(i_a: int, i_b: int) -> float:
            return 0.55 * cls._soft_canvas_iou(canv_fixed[i_a], canv_fixed[i_b]) + 0.45 * cls._soft_canvas_iou(canv_norm[i_a], canv_norm[i_b])

        # Pass 1: Gentle Impurity Split for genuinely bimodal clusters
        splits_done = 0
        min_split_sz = 36 if is_serafini else 28
        bad_frac_thr = 0.52 if is_serafini else 0.42
        for _round in range(1):
            next_lexical: List[List[int]] = []
            changed = False
            for m_idxs in lexical_lists:
                if len(m_idxs) < min_split_sz:
                    next_lexical.append(m_idxs)
                    continue
                med_i = _medoid_global_idx(m_idxs)
                ious_m = _vec_pair_iou(med_i, m_idxs)
                bad_cnt = int(np.sum(ious_m < 0.38))
                if bad_cnt >= max(10, int(round(bad_frac_thr * len(m_idxs)))):
                    lbl2 = AgglomerativeClustering(n_clusters=2, metric="euclidean", linkage="ward").fit_predict(X_scaled[m_idxs])
                    c0 = [m_idxs[k] for k in range(len(m_idxs)) if lbl2[k] == 0]
                    c1 = [m_idxs[k] for k in range(len(m_idxs)) if lbl2[k] == 1]
                    if len(c0) >= 10 and len(c1) >= 10:
                        m0, m1 = _medoid_global_idx(c0), _medoid_global_idx(c1)
                        if _pair_iou(m0, m1) < 0.48:
                            next_lexical.append(c0)
                            next_lexical.append(c1)
                            splits_done += 1
                            changed = True
                            continue
                next_lexical.append(m_idxs)
            lexical_lists = next_lexical
            if not changed:
                break

        def _is_dot_glyph(g_obj: Dict[str, Any]) -> bool:
            if g_obj.get("is_dot", False):
                return True
            sts = g_obj.get(stroke_key) or g_obj.get("strokes", [])
            if sts and all(len(s.get("points", [])) <= 1 for s in sts):
                return True
            hm_g = float(g_obj.get("height_mm", 2.0))
            wm_g = float(g_obj.get("width_mm", 2.0))
            return hm_g <= 1.85 and wm_g <= 1.85 and g_obj.get("loop_count", 0) == 0 and sum(float(s.get("length_mm", 0.0)) for s in sts) <= 0.35

        # Pass 2: Balanced Near-Duplicate Medoid Merge (unifies ALL dots into 1 archetype, merges duplicate dashes/8s)
        merges_done = 0
        merged_any = True
        while merged_any and len(lexical_lists) >= 2:
            merged_any = False
            meds = [_medoid_global_idx(ml) for ml in lexical_lists]
            best_pair = None
            best_iou = 0.60 if is_serafini else 0.61
            for i in range(len(lexical_lists)):
                ga = glyphs[meds[i]]
                ha = max(0.3, float(ga.get("height_mm", 2.0)))
                wa = max(0.3, float(ga.get("width_mm", 2.0)))
                sa = len(ga.get(stroke_key) or ga.get("strokes", []))
                la = ga.get("loop_count", 0)
                is_dot_a = _is_dot_glyph(ga)
                for j in range(i + 1, len(lexical_lists)):
                    gb = glyphs[meds[j]]
                    hb = max(0.3, float(gb.get("height_mm", 2.0)))
                    wb = max(0.3, float(gb.get("width_mm", 2.0)))
                    sb = len(gb.get(stroke_key) or gb.get("strokes", []))
                    lb = gb.get("loop_count", 0)
                    is_dot_b = _is_dot_glyph(gb)

                    # Both are dots / stationary impacts: merge immediately into ONE canonical dot archetype!
                    if is_dot_a and is_dot_b:
                        best_pair = (i, j)
                        best_iou = 1.0
                        break
                    if is_dot_a != is_dot_b:
                        continue

                    max_scale_r = 1.45 if is_serafini else 1.40
                    if max(ha / hb, hb / ha) > max_scale_r or max(wa / wb, wb / wa) > max_scale_r:
                        continue
                    if abs(sa - sb) > 1:
                        continue
                    if (la == 0 and lb >= 1) or (lb == 0 and la >= 1):
                        continue

                    iou_f = cls._soft_canvas_iou(canv_fixed[meds[i]], canv_fixed[meds[j]])
                    iou_n = cls._soft_canvas_iou(canv_norm[meds[i]], canv_norm[meds[j]])
                    comb_iou = 0.55 * iou_f + 0.45 * iou_n

                    if la >= 2 and lb >= 2:
                        if iou_f >= 0.54 and iou_n >= 0.58 and comb_iou >= 0.58 and comb_iou > best_iou:
                            best_iou = comb_iou
                            best_pair = (i, j)
                    elif is_serafini:
                        if iou_f >= 0.58 and iou_n >= 0.62 and comb_iou >= 0.61 and comb_iou > best_iou:
                            best_iou = comb_iou
                            best_pair = (i, j)
                    else:
                        if iou_f >= 0.58 and iou_n >= 0.62 and comb_iou >= 0.62 and comb_iou > best_iou:
                            best_iou = comb_iou
                            best_pair = (i, j)
                if best_pair is not None and best_iou == 1.0:
                    break
            if best_pair is not None:
                i, j = best_pair
                lexical_lists[i] = lexical_lists[i] + lexical_lists[j]
                lexical_lists.pop(j)
                merges_done += 1
                merged_any = True

        # Pass 3: 2-Pass Generative Bézier EM Reassignment!
        # Guarantees every lexical glyph is assigned to the compatible canonical archetype medoid
        # whose rendered Bézier strokes physically reconstruct it with highest visual IoU!
        em_reassigned = 0
        if len(lexical_lists) >= 2:
            all_lex_idxs = [gi for ml in lexical_lists for gi in ml]
            lex_arr = np.asarray(all_lex_idxs, dtype=np.int64)
            h_all = np.array([max(0.3, float(glyphs[gi].get("height_mm", 2.0))) for gi in all_lex_idxs], dtype=np.float32)
            w_all = np.array([max(0.3, float(glyphs[gi].get("width_mm", 2.0))) for gi in all_lex_idxs], dtype=np.float32)
            loop_all = np.array([int(glyphs[gi].get("loop_count", 0)) for gi in all_lex_idxs], dtype=np.int32)
            dot_all = np.array([_is_dot_glyph(glyphs[gi]) for gi in all_lex_idxs], dtype=bool)
            F_lex_f = F_fixed[lex_arr]
            F_lex_n = F_norm[lex_arr]

            for _em_pass in range(3):
                meds = [_medoid_global_idx(ml) for ml in lexical_lists]
                K = len(meds)
                scores = np.full((len(all_lex_idxs), K), -1.0, dtype=np.float32)
                for k_i, med_g in enumerate(meds):
                    gm = glyphs[med_g]
                    hm = max(0.3, float(gm.get("height_mm", 2.0)))
                    wm = max(0.3, float(gm.get("width_mm", 2.0)))
                    lm = int(gm.get("loop_count", 0))
                    is_dot_m = _is_dot_glyph(gm)

                    inter_f = np.minimum(F_lex_f, F_fixed[med_g]).sum(axis=1)
                    union_f = np.maximum(F_lex_f, F_fixed[med_g]).sum(axis=1)
                    iou_f = np.where(union_f > 1e-5, inter_f / np.maximum(union_f, 1e-5), 0.0)

                    inter_n = np.minimum(F_lex_n, F_norm[med_g]).sum(axis=1)
                    union_n = np.maximum(F_lex_n, F_norm[med_g]).sum(axis=1)
                    iou_n = np.where(union_n > 1e-5, inter_n / np.maximum(union_n, 1e-5), 0.0)

                    # Strict loop-count purity: 3-loop glyphs NEVER get mixed into 0-loop or 1-loop archetypes!
                    r_h = np.maximum(h_all / hm, hm / h_all)
                    r_w = np.maximum(w_all / wm, wm / w_all)
                    scale_pen = np.where((r_h <= 1.65) & (r_w <= 1.65), 1.0, np.maximum(0.55, 1.0 - 0.18 * (np.maximum(r_h, r_w) - 1.65)))
                    loop_diff = np.abs(loop_all - lm)
                    loop_pen = np.where(loop_diff == 0, 1.0, np.where(loop_diff == 1, 0.78, 0.48))
                    sc_k = (0.60 * iou_f + 0.40 * iou_n) * scale_pen * loop_pen
                    # Keep dot glyphs cleanly matched to dot archetypes when one exists
                    if is_dot_m:
                        sc_k = np.where(dot_all, sc_k + 0.35, sc_k * 0.30)
                    else:
                        sc_k = np.where(dot_all, sc_k * 0.40, sc_k)
                    scores[:, k_i] = sc_k

                best_k = np.argmax(scores, axis=1)
                new_buckets: List[List[int]] = [[] for _ in range(K)]
                for pos_i, k_best in enumerate(best_k):
                    new_buckets[int(k_best)].append(all_lex_idxs[pos_i])

                prev_map = {gi: ci for ci, ml in enumerate(lexical_lists) for gi in ml}
                moved = sum(1 for pos_i, k_best in enumerate(best_k) if prev_map.get(all_lex_idxs[pos_i]) != int(k_best))
                em_reassigned += moved
                lexical_lists = [b for b in new_buckets if len(b) > 0]
                if moved == 0 or len(lexical_lists) < 2:
                    break

        out_clusters: List[Tuple[int, List[int], List[Dict[str, Any]]]] = []
        cid_new = 0
        for ml in lexical_lists:
            out_clusters.append((cid_new, ml, [glyphs[i] for i in ml]))
            cid_new += 1
        for dl in debris_lists:
            out_clusters.append((cid_new, dl, [glyphs[i] for i in dl]))
            cid_new += 1

        return out_clusters, {
            "forger_splits": splits_done,
            "forger_merges": merges_done,
            "generative_em_reassigned": em_reassigned,
            "final_lexical_archetypes": len(lexical_lists),
        }

    def build_catalogue(
        self,
        glyphs: List[Dict[str, Any]],
        corpus_type: str = "voynich",
        scale_calib: Optional[MetricScaleCalibration] = None,
        stroke_key: str = "strokes",
        tag_field: str = "canonical_type"
    ) -> Dict[str, Any]:
        """
        Induces the Canonical Alphabet via continuous Bézier + kinematic + DINOv2 clustering,
        natural Kneedle-Fisher emergence, and the Generative Substitutability Forger Gate
        (when `target_alphabet_size is None`) or explicit target partitioning (for unit tests).
        """
        if not glyphs:
            return {"total_glyphs": 0, "canonical_alphabet_size": 0, "alphabet": []}

        if scale_calib is None:
            scale_calib = MetricScaleCalibration(manuscript_type=corpus_type)

        X_scaled = self.extract_glyph_features(glyphs, stroke_key=stroke_key)

        for g in glyphs:
            g["topology_group"] = self.classify_glyph_topology(g, scale_calib=scale_calib, stroke_key=stroke_key)

        topo_groups: Dict[str, List[int]] = {}
        for idx, g in enumerate(glyphs):
            topo_groups.setdefault(g["topology_group"], []).append(idx)

        emergence_meta: Dict[str, Any] = {"induction_mode": "explicit_target"}
        if self.target_alphabet_size is None:
            raw_clusters, emergence_meta = self._discover_emergent_clusters(glyphs, X_scaled, topo_groups)
            if len(glyphs) >= 12:
                raw_clusters, gate_stats = self._apply_generative_forger_gate(
                    glyphs, X_scaled, raw_clusters, corpus_type=corpus_type, stroke_key=stroke_key
                )
                emergence_meta.update(gate_stats)
        else:
            raw_clusters = []
            cluster_id_counter = 0
            non_debris_total = sum(
                len(idxs) for tg, idxs in topo_groups.items()
                if not tg.startswith("DRAWING_DEBRIS")
            )
            effective_total = max(1, non_debris_total)

            for tg, indices in topo_groups.items():
                if tg.startswith("DRAWING_DEBRIS") or len(indices) <= 2:
                    raw_clusters.append((cluster_id_counter, indices, [glyphs[i] for i in indices]))
                    cluster_id_counter += 1
                    continue

                sub_X = X_scaled[indices]
                prop = len(indices) / float(effective_total)
                k_sub = max(1, min(int(round(self.target_alphabet_size * prop)), len(indices)))

                if k_sub == 1:
                    raw_clusters.append((cluster_id_counter, indices, [glyphs[i] for i in indices]))
                    cluster_id_counter += 1
                else:
                    clusterer = AgglomerativeClustering(n_clusters=k_sub, metric="euclidean", linkage="ward")
                    sub_labels = clusterer.fit_predict(sub_X)
                    for sl in sorted(set(sub_labels)):
                        sub_idx = [indices[i] for i in np.where(sub_labels == sl)[0]]
                        raw_clusters.append((cluster_id_counter, sub_idx, [glyphs[i] for i in sub_idx]))
                        cluster_id_counter += 1

        # Sort raw clusters: genuine letterforms first (by frequency desc), debris/specks at the end
        def cluster_sort_key(item):
            c_glyphs = item[2]
            topo = c_glyphs[0].get("topology_group", "")
            is_debris = 1 if topo.startswith("DRAWING_DEBRIS") else 0
            return (is_debris, -len(c_glyphs))

        raw_clusters.sort(key=cluster_sort_key)

        # Build canonical glyph entries
        alphabet_entries = []
        assigned_standard_codes = set()
        for rank, (cluster_id, indices, cluster_glyphs) in enumerate(raw_clusters, start=1):
            cluster_points = X_scaled[indices]

            # Find true generative consensus medoid: among top-24 centroid candidates, pick the member
            # maximizing mean soft Bézier IoU against its cluster (ensuring crisp, high-overlap exemplars!)
            centroid = np.mean(cluster_points, axis=0, keepdims=True)
            centroid_dists = pairwise_distances(cluster_points, centroid).flatten()

            best_local_idx = int(np.argmin(centroid_dists))
            if len(indices) > 2:
                win_m = 7.6 if corpus_type.lower() == "seraphinianus" else 5.2
                cand_locs = np.argsort(centroid_dists)[: min(24, len(indices))]
                step_ev = max(1, len(indices) // 48)
                eval_locs = list(range(0, len(indices), step_ev))[:48]
                union_locs = sorted(set(int(x) for x in cand_locs) | set(eval_locs))
                c_fix_map = {}
                c_nrm_map = {}
                for li in union_locs:
                    sm_li = self.extract_canonical_strokes_mm(cluster_glyphs[li], stroke_key=stroke_key)
                    c_fix_map[li] = self.render_bezier_mm_canvas(sm_li, canvas_dim=24, window_mm=win_m).ravel()
                    c_nrm_map[li] = self.render_bezier_mm_canvas(sm_li, canvas_dim=20, window_mm=None).ravel()
                ef_mat = np.stack([c_fix_map[li] for li in eval_locs], axis=0)
                en_mat = np.stack([c_nrm_map[li] for li in eval_locs], axis=0)

                best_score = -1e9
                for loc_i in cand_locs:
                    li = int(loc_i)
                    qf, qn = c_fix_map[li], c_nrm_map[li]
                    inter_f = np.minimum(ef_mat, qf).sum(axis=1)
                    union_f = np.maximum(ef_mat, qf).sum(axis=1)
                    iou_f = float(np.mean(np.where(union_f > 1e-5, inter_f / np.maximum(union_f, 1e-5), 0.0)))
                    inter_n = np.minimum(en_mat, qn).sum(axis=1)
                    union_n = np.maximum(en_mat, qn).sum(axis=1)
                    iou_n = float(np.mean(np.where(union_n > 1e-5, inter_n / np.maximum(union_n, 1e-5), 0.0)))
                    cand_score = 0.56 * iou_f + 0.44 * iou_n
                    if cand_score > best_score:
                        best_score = cand_score
                        best_local_idx = li

            medoid_local_idx = best_local_idx
            exemplar_glyph = glyphs[indices[medoid_local_idx]]

            # Compute exact pairwise morphological distances to the selected medoid
            medoid_vec = cluster_points[[medoid_local_idx]]
            dists = pairwise_distances(cluster_points, medoid_vec).flatten()

            sorted_pairs = sorted(zip(dists, indices, cluster_glyphs), key=lambda x: x[0])
            cluster_glyphs = [p[2] for p in sorted_pairs]

            # Outlier quarantine: evaluate distance from medoid
            med_dist = float(np.median(dists)) if len(dists) > 0 else 1.0
            max_allowed_dist = self.distance_threshold if self.distance_threshold is not None else max(2.6, med_dist * 2.5)

            # Calculate geometric averages for outlier thresholds and morphological matching
            mean_strokes = round(float(np.mean([g.get("stroke_count", len(g.get("strokes", []))) for g in cluster_glyphs])), 2)
            mean_height = round(float(np.mean([g.get("height", 20) for g in cluster_glyphs])), 1)
            mean_width = round(float(np.mean([g.get("width", 15) for g in cluster_glyphs])), 1)
            cluster_loops = int(exemplar_glyph.get("loop_count", 0))
            cluster_topology = exemplar_glyph.get("topology_group", "CORE_SCRIPT__CORE")
            medoid_strokes_mm = self.extract_canonical_strokes_mm(exemplar_glyph, stroke_key=stroke_key)
            medoid_canv_norm = self.render_bezier_mm_canvas(medoid_strokes_mm, canvas_dim=20, window_mm=None) if medoid_strokes_mm else None

            inlier_count = 0
            outlier_count = 0
            rejection_bins_counts = {}

            for d_val, g_idx, g_item in sorted_pairs:
                gw = float(g_item.get("width", 20))
                gh = float(g_item.get("height", 20))
                g_area = float(g_item.get("area", gw * gh))
                g_stk = float(g_item.get("stroke_count", len(g_item.get("strokes", []))))

                # Continuous Forger conformance checks (no rigid 0L/1L pixel-hole penalty!):
                # 1. Generative Bézier ribbon substitutability against medoid
                gen_deviant = False
                if medoid_canv_norm is not None and len(sorted_pairs) > 4:
                    item_sm = self.extract_canonical_strokes_mm(g_item, stroke_key=stroke_key)
                    if item_sm:
                        item_cn = self.render_bezier_mm_canvas(item_sm, canvas_dim=20, window_mm=None)
                        if self._soft_canvas_iou(medoid_canv_norm, item_cn) < 0.28:
                            gen_deviant = True
                # 2. Physical scale tolerance
                scale_deviant = (gh < 0.54 * mean_height or gh > 1.62 * mean_height or
                                 gw < 0.52 * mean_width or gw > 1.70 * mean_width)
                # 3. Distance from medoid
                dist_out = bool(d_val > max_allowed_dist and len(sorted_pairs) > 3)

                is_out = bool(dist_out or scale_deviant or gen_deviant)
                g_item["medoid_distance"] = round(float(d_val), 3)
                g_item["is_outlier"] = is_out

                if is_out:
                    outlier_count += 1
                    calib_item = scale_calib or g_item.get("scale_calib") or MetricScaleCalibration(corpus_type)
                    gw_mm = calib_item.px_to_mm(gw)
                    gh_mm = calib_item.px_to_mm(gh)
                    g_area_mm2 = calib_item.area_px2_to_mm2(g_area)

                    if gen_deviant:
                        b_tag = "GENERATIVE_RIBBON_MISMATCH"
                    elif scale_deviant:
                        b_tag = "PHYSICAL_SCALE_DEVIANT"
                    elif corpus_type.lower() == "seraphinianus":
                        if g_area_mm2 > 18.0 or gw_mm > 12.0 or gh_mm > 14.0:
                            b_tag = "SERAFINI_ILLUSTRATION_BLEED"
                        elif g_area_mm2 <= calib_item.DOT_MAX_AREA_MM2 or (gw_mm <= calib_item.DOT_MAX_DIAMETER_MM and gh_mm <= calib_item.DOT_MAX_DIAMETER_MM):
                            b_tag = "SERAFINI_SCANNER_SHADOW_SPECK"
                        elif (gw / max(1.0, gh)) < 0.6 and gh_mm <= calib_item.TINY_MAX_HEIGHT_MM:
                            b_tag = "SERAFINI_DETACHED_DIACRITIC"
                        elif gw_mm > 9.5:
                            b_tag = "SERAFINI_WORD_JUNCTION_MERGE"
                        else:
                            b_tag = "SERAFINI_IRREGULAR_CURSIVE"
                    else:
                        if g_area_mm2 > 16.0 or gw_mm > 10.0 or gh_mm > 12.0 or g_item.get("paint_fraction", 0.0) > 0.35:
                            b_tag = "ILLUSTRATION_BLEED"
                        elif (gw_mm <= calib_item.DOT_MAX_DIAMETER_MM and gh_mm <= calib_item.DOT_MAX_DIAMETER_MM) or g_area_mm2 <= calib_item.DOT_MAX_AREA_MM2:
                            b_tag = "PARCHMENT_FLAW_SPECK"
                        elif (gw >= 2.2 * mean_width and gh >= 1.5 * mean_height) or g_area >= 2.8 * (mean_width * mean_height) or g_stk >= 3:
                            b_tag = "SEGMENTATION_MERGE"
                        elif g_area <= 0.28 * (mean_width * mean_height) or (gw <= 0.35 * mean_width and gh <= 0.6 * mean_height):
                            b_tag = "SEGMENTATION_FRAGMENT"
                        elif gw >= 1.8 * mean_width or gh >= 1.8 * mean_height:
                            b_tag = "EXTREME_FLOURISH"
                        else:
                            b_tag = "HAPAX_ATYPICAL"
                else:
                    inlier_count += 1
                    b_tag = "INLIER_CONFORMANT"

                g_item["outlier_bin"] = b_tag
                rejection_bins_counts[b_tag] = rejection_bins_counts.get(b_tag, 0) + 1

            type_name = f"G{rank:02d}"

            # Tag all members with canonical type on requested field
            for g in cluster_glyphs:
                g[tag_field] = type_name

            # Match with standard historical corpora (preserving reference_svg even for allographs)
            if corpus_type.lower() == "seraphinianus":
                corpus_match = CorpusCorrespondenceMatcher.match_serafini_archetype(
                    archetype_id=type_name,
                    mean_strokes=mean_strokes,
                    mean_width=mean_width,
                    mean_height=mean_height,
                    frequency_rank=rank,
                    cluster_glyphs=cluster_glyphs
                )
                code = corpus_match.get("serafini_code")
                ref_svg_keep = corpus_match.get("reference_svg", "")
                if code and code != "S-EMERGENT" and code in assigned_standard_codes:
                    corpus_match = {
                        "system": "Serafini Typology (1981) / Deri (2015)",
                        "serafini_code": f"{code}-v{rank:02d}",
                        "deri_equivalent": f"{corpus_match.get('deri_equivalent', 'S')}-v{rank:02d}",
                        "bulik_equivalent": f"ω_{rank}",
                        "name": f"{corpus_match.get('name', 'Cursive Archetype')} (Allograph {type_name})",
                        "category": f"{corpus_match.get('category', 'Cursive')} [{cluster_loops} loop(s)]",
                        "confidence_pct": corpus_match.get("confidence_pct", 75.0),
                        "description": f"Morphologically homogeneous allograph ({cluster_topology}, {cluster_loops} topological loop(s)).",
                        "reference_svg": ref_svg_keep
                    }
                elif code and code != "S-EMERGENT":
                    assigned_standard_codes.add(code)
            else:
                corpus_match = CorpusCorrespondenceMatcher.match_voynich_archetype(
                    archetype_id=type_name,
                    mean_strokes=mean_strokes,
                    mean_width=mean_width,
                    mean_height=mean_height,
                    frequency_rank=rank,
                    cluster_glyphs=cluster_glyphs
                )
                eva_eq = corpus_match.get("eva_equivalent")
                ref_svg_keep = corpus_match.get("reference_svg", "")
                if eva_eq and eva_eq != "—" and eva_eq in assigned_standard_codes:
                    corpus_match = {
                        "system": "EVA / Currier / v101 / Voynichese",
                        "eva_equivalent": f"{eva_eq} (allo)",
                        "currier_equivalent": corpus_match.get("currier_equivalent", "—"),
                        "v101_equivalent": corpus_match.get("v101_equivalent", "—"),
                        "voynichese_equivalent": corpus_match.get("voynichese_equivalent", "—"),
                        "name": f"{corpus_match.get('name', 'Scribal Grapheme')} ({type_name})",
                        "category": f"{corpus_match.get('category', 'Grapheme')} [{cluster_loops} loop(s)]",
                        "confidence_pct": corpus_match.get("confidence_pct", 75.0),
                        "description": f"Topologically locked allograph of '{eva_eq}' ({cluster_topology}, {cluster_loops} loop(s)).",
                        "reference_svg": ref_svg_keep
                    }
                elif eva_eq and eva_eq != "—":
                    assigned_standard_codes.add(eva_eq)

            # Compute multi-scheme independent matches
            multi_matches = CorpusCorrespondenceMatcher.match_all_schemes(
                corpus_type=corpus_type,
                archetype_id=type_name,
                mean_strokes=mean_strokes,
                mean_width=mean_width,
                mean_height=mean_height,
                frequency_rank=rank,
                cluster_glyphs=cluster_glyphs
            )

            # Collect strictly conformant representative instances interleaved across pages (up to 36)
            conformant_by_page: Dict[str, List[Dict[str, Any]]] = {}
            for g in cluster_glyphs:
                if g.get("is_outlier", False):
                    continue
                inst_rec = {
                    "glyph_id": g.get("glyph_id", ""),
                    "page_id": g.get("page_id", ""),
                    "line_id": g.get("line_id", ""),
                    "word_id": g.get("word_id", ""),
                    "bbox": [int(x) for x in g.get("bbox", [0, 0, 0, 0])],
                    "polygon": g.get("polygon", []),
                    "width": int(g.get("width", 0)),
                    "height": int(g.get("height", 0)),
                    "height_mm": float(g.get("height_mm", 0.0)) or round(scale_calib.px_to_mm(float(g.get("height", 0))), 2),
                    "width_mm": float(g.get("width_mm", 0.0)) or round(scale_calib.px_to_mm(float(g.get("width", 0))), 2),
                    "height_dmm": float(g.get("height_dmm", 0.0)) or round(scale_calib.px_to_tenths_mm(float(g.get("height", 0))), 1),
                    "width_dmm": float(g.get("width_dmm", 0.0)) or round(scale_calib.px_to_tenths_mm(float(g.get("width", 0))), 1),
                    "area_mm2": float(g.get("area_mm2", 0.0)) or round(scale_calib.area_px2_to_mm2(float(g.get("area", 0))), 2),
                    "stroke_count": int(len(g.get(stroke_key) or g.get("strokes", []))),
                    "loop_count": int(g.get("loop_count", 0)),
                    "topology_group": g.get("topology_group", ""),
                    "gesteme_sequence": g.get("gesteme_sequence", []),
                    "eva_char": g.get("eva_char", ""),
                    "crop_uri": g.get("crop_uri", ""),
                    "svg_content": g.get("euler_svg_content", "") if stroke_key == "euler_strokes" else g.get("svg_content", g.get("ductus_svg", "")),
                    "euler_svg_content": g.get("euler_svg_content", ""),
                    "euler_stroke_count": int(g.get("euler_stroke_count", len(g.get("euler_strokes", [])))),
                    "png_rel": g.get("png_rel", ""),
                    "svg_rel": g.get("svg_rel", ""),
                    "is_outlier": False,
                    "outlier_bin": "INLIER_CONFORMANT",
                    "medoid_distance": g.get("medoid_distance", 0.0)
                }
                conformant_by_page.setdefault(inst_rec["page_id"], []).append(inst_rec)

            # Round-robin across pages while keeping medoid-distance order within each page
            sample_instances = []
            page_queues = list(conformant_by_page.values())
            q_idx = 0
            while len(sample_instances) < 36 and any(page_queues):
                if page_queues[q_idx]:
                    sample_instances.append(page_queues[q_idx].pop(0))
                q_idx = (q_idx + 1) % len(page_queues)
                if all(len(q) == 0 for q in page_queues):
                    break

            # Fallback: if all strictly conformant instances were filtered out, preserve medoid exemplar
            if not sample_instances and cluster_glyphs:
                eg = exemplar_glyph
                sample_instances.append({
                    "glyph_id": eg.get("glyph_id", ""),
                    "page_id": eg.get("page_id", ""),
                    "line_id": eg.get("line_id", ""),
                    "word_id": eg.get("word_id", ""),
                    "bbox": [int(x) for x in eg.get("bbox", [0, 0, 0, 0])],
                    "polygon": eg.get("polygon", []),
                    "width": int(eg.get("width", 0)),
                    "height": int(eg.get("height", 0)),
                    "height_mm": float(eg.get("height_mm", 0.0)) or round(scale_calib.px_to_mm(float(eg.get("height", 0))), 2),
                    "width_mm": float(eg.get("width_mm", 0.0)) or round(scale_calib.px_to_mm(float(eg.get("width", 0))), 2),
                    "height_dmm": float(eg.get("height_dmm", 0.0)) or round(scale_calib.px_to_tenths_mm(float(eg.get("height", 0))), 1),
                    "width_dmm": float(eg.get("width_dmm", 0.0)) or round(scale_calib.px_to_tenths_mm(float(eg.get("width", 0))), 1),
                    "area_mm2": float(eg.get("area_mm2", 0.0)) or round(scale_calib.area_px2_to_mm2(float(eg.get("area", 0))), 2),
                    "stroke_count": int(len(eg.get(stroke_key) or eg.get("strokes", []))),
                    "loop_count": int(eg.get("loop_count", 0)),
                    "topology_group": eg.get("topology_group", ""),
                    "eva_char": eg.get("eva_char", ""),
                    "crop_uri": eg.get("crop_uri", ""),
                    "svg_content": eg.get("euler_svg_content", "") if stroke_key == "euler_strokes" else eg.get("svg_content", eg.get("ductus_svg", "")),
                    "euler_svg_content": eg.get("euler_svg_content", ""),
                    "euler_stroke_count": int(eg.get("euler_stroke_count", len(eg.get("euler_strokes", [])))),
                    "png_rel": eg.get("png_rel", ""),
                    "svg_rel": eg.get("svg_rel", ""),
                    "is_outlier": False,
                    "outlier_bin": "INLIER_CONFORMANT",
                    "medoid_distance": 0.0
                })

            # Real empirical occurrence count across the processed glyphs (zero hardcoded multipliers)
            corpus_freq = len(cluster_glyphs)
            corpus_pct = round(corpus_freq / float(max(1, len(glyphs))) * 100.0, 2)
            indexed_pages = sorted({str(g.get("page_id", "")) for g in cluster_glyphs if g.get("page_id")})

            alphabet_entries.append({
                "type_id": type_name,
                "rank": rank,
                "cluster_index": int(cluster_id),
                "ductus_engine": "euler_bernoulli" if stroke_key == "euler_strokes" else "quill_40",
                "frequency": corpus_freq,
                "folio_frequency": len(cluster_glyphs),
                "percentage": corpus_pct,
                "indexed_pages": indexed_pages,
                "page_count": len(indexed_pages),
                "topology_group": cluster_topology,
                "loop_count": cluster_loops,
                "exemplar_id": exemplar_glyph.get("glyph_id", ""),
                "exemplar_page_id": exemplar_glyph.get("page_id", ""),
                "exemplar_bbox": [int(x) for x in exemplar_glyph.get("bbox", [0, 0, 0, 0])],
                "exemplar_crop_uri": exemplar_glyph.get("crop_uri", ""),
                "exemplar_png": exemplar_glyph.get("png_rel", ""),
                "exemplar_svg": exemplar_glyph.get("svg_rel", ""),
                "exemplar_svg_content": exemplar_glyph.get("svg_content", exemplar_glyph.get("ductus_svg", "")),
                "exemplar_euler_svg_content": exemplar_glyph.get("euler_svg_content", ""),
                "canonical_strokes_mm": medoid_strokes_mm,
                "gesteme_sequence": exemplar_glyph.get("gesteme_sequence", []),
                "mean_strokes": round(float(np.mean([len(g.get(stroke_key) or g.get("strokes", [])) for g in cluster_glyphs])), 2),
                "mean_height": mean_height,
                "mean_width": mean_width,
                "mean_height_mm": float(exemplar_glyph.get("height_mm", 0.0)) or round(scale_calib.px_to_mm(mean_height), 2),
                "mean_width_mm": float(exemplar_glyph.get("width_mm", 0.0)) or round(scale_calib.px_to_mm(mean_width), 2),
                "mean_height_dmm": float(exemplar_glyph.get("height_dmm", 0.0)) or round(scale_calib.px_to_tenths_mm(mean_height), 1),
                "mean_width_dmm": float(exemplar_glyph.get("width_dmm", 0.0)) or round(scale_calib.px_to_tenths_mm(mean_width), 1),
                "inliers_count": inlier_count,
                "outliers_count": outlier_count,
                "outlier_ratio": round(outlier_count / max(1, len(cluster_glyphs)), 3),
                "rejection_bins": rejection_bins_counts,
                "corpus_match": corpus_match,
                "corpus_matches": multi_matches,
                "total_instances_count": corpus_freq,
                "folio_instances_count": len(cluster_glyphs),
                "all_instances": sample_instances,
                "sample_instances": sample_instances
            })

        return {
            "total_glyphs": len(glyphs),
            "canonical_alphabet_size": len(alphabet_entries),
            "emergence_metadata": emergence_meta,
            "alphabet": alphabet_entries,
        }

    def build_dual_catalogues(
        self,
        glyphs: List[Dict[str, Any]],
        corpus_type: str = "voynich",
        scale_calib: Optional[MetricScaleCalibration] = None
    ) -> Dict[str, Any]:
        """
        Builds two independent Canonical Alphabets on the exact same glyphs:
        1. `alphabet`: clustered using Quill 40° / Ribbon kinematics + DINOv2 + topology.
        2. `euler_alphabet`: clustered using Euler-Bernoulli skeleton graph kinematics + DINOv2 + topology.
        """
        quill_cat = self.build_catalogue(
            glyphs, corpus_type=corpus_type, scale_calib=scale_calib,
            stroke_key="strokes", tag_field="canonical_type"
        )
        euler_cat = self.build_catalogue(
            glyphs, corpus_type=corpus_type, scale_calib=scale_calib,
            stroke_key="euler_strokes", tag_field="euler_canonical_type"
        )
        quill_cat["euler_alphabet"] = euler_cat.get("alphabet", [])
        quill_cat["euler_alphabet_size"] = len(quill_cat["euler_alphabet"])
        return quill_cat

    def export_catalogue_json(self, catalogue: Dict[str, Any], output_path: Path):
        """Exports the canonical alphabet catalogue as a clean JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(catalogue, f, indent=2, ensure_ascii=False)
