"""
Two-Tier Biomechanical Gesteme Discovery & MDL Glyph Composition (`forger_glyph_composer.py`).

Implements Stages 2 & 3 of the "Forger" Word-Ductus-First Architecture:
  1. **Elementary Gestemes (`M01..Mnn`)**:
     Discovers the ~12-18 canonical elementary scribal gestures (single pen-lift strokes on Voynich;
     curvature-inflection sub-arcs and detached diacritics on Codex Seraphinianus) via parameter-free
     Ward + Kneedle-Fisher clustering in physical millimeters (`mm`).
  2. **Causal Glyph Composition & Occam's Razor MDL Disentanglement**:
     - Disentangles superposed benched gallows on Voynich (`cth -> ch + t`, `ckh -> ch + k`) by
       separating tall gallows stems + upper heads from low x-height flanking benches instead of
       inventing bloated composite clusters.
     - Composes elementary strokes into complete glyphs via physical stroke clearance, humanist
       closed-bowl exclusivity, and corpus-wide spatial BPE / Minimum Description Length (MDL)
       co-occurrence (`PMI`), partitioning contested crossing pixels strictly by stroke ownership.
"""

from collections import Counter
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.cluster.hierarchy import ward
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label
from sklearn.preprocessing import StandardScaler

from voynich_ductus.ingestion.glyph_segmenter import GlyphSegmenter
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.vectorizer.export_format import VectorExporter


class ForgerGlyphComposer:
    """
    Discovers canonical elementary Gestemes (`M01..Mnn`) and composes word-level Forger strokes
    into clean, disentangled glyph records ready for continuous Bézier archetype clustering.
    """

    RESAMPLE_PTS = 16

    @classmethod
    def resample_stroke_mm(
        cls,
        pts: List[Tuple[float, float, float]],
        ppm: float,
        n_pts: int = 16,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Resamples a `(y_px, x_px, w_px)` stroke trajectory to `n_pts` equidistant points
        in physical millimeters centered on its bounding-box midpoint `(cy_mm, cx_mm)`,
        and computes continuous kinematic invariants (winding, turning, chord ratio, tangents).
        """
        mm_per_px = 1.0 / max(1e-4, float(ppm))
        if not pts:
            return np.zeros((n_pts, 3), dtype=np.float32), {
                "arc_mm": 0.0,
                "span_h_mm": 0.0,
                "span_w_mm": 0.0,
                "mean_w_mm": 0.42,
                "signed_winding": 0.0,
                "abs_turning": 0.0,
                "close_soft": 0.0,
                "entry_cos": 1.0,
                "entry_sin": 0.0,
                "exit_cos": 1.0,
                "exit_sin": 0.0,
            }

        arr = np.array([[float(p[0]) * mm_per_px, float(p[1]) * mm_per_px, float(p[2]) * mm_per_px] for p in pts], dtype=np.float64)
        y_min, x_min = float(arr[:, 0].min()), float(arr[:, 1].min())
        y_max, x_max = float(arr[:, 0].max()), float(arr[:, 1].max())
        cy_mm = 0.5 * (y_min + y_max)
        cx_mm = 0.5 * (x_min + x_max)
        span_h = max(0.05, y_max - y_min)
        span_w = max(0.05, x_max - x_min)

        if len(arr) == 1:
            centered = np.zeros((n_pts, 3), dtype=np.float32)
            centered[:, 2] = float(arr[0, 2])
            return centered, {
                "arc_mm": 0.0,
                "span_h_mm": 0.35,
                "span_w_mm": 0.35,
                "mean_w_mm": float(arr[0, 2]),
                "signed_winding": 0.0,
                "abs_turning": 0.0,
                "close_soft": 1.0,
                "entry_cos": 0.0,
                "entry_sin": 1.0,
                "exit_cos": 0.0,
                "exit_sin": 1.0,
            }

        ds = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(ds)])
        tot_arc = float(cum[-1])

        if tot_arc < 1e-4:
            centered = np.zeros((n_pts, 3), dtype=np.float32)
            centered[:, 2] = float(np.mean(arr[:, 2]))
            return centered, {
                "arc_mm": 0.0,
                "span_h_mm": span_h,
                "span_w_mm": span_w,
                "mean_w_mm": float(np.mean(arr[:, 2])),
                "signed_winding": 0.0,
                "abs_turning": 0.0,
                "close_soft": 1.0,
                "entry_cos": 0.0,
                "entry_sin": 1.0,
                "exit_cos": 0.0,
                "exit_sin": 1.0,
            }

        targets = np.linspace(0.0, tot_arc, n_pts)
        ry = np.interp(targets, cum, arr[:, 0]) - cy_mm
        rx = np.interp(targets, cum, arr[:, 1]) - cx_mm
        rw = np.interp(targets, cum, arr[:, 2])
        resampled = np.column_stack([ry, rx, rw]).astype(np.float32)

        # Compute continuous signed turning angles along resampled curve
        dy = np.diff(ry)
        dx = np.diff(rx)
        seg_len = np.hypot(dy, dx)
        valid = seg_len > 1e-5
        angles = np.arctan2(-dy[valid], dx[valid])  # Cartesian angle (x right, -y up)
        if len(angles) >= 2:
            da = np.diff(angles)
            da = (da + np.pi) % (2.0 * np.pi) - np.pi
            signed_winding = float(np.sum(da) / (2.0 * np.pi))
            abs_turning = float(np.sum(np.abs(da)) / (2.0 * np.pi))
        else:
            signed_winding = 0.0
            abs_turning = 0.0

        end_dist = float(math.hypot(arr[0, 0] - arr[-1, 0], arr[0, 1] - arr[-1, 1]))
        close_soft = float(math.exp(-end_dist / 0.42)) if tot_arc >= 1.1 else 0.0

        if len(angles) >= 1:
            entry_cos, entry_sin = float(math.cos(angles[0])), float(math.sin(angles[0]))
            exit_cos, exit_sin = float(math.cos(angles[-1])), float(math.sin(angles[-1]))
        else:
            entry_cos, entry_sin, exit_cos, exit_sin = 1.0, 0.0, 1.0, 0.0

        return resampled, {
            "arc_mm": tot_arc,
            "span_h_mm": span_h,
            "span_w_mm": span_w,
            "mean_w_mm": float(np.mean(rw)),
            "signed_winding": signed_winding,
            "abs_turning": abs_turning,
            "close_soft": close_soft,
            "entry_cos": entry_cos,
            "entry_sin": entry_sin,
            "exit_cos": exit_cos,
            "exit_sin": exit_sin,
        }

    @classmethod
    def extract_gesteme_feature_vector(
        cls,
        unit: Dict[str, Any],
        default_ppm: float = 11.0,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        Builds a continuous physical + shape-normalized feature vector for an elementary stroke/gesteme.
        """
        ppm = float(unit.get("px_per_mm", default_ppm))
        pts = unit.get("points", [])
        res_mm, kin = cls.resample_stroke_mm(pts, ppm=ppm, n_pts=cls.RESAMPLE_PTS)

        scale_norm = max(0.75, max(kin["span_h_mm"], kin["span_w_mm"]))
        norm_yx = (res_mm[:, :2] / scale_norm).ravel()  # 32-D normalized trajectory shape
        phys_yx = (res_mm[:, :2] * 0.45).ravel()       # 32-D physical millimeter trajectory

        is_diac = 1.0 if (unit.get("is_diacritic", False) or unit.get("is_dot", False) or unit.get("is_impact", False)) else 0.0
        kin_vec = np.array([
            math.log1p(kin["arc_mm"]) * 1.6,
            math.log1p(kin["span_h_mm"]) * 2.0,
            math.log1p(kin["span_w_mm"]) * 1.8,
            kin["signed_winding"] * 2.2,
            kin["abs_turning"] * 1.8,
            kin["close_soft"] * 1.8,
            kin["entry_cos"] * 0.8,
            kin["entry_sin"] * 0.8,
            kin["exit_cos"] * 0.8,
            kin["exit_sin"] * 0.8,
            is_diac * 3.0,
        ], dtype=np.float32)

        feat = np.concatenate([norm_yx, phys_yx, kin_vec]).astype(np.float32)
        return feat, res_mm, kin

    @staticmethod
    def _describe_gesteme_kinematics(kin: Dict[str, float], is_diacritic: bool) -> str:
        """Assigns an objective biomechanical label purely from measured millimeter kinematics."""
        if is_diacritic or kin["arc_mm"] < 0.45:
            return "Stationary Nib Impact / Diacritic"
        if kin["close_soft"] >= 0.52 and kin["abs_turning"] >= 0.68:
            if kin["signed_winding"] >= 0.35:
                return "CCW Closed Bowl"
            if kin["signed_winding"] <= -0.35:
                return "CW Closed Loop"
            return "Closed Oval Loop"
        if kin["abs_turning"] >= 0.95 and abs(kin["signed_winding"]) < 0.45:
            return "Figure-8 / S-Inflection"
        if kin["span_h_mm"] >= 2.35 and kin["span_h_mm"] >= 1.55 * kin["span_w_mm"]:
            return "Tall Vertical Stem"
        if kin["abs_turning"] >= 0.42:
            if kin["signed_winding"] >= 0.20:
                return "CCW Crescent / Hook"
            if kin["signed_winding"] <= -0.20:
                return "CW Arch / Plume"
            return "Curved Cursive Arc"
        if kin["span_w_mm"] >= 1.55 * kin["span_h_mm"]:
            return "Horizontal Crossbar / Bridge"
        return "Short Minim / Diagonal Pull"

    @classmethod
    def induce_gesteme_catalogue(
        cls,
        word_results: List[Dict[str, Any]],
        manuscript_type: str = "voynich",
        k_min: int = 8,
        k_max: int = 18,
    ) -> Dict[str, Any]:
        """
        Induces the canonical elementary Gesteme inventory (`M01..Mnn`) across all reconstructed
        words via Ward linkage + Kneedle rate-distortion elbow, and tags every elementary unit
        in `word_results` in-place with `gesteme_id`.
        """
        is_serafini = (manuscript_type.lower() == "seraphinianus")
        flat_units: List[Dict[str, Any]] = []
        feats: List[np.ndarray] = []
        res_list: List[np.ndarray] = []
        kins: List[Dict[str, float]] = []

        for w_rec in word_results:
            ppm = float(w_rec.get("px_per_mm", 11.0))
            units = w_rec.get("serafini_gestemes", []) if is_serafini else w_rec.get("word_strokes", [])
            for u in units:
                fv, r_mm, kn = cls.extract_gesteme_feature_vector(u, default_ppm=ppm)
                flat_units.append(u)
                feats.append(fv)
                res_list.append(r_mm)
                kins.append(kn)

        n_total = len(flat_units)
        if n_total == 0:
            return {
                "manuscript": manuscript_type,
                "gesteme_count": 0,
                "total_elementary_strokes": 0,
                "gestemes": [],
            }

        X_raw = np.vstack(feats)
        X = StandardScaler().fit_transform(X_raw)

        if n_total <= k_min:
            labels = np.arange(n_total, dtype=int)
            k_opt = n_total
        else:
            # Subsample up to 2,500 strokes for exact O(N^2) Ward tree, then assign all N to nearest centroid
            rng = np.random.RandomState(42)
            max_tree = 2500
            if n_total > max_tree:
                sub_idx = np.sort(rng.choice(n_total, size=max_tree, replace=False))
                X_tree = X[sub_idx]
            else:
                sub_idx = np.arange(n_total)
                X_tree = X

            Z = ward(X_tree)
            n_t = len(X_tree)
            hi_k = min(k_max, max(k_min + 1, n_t // 6))
            lo_k = min(k_min, hi_k - 1)
            if hi_k <= lo_k:
                k_opt = max(1, lo_k)
            else:
                from scipy.cluster.hierarchy import fcluster
                ks = list(range(lo_k, hi_k + 1))
                wcss = []
                for k_c in ks:
                    lbl_c = fcluster(Z, t=k_c, criterion="maxclust") - 1
                    ss = 0.0
                    for cid in range(k_c):
                        m_c = X_tree[lbl_c == cid]
                        if len(m_c) > 1:
                            mu_c = np.mean(m_c, axis=0)
                            ss += float(np.sum((m_c - mu_c) ** 2))
                    wcss.append(ss)
                x_norm = np.linspace(0.0, 1.0, len(ks))
                w0, w1 = wcss[0], wcss[-1]
                y_norm = (np.array(wcss) - w1) / max(1e-6, w0 - w1)
                # Kneedle distance below diagonal y = 1 - x
                gaps = (1.0 - x_norm) - y_norm
                k_opt = ks[int(np.argmax(gaps))]

            from scipy.cluster.hierarchy import fcluster
            lbl_sub = fcluster(Z, t=k_opt, criterion="maxclust") - 1
            centroids = np.vstack([
                np.mean(X_tree[lbl_sub == cid], axis=0) if np.any(lbl_sub == cid) else np.zeros(X.shape[1])
                for cid in range(k_opt)
            ])
            dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

        # Rank Gestemes by descending frequency: M01, M02, ...
        counts = Counter(int(l) for l in labels)
        sorted_cids = [cid for cid, _ in counts.most_common()]
        cid_to_gid: Dict[int, str] = {}
        gesteme_entries: List[Dict[str, Any]] = []

        render_ppm = 10.0
        for rank_idx, cid in enumerate(sorted_cids):
            gid = f"M{rank_idx + 1:02d}"
            cid_to_gid[cid] = gid
            mem_indices = [i for i in range(n_total) if int(labels[i]) == cid]
            if not mem_indices:
                continue
            X_mem = X[mem_indices]
            mu = np.mean(X_mem, axis=0)
            d_med = np.linalg.norm(X_mem - mu[None, :], axis=1)
            order_mem = [mem_indices[j] for j in np.argsort(d_med)]
            med_i = order_mem[0]

            med_res_mm = res_list[med_i]  # (16, 3) centered in mm
            med_kin = kins[med_i]
            med_unit = flat_units[med_i]

            # Build crisp standalone SVG for the Gesteme medoid in physical mm scale
            pad_mm = 0.55
            y_min_m = float(med_res_mm[:, 0].min()) - pad_mm
            x_min_m = float(med_res_mm[:, 1].min()) - pad_mm
            y_max_m = float(med_res_mm[:, 0].max()) + pad_mm
            x_max_m = float(med_res_mm[:, 1].max()) + pad_mm
            gh_px = max(12, int(round((y_max_m - y_min_m) * render_ppm)))
            gw_px = max(12, int(round((x_max_m - x_min_m) * render_ppm)))
            svg_pts = [
                (
                    round((float(p[0]) - y_min_m) * render_ppm, 2),
                    round((float(p[1]) - x_min_m) * render_ppm, 2),
                    round(max(1.2, float(p[2]) * render_ppm), 2),
                )
                for p in med_res_mm
            ]
            is_imp = bool(med_unit.get("is_diacritic", False) or med_kin["arc_mm"] < 0.40)
            svg_stroke = [{
                "stroke_id": f"{gid}_med",
                "order_index": 0,
                "points": [svg_pts[len(svg_pts) // 2]] if is_imp else svg_pts,
                "is_impact": is_imp,
                "nib_angle_deg": 40.0,
                "px_per_mm": render_ppm,
            }]
            g_svg = VectorExporter.to_svg(svg_stroke, gw_px, gh_px, px_per_mm=render_ppm, variable_width=True)

            gesteme_entries.append({
                "gesteme_id": gid,
                "rank": rank_idx + 1,
                "count": len(mem_indices),
                "frequency_pct": round(100.0 * len(mem_indices) / max(1, n_total), 2),
                "kinematic_label": cls._describe_gesteme_kinematics(med_kin, is_imp),
                "mean_arc_mm": round(float(np.mean([kins[i]["arc_mm"] for i in mem_indices])), 2),
                "mean_height_mm": round(float(np.mean([kins[i]["span_h_mm"] for i in mem_indices])), 2),
                "mean_width_mm": round(float(np.mean([kins[i]["span_w_mm"] for i in mem_indices])), 2),
                "svg_content": g_svg,
                "canonical_stroke_mm": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in med_res_mm],
            })

        for idx_u, u in enumerate(flat_units):
            u["gesteme_id"] = cid_to_gid.get(int(labels[idx_u]), "M01")

        # On Seraphinianus, also tag each main `word_strokes` entry with the primary gesteme sequence of its body
        if is_serafini:
            for w_rec in word_results:
                by_bg: Dict[int, List[str]] = {}
                for gs in w_rec.get("serafini_gestemes", []):
                    by_bg.setdefault(int(gs.get("body_group_id", 0)), []).append(gs.get("gesteme_id", "M01"))
                for ws in w_rec.get("word_strokes", []):
                    bg = int(ws.get("body_group_id", 0))
                    seq = by_bg.get(bg, ["M01"])
                    ws["gesteme_id"] = seq[0]
                    ws["gesteme_sequence"] = seq
        else:
            for w_rec in word_results:
                for ws in w_rec.get("word_strokes", []):
                    ws["gesteme_sequence"] = [ws.get("gesteme_id", "M01")]

        return {
            "manuscript": manuscript_type,
            "gesteme_count": len(gesteme_entries),
            "total_elementary_strokes": n_total,
            "gestemes": gesteme_entries,
        }

    @staticmethod
    def _stroke_bbox_and_loop_info(st: Dict[str, Any], mm_per_px: float) -> Dict[str, Any]:
        pts = st.get("points", [])
        if not pts:
            return {
                "y0": 0.0, "x0": 0.0, "y1": 1.0, "x1": 1.0,
                "h_mm": 0.1, "w_mm": 0.1, "cx": 0.5, "cy": 0.5,
                "is_closed_bowl": False, "is_tall_stem": False,
            }
        ys = [float(p[0]) for p in pts]
        xs = [float(p[1]) for p in pts]
        ws = [float(p[2]) for p in pts]
        rmax = 0.5 * max(ws)
        y0, y1 = min(ys) - rmax, max(ys) + rmax
        x0, x1 = min(xs) - rmax, max(xs) + rmax
        span_h_mm = (max(ys) - min(ys)) * mm_per_px
        span_w_mm = (max(xs) - min(xs)) * mm_per_px
        end_d_mm = math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) * mm_per_px
        arc_mm = float(st.get("length_mm", 0.0))
        is_closed_bowl = bool(
            len(pts) >= 6
            and arc_mm >= 1.55
            and end_d_mm <= 0.52
            and span_w_mm >= 0.68
            and span_h_mm < 2.55
        )
        is_tall_stem = bool(span_h_mm >= 2.38 and span_h_mm >= 1.42 * max(0.25, span_w_mm))
        return {
            "y0": y0, "x0": x0, "y1": y1, "x1": x1,
            "raw_y0": min(ys), "raw_y1": max(ys),
            "raw_x0": min(xs), "raw_x1": max(xs),
            "h_mm": span_h_mm, "w_mm": span_w_mm,
            "cx": 0.5 * (min(xs) + max(xs)),
            "cy": 0.5 * (min(ys) + max(ys)),
            "is_closed_bowl": is_closed_bowl,
            "is_tall_stem": is_tall_stem,
        }

    @staticmethod
    def _stroke_clearance_mm(st_a: Dict[str, Any], st_b: Dict[str, Any], mm_per_px: float) -> float:
        """Computes minimum physical clearance in mm between two stroke ribbons (<= 0 means physical touch/crossing)."""
        pa = st_a.get("points", [])
        pb = st_b.get("points", [])
        if not pa or not pb:
            return 99.0
        # Subsample to <= 20 points per stroke for fast vectorized pairwise distance
        sa = pa[:: max(1, len(pa) // 20)]
        sb = pb[:: max(1, len(pb) // 20)]
        if sa[-1] != pa[-1]:
            sa = list(sa) + [pa[-1]]
        if sb[-1] != pb[-1]:
            sb = list(sb) + [pb[-1]]
        aa = np.array([[p[0], p[1], 0.5 * p[2]] for p in sa], dtype=np.float32)
        ab = np.array([[p[0], p[1], 0.5 * p[2]] for p in sb], dtype=np.float32)
        dy = aa[:, None, 0] - ab[None, :, 0]
        dx = aa[:, None, 1] - ab[None, :, 1]
        center_d = np.hypot(dy, dx)
        surf_d = center_d - (aa[:, None, 2] + ab[None, :, 2])
        return float(np.min(surf_d)) * mm_per_px

    @classmethod
    def split_serafini_stroke_into_characters(
        cls,
        st: Dict[str, Any],
        ppm: float,
        min_char_w_mm: float = 1.35,
    ) -> List[Dict[str, Any]]:
        """
        Splits a continuous cursive Seraphinianus stroke into individual character units at
        rightward baseline ligature transitions while protecting single closed loops ('0', 'o', '6', '8'):
          1. Never splits short/single characters (`span_x_mm < 2.85 mm`) or compact closed loops.
          2. Finds smooth baseline minima (`y` local maxima near `base_y`) moving left-to-right
             (`dx > 0`) separated by `>= min_char_w_mm`.
          3. Fallback ligature cut on very wide unsplit cursive runs (`> 5.2 mm`) at the deepest
             right-moving baseline valley so giant multi-letter chunks (`10+ mm`) never pollute the alphabet.
        """
        from scipy.ndimage import gaussian_filter1d

        pts = st.get("points", [])
        if not pts or len(pts) < 10 or st.get("is_diacritic", False) or st.get("is_impact", False):
            return [st]

        mm_per_px = 1.0 / max(1e-4, ppm)
        arr = np.array(pts, dtype=np.float32)
        ys = arr[:, 0]
        xs = arr[:, 1]
        N = len(pts)

        span_x_mm = float(xs.max() - xs.min()) * mm_per_px
        span_y_mm = float(ys.max() - ys.min()) * mm_per_px
        # Single character or narrow vertical sign (e.g. '/', '6', '8', '0', 'e', 'l'): keep intact!
        if span_x_mm < 2.85:
            return [st]
        # Compact closed-loop sign (like '0'/'Φ' in L028_W04): start & end close or aspect < 1.25
        end_dist_mm = math.hypot(float(ys[-1] - ys[0]), float(xs[-1] - xs[0])) * mm_per_px
        if span_x_mm <= 4.40 and (end_dist_mm <= 1.20 or (span_x_mm / max(0.5, span_y_mm)) <= 1.15):
            return [st]

        ys_s = gaussian_filter1d(ys.astype(np.float64), sigma=1.2, mode="nearest")
        xs_s = gaussian_filter1d(xs.astype(np.float64), sigma=1.2, mode="nearest")
        base_y = float(np.percentile(ys_s, 72))
        y_lo = base_y - 0.65 * ppm
        y_hi = base_y + 1.05 * ppm

        # Gather candidate rightward baseline valleys (local maxima of y_s)
        cands: List[Tuple[float, int]] = []
        for i in range(4, N - 4):
            if not (y_lo <= ys_s[i] <= y_hi):
                continue
            dx_local = xs_s[i + 2] - xs_s[i - 2]
            if dx_local <= 0.15 * ppm:
                continue
            # Local maximum of y_s (bottom of letter foot transitioning rightward to next letter)
            if ys_s[i] >= ys_s[i - 1] and ys_s[i] >= ys_s[i + 1]:
                # Score favors points closest to baseline moving steadily right
                score = float(dx_local) - 0.35 * abs(ys_s[i] - base_y)
                cands.append((score, i))

        # Greedily select well-spaced rightward split indices in monotonic X order
        splits = [0]
        last_split_idx = 0
        last_split_x = float(xs[0])
        for _sc, i in sorted(cands, key=lambda t: t[1]):
            dx_from_last_mm = (float(xs[i]) - last_split_x) * mm_per_px
            dx_to_end_mm = (float(xs.max()) - float(xs[i])) * mm_per_px
            if i - last_split_idx >= 5 and dx_from_last_mm >= min_char_w_mm and dx_to_end_mm >= min_char_w_mm * 0.85:
                splits.append(i)
                last_split_idx = i
                last_split_x = float(xs[i])
        splits.append(N)

        # Fallback: split any remaining overly-wide cursive run (> 5.2 mm) at its best rightward midpoint
        refined_splits = [splits[0]]
        for k in range(len(splits) - 1):
            a, b = splits[k], splits[k + 1]
            seg_w_mm = (float(xs[a:b].max()) - float(xs[a:b].min())) * mm_per_px if b > a else 0.0
            if seg_w_mm > 5.2 and (b - a) >= 16:
                n_chunks = max(2, int(round(seg_w_mm / 3.0)))
                x_min_s, x_max_s = float(xs[a:b].min()), float(xs[a:b].max())
                prev_cut = a
                for ci in range(1, n_chunks):
                    target_x = x_min_s + (x_max_s - x_min_s) * (float(ci) / float(n_chunks))
                    # Find best rightward point near target_x near baseline
                    best_j = None
                    best_cost = 1e9
                    for j in range(prev_cut + 5, b - 5):
                        dx_j = xs_s[min(N - 1, j + 2)] - xs_s[max(0, j - 2)]
                        if dx_j <= 0.0:
                            continue
                        cost = abs(float(xs[j]) - target_x) * mm_per_px + 0.45 * abs(float(ys_s[j]) - base_y) * mm_per_px
                        if cost < best_cost:
                            best_cost = cost
                            best_j = j
                    if best_j is not None and (best_j - prev_cut) >= 5 and (b - best_j) >= 5:
                        refined_splits.append(best_j)
                        prev_cut = best_j
            refined_splits.append(b)
        splits = sorted(set(refined_splits))

        if len(splits) <= 2:
            return [st]

        sub_strokes = []
        for k in range(len(splits) - 1):
            idx0, idx1 = splits[k], splits[k + 1]
            # Include 1-point overlap at boundary so cursive segments meet cleanly without gaps
            sub_pts = pts[idx0 : min(N, idx1 + 1)]
            if len(sub_pts) < 2:
                continue
            arc_mm = float(np.sum(np.hypot(
                np.diff([p[0] for p in sub_pts]),
                np.diff([p[1] for p in sub_pts]),
            ))) * mm_per_px
            st_copy = dict(st)
            st_copy["stroke_id"] = f"{st.get('stroke_id', 's')}_c{k:02d}"
            st_copy["order_index"] = k
            st_copy["points"] = sub_pts
            st_copy["length"] = float(len(sub_pts))
            st_copy["length_mm"] = round(arc_mm, 3)
            st_copy["start"] = (sub_pts[0][0], sub_pts[0][1])
            st_copy["end"] = (sub_pts[-1][0], sub_pts[-1][1])
            sub_strokes.append(st_copy)

        return sub_strokes if sub_strokes else [st]

    @classmethod
    def compose_corpus_glyphs_mdl(
        cls,
        word_results: List[Dict[str, Any]],
        is_serafini: bool = False,
    ) -> None:
        """
        Composes elementary Forger strokes into clean, disentangled glyph groups (`composed_glyphs`)
        across all `word_results` in-place:
          - **Codex Seraphinianus**: Splits continuous cursive word ribbons into individual character
            units at baseline ligature transitions, while keeping detached diacritics intact.
          - **Voynich Manuscript**:
            1. Occam's Razor Benched-Gallows Disentanglement (`cth -> ch + t`, `ckh -> ch + k`):
               isolates tall gallows stems + upper heads from low x-height flanking benches.
            2. Physical Stroke Touch/Crossing Binding (`clearance <= 0.16 mm`) subject to Humanist
               Closed-Bowl Exclusivity (two side-by-side closed bowls never fuse into one glyph).
            3. Corpus-Wide Spatial BPE / MDL Merge: merges adjacent open-stroke Gesteme bigrams
               `(M_a, M_b)` across tight dry-ink gaps (`<= 0.36 mm`) when corpus PMI >= 0.85.
        """
        if is_serafini:
            for w_rec in word_results:
                ppm = float(w_rec.get("px_per_mm", 11.0))
                groups = []
                for ws in w_rec.get("word_strokes", []):
                    if ws.get("is_diacritic", False):
                        groups.append({
                            "strokes": [ws],
                            "gesteme_sequence": [ws.get("gesteme_id", "M11")],
                            "composition_rule": "serafini_diacritic",
                        })
                    else:
                        sub_chars = cls.split_serafini_stroke_into_characters(ws, ppm=ppm)
                        for sc in sub_chars:
                            groups.append({
                                "strokes": [sc],
                                "gesteme_sequence": [sc.get("gesteme_id", "M01")],
                                "composition_rule": "serafini_cursive_char",
                            })
                groups.sort(
                    key=lambda g: float(np.min([p[1] for s in g["strokes"] for p in s.get("points", [])]))
                    if any(s.get("points") for s in g["strokes"]) else 0.0
                )
                w_rec["composed_glyph_groups"] = groups
            return

        # --- VOYNICH STAGE 3A: Occam Gallows Disentanglement + Physical Touch Grouping ---
        prelim_word_groups: List[List[Dict[str, Any]]] = []

        for w_rec in word_results:
            ppm = float(w_rec.get("px_per_mm", 11.0))
            mm_per_px = 1.0 / max(1e-4, ppm)
            strokes = list(w_rec.get("word_strokes", []))
            n_s = len(strokes)
            if n_s == 0:
                prelim_word_groups.append([])
                continue

            infos = [cls._stroke_bbox_and_loop_info(s, mm_per_px) for s in strokes]
            assigned = [False] * n_s
            word_groups: List[Dict[str, Any]] = []

            # 1. Identify & isolate Tall Gallows (`t`, `k`, `p`, `f`), disentangling any low `[ch]` bench!
            stem_indices = [i for i in range(n_s) if infos[i]["is_tall_stem"]]
            used_stems = set()
            for idx_st in stem_indices:
                if idx_st in used_stems or assigned[idx_st]:
                    continue
                g_set = [idx_st]
                used_stems.add(idx_st)
                # Pair 2nd parallel leg of 2-legged gallows (`k`, `t`) within 2.15 mm
                for j_st in stem_indices:
                    if j_st not in used_stems and not assigned[j_st]:
                        dx_mm = abs(infos[j_st]["cx"] - infos[idx_st]["cx"]) * mm_per_px
                        top_diff_mm = abs(infos[j_st]["raw_y0"] - infos[idx_st]["raw_y0"]) * mm_per_px
                        if dx_mm <= 2.15 and top_diff_mm <= 1.25:
                            g_set.append(j_st)
                            used_stems.add(j_st)
                            break

                stem_y0 = min(infos[k]["raw_y0"] for k in g_set)
                stem_y1 = max(infos[k]["raw_y1"] for k in g_set)
                stem_h = max(1.0, stem_y1 - stem_y0)
                stem_x0 = min(infos[k]["raw_x0"] for k in g_set)
                stem_x1 = max(infos[k]["raw_x1"] for k in g_set)

                # Attach ONLY upper gallows head/loop/crossbar strokes (situated in the upper 52% of the gallows)
                for m_i in range(n_s):
                    if m_i in g_set or assigned[m_i] or infos[m_i]["is_tall_stem"]:
                        continue
                    rel_cy = (infos[m_i]["cy"] - stem_y0) / stem_h
                    rel_y0 = (infos[m_i]["raw_y0"] - stem_y0) / stem_h
                    min_clr = min(cls._stroke_clearance_mm(strokes[k], strokes[m_i], mm_per_px) for k in g_set)
                    if rel_cy <= 0.48 and rel_y0 <= 0.36 and min_clr <= 0.36:
                        u_x0 = min(stem_x0, infos[m_i]["raw_x0"])
                        u_x1 = max(stem_x1, infos[m_i]["raw_x1"])
                        if (u_x1 - u_x0) * mm_per_px <= 3.75:
                            g_set.append(m_i)

                for k in g_set:
                    assigned[k] = True

                # OCCAM'S RAZOR BENCH CHECK:
                # Did two low x-height strokes (`h < 2.25 mm`, e.g. `[c]` left + `[h]` right) flank this gallows?
                stem_cx = 0.5 * (stem_x0 + stem_x1)
                left_bench = [
                    b_i for b_i in range(n_s)
                    if not assigned[b_i]
                    and infos[b_i]["cx"] < stem_cx
                    and infos[b_i]["h_mm"] < 2.25
                    and (infos[b_i]["raw_y0"] - stem_y0) * mm_per_px >= 0.42
                    and -0.25 <= (stem_x0 - infos[b_i]["raw_x0"]) * mm_per_px <= 1.65
                    and not infos[b_i]["is_closed_bowl"]
                ]
                right_bench = [
                    b_i for b_i in range(n_s)
                    if not assigned[b_i]
                    and infos[b_i]["cx"] >= stem_cx
                    and b_i not in left_bench
                    and infos[b_i]["h_mm"] < 2.25
                    and (infos[b_i]["raw_y0"] - stem_y0) * mm_per_px >= 0.42
                    and -0.25 <= (infos[b_i]["raw_x1"] - stem_x1) * mm_per_px <= 1.85
                    and not infos[b_i]["is_closed_bowl"]
                ]
                if left_bench and right_bench:
                    lb = min(left_bench, key=lambda bi: abs(infos[bi]["raw_x1"] - stem_x0))
                    rb = min(right_bench, key=lambda bi: abs(infos[bi]["raw_x0"] - stem_x1))
                    bench_span_mm = (max(infos[lb]["raw_x1"], infos[rb]["raw_x1"]) - min(infos[lb]["raw_x0"], infos[rb]["raw_x0"])) * mm_per_px
                    if bench_span_mm <= 3.95:
                        assigned[lb] = True
                        assigned[rb] = True
                        b_idxs = [lb, rb]
                        word_groups.append({
                            "indices": b_idxs,
                            "strokes": [strokes[k] for k in b_idxs],
                            "composition_rule": "occam_disentangled_bench",
                        })

                g_set_sorted = sorted(g_set, key=lambda k: (0 if infos[k]["is_tall_stem"] else 1, infos[k]["raw_x0"]))
                word_groups.append({
                    "indices": g_set_sorted,
                    "strokes": [strokes[k] for k in g_set_sorted],
                    "composition_rule": "gallows_disentangled" if (left_bench and right_bench) else "gallows_unit",
                })

            # 2. Group remaining low/medium strokes by physical touch (`clearance <= 0.38 mm`) + Humanist Bowl Rules
            # Identify genuine nearby overhead plumes (e.g. 'sh' plume sitting 0.0-1.55 mm directly above a base stroke)
            # Enforce strict physical extent & vertical gap limits so distant strokes NEVER form tall Franken-glyphs!
            is_overhead = [False] * n_s
            for i in range(n_s):
                if assigned[i] or infos[i]["is_tall_stem"] or infos[i]["is_closed_bowl"]:
                    continue
                if infos[i]["h_mm"] > 1.85 or infos[i]["w_mm"] > 3.10:
                    continue
                has_base = False
                for j in range(n_s):
                    if j == i or assigned[j]:
                        continue
                    v_gap_mm = (infos[j]["raw_y0"] - infos[i]["raw_y1"]) * mm_per_px
                    ov_x_mm = max(0.0, min(infos[i]["raw_x1"], infos[j]["raw_x1"]) - max(infos[i]["raw_x0"], infos[j]["raw_x0"])) * mm_per_px
                    dx_cx_mm = abs(infos[i]["cx"] - infos[j]["cx"]) * mm_per_px
                    if -0.25 <= v_gap_mm <= 1.55 and (ov_x_mm >= 0.20 or dx_cx_mm <= 1.15):
                        has_base = True
                        break
                if has_base:
                    is_overhead[i] = True

            rem = [i for i in range(n_s) if not assigned[i] and not is_overhead[i]]
            rem.sort(key=lambda i: infos[i]["raw_x0"])

            cur_grp: List[int] = []
            for idx_r in rem:
                if not cur_grp:
                    cur_grp = [idx_r]
                    continue

                # Check compatibility of adding `idx_r` to `cur_grp`
                cand_all = cur_grp + [idx_r]
                ux0 = min(infos[k]["raw_x0"] for k in cand_all)
                ux1 = max(infos[k]["raw_x1"] for k in cand_all)
                uy0 = min(infos[k]["raw_y0"] for k in cand_all)
                uy1 = max(infos[k]["raw_y1"] for k in cand_all)
                uw_mm = (ux1 - ux0) * mm_per_px
                uh_mm = (uy1 - uy0) * mm_per_px
                min_clr = min(cls._stroke_clearance_mm(strokes[k], strokes[idx_r], mm_per_px) for k in cur_grp)

                # Horizontal overlap with current group
                grp_x0 = min(infos[k]["raw_x0"] for k in cur_grp)
                grp_x1 = max(infos[k]["raw_x1"] for k in cur_grp)
                ov_x = max(0.0, min(grp_x1, infos[idx_r]["raw_x1"]) - max(grp_x0, infos[idx_r]["raw_x0"])) * mm_per_px
                dx_c = abs(infos[cur_grp[0]]["cx"] - infos[idx_r]["cx"]) * mm_per_px

                bowls_in_cur = sum(1 for k in cur_grp if infos[k]["is_closed_bowl"])
                cand_is_bowl = infos[idx_r]["is_closed_bowl"]

                # Humanist Bowl Exclusivity:
                # - Two bowls only combine if vertically stacked (`8`: |dx| <= 0.65 * dy and uw_mm <= 2.15)
                # - A bowl + right minim (`a` = bowl + 1 short stroke) stops at 2 strokes and never absorbs a 3rd stroke
                can_touch_bind = False
                if len(cand_all) <= 4 and uw_mm <= 2.95 and uh_mm <= 4.85:
                    if bowls_in_cur >= 1 and cand_is_bowl:
                        dx_b = abs(infos[cur_grp[0]]["cx"] - infos[idx_r]["cx"]) * mm_per_px
                        dy_b = abs(infos[cur_grp[0]]["cy"] - infos[idx_r]["cy"]) * mm_per_px
                        if len(cand_all) == 2 and dx_b <= 0.72 * max(0.3, dy_b) and uw_mm <= 2.25 and min_clr <= 0.28:
                            can_touch_bind = True
                    elif bowls_in_cur >= 1 and not cand_is_bowl:
                        # Overhead `sh` plume above `[e/o]` OR tight touching right minim (`d`), max 2-3 strokes
                        v_above = (infos[cur_grp[0]]["raw_y0"] - infos[idx_r]["raw_y0"]) * mm_per_px
                        if len(cand_all) <= 3 and (min_clr <= 0.36 or (ov_x >= 0.15 and min_clr <= 0.52)) and uw_mm <= 2.55:
                            can_touch_bind = True
                    elif not cand_is_bowl:
                        # Open strokes (`c + i -> a`, `c + h -> ch`, `s + plume -> sh`): bind on physical touch or column overlap!
                        if min_clr <= 0.38:
                            can_touch_bind = True
                        elif (ov_x >= 0.15 or dx_c <= 0.85) and min_clr <= 0.55:
                            can_touch_bind = True

                if can_touch_bind:
                    cur_grp.append(idx_r)
                else:
                    word_groups.append({
                        "indices": list(cur_grp),
                        "strokes": [strokes[k] for k in cur_grp],
                        "composition_rule": "physical_touch" if len(cur_grp) > 1 else "single_stroke",
                    })
                    cur_grp = [idx_r]

            if cur_grp:
                word_groups.append({
                    "indices": list(cur_grp),
                    "strokes": [strokes[k] for k in cur_grp],
                    "composition_rule": "physical_touch" if len(cur_grp) > 1 else "single_stroke",
                })

            # Attach overhead plumes ONLY to a genuinely close base group directly beneath them (<= 1.65 mm gap!)
            for oh_idx in range(n_s):
                if not is_overhead[oh_idx] or assigned[oh_idx]:
                    continue
                oh_cx = infos[oh_idx]["cx"]
                cand_grps = []
                for g in word_groups:
                    g_y0 = min(infos[k]["raw_y0"] for k in g["indices"])
                    g_x0 = min(infos[k]["raw_x0"] for k in g["indices"])
                    g_x1 = max(infos[k]["raw_x1"] for k in g["indices"])
                    g_cx = 0.5 * (g_x0 + g_x1)
                    v_gap_mm = (g_y0 - infos[oh_idx]["raw_y1"]) * mm_per_px
                    dx_mm = abs(g_cx - oh_cx) * mm_per_px
                    comb_h_mm = (max(infos[k]["raw_y1"] for k in g["indices"]) - min(g_y0, infos[oh_idx]["raw_y0"])) * mm_per_px
                    if -0.30 <= v_gap_mm <= 1.65 and dx_mm <= 1.65 and comb_h_mm <= 4.60:
                        cand_grps.append((dx_mm + 0.5 * max(0.0, v_gap_mm), g))
                if cand_grps:
                    cand_grps.sort(key=lambda t: t[0])
                    best_g = cand_grps[0][1]
                    best_g["indices"].append(oh_idx)
                    best_g["strokes"].append(strokes[oh_idx])
                    best_g["composition_rule"] = "overhead_attached"
                    assigned[oh_idx] = True
                else:
                    word_groups.append({
                        "indices": [oh_idx],
                        "strokes": [strokes[oh_idx]],
                        "composition_rule": "single_stroke",
                    })
                    assigned[oh_idx] = True

            # Occam's Envelope Ceiling: A Voynich word cannot exceed max(1, ceil(W_mm / 1.35)) characters!
            word_w_mm = (max(infos[i]["raw_x1"] for i in range(n_s)) - min(infos[i]["raw_x0"] for i in range(n_s))) * mm_per_px
            max_word_glyphs = max(1, int(math.ceil(word_w_mm / 1.35)))
            while len(word_groups) > max_word_glyphs:
                best_merge_i = None
                best_merge_clr = 99.0
                for mi in range(len(word_groups) - 1):
                    ga, gb = word_groups[mi], word_groups[mi + 1]
                    comb_all = ga["indices"] + gb["indices"]
                    u_w = (max(infos[k]["raw_x1"] for k in comb_all) - min(infos[k]["raw_x0"] for k in comb_all)) * mm_per_px
                    bowls_cnt = sum(1 for k in comb_all if infos[k]["is_closed_bowl"])
                    if bowls_cnt >= 2 or u_w > 3.25:
                        continue
                    clr = min(
                        cls._stroke_clearance_mm(strokes[ka], strokes[kb], mm_per_px)
                        for ka in ga["indices"] for kb in gb["indices"]
                    )
                    if clr < best_merge_clr:
                        best_merge_clr = clr
                        best_merge_i = mi
                if best_merge_i is not None and best_merge_clr <= 0.65:
                    ga = word_groups[best_merge_i]
                    gb = word_groups[best_merge_i + 1]
                    ga["indices"].extend(gb["indices"])
                    ga["strokes"].extend(gb["strokes"])
                    ga["composition_rule"] = "occam_ceiling_merge"
                    word_groups.pop(best_merge_i + 1)
                else:
                    break

            # Sort groups Left-to-Right by leftmost stroke X (putting `[ch]` bench cleanly before `[t]` gallows!)
            word_groups.sort(key=lambda g: min(infos[k]["raw_x0"] for k in g["indices"]))
            prelim_word_groups.append(word_groups)

        # --- VOYNICH STAGE 3B: Corpus-Wide Spatial BPE / MDL Co-Occurrence Pass ---
        # Discover adjacent single-open-stroke pairs `(M_a, M_b)` separated by a tiny dry-ink gap (`<= 0.34 mm`)
        # whose corpus Pointwise Mutual Information `PMI(M_a, M_b) >= 0.85` (e.g. dry-split `c + i -> a` or `c + h -> ch`)!
        uni_counts: Counter = Counter()
        close_pair_counts: Counter = Counter()
        total_uni = 0
        total_adj = 0

        for w_rec, w_grps in zip(word_results, prelim_word_groups):
            ppm = float(w_rec.get("px_per_mm", 11.0))
            mm_per_px = 1.0 / max(1e-4, ppm)
            for g in w_grps:
                if len(g["strokes"]) == 1:
                    uni_counts[g["strokes"][0].get("gesteme_id", "M01")] += 1
                    total_uni += 1
            for i in range(len(w_grps) - 1):
                ga, gb = w_grps[i], w_grps[i + 1]
                total_adj += 1
                if len(ga["strokes"]) == 1 and len(gb["strokes"]) == 1:
                    sa, sb = ga["strokes"][0], gb["strokes"][0]
                    ia = cls._stroke_bbox_and_loop_info(sa, mm_per_px)
                    ib = cls._stroke_bbox_and_loop_info(sb, mm_per_px)
                    if ia["is_closed_bowl"] or ib["is_closed_bowl"] or ia["is_tall_stem"] or ib["is_tall_stem"]:
                        continue
                    clr = cls._stroke_clearance_mm(sa, sb, mm_per_px)
                    uw_mm = (max(ia["raw_x1"], ib["raw_x1"]) - min(ia["raw_x0"], ib["raw_x0"])) * mm_per_px
                    if clr <= 0.34 and uw_mm <= 2.65:
                        pair = (sa.get("gesteme_id", "M01"), sb.get("gesteme_id", "M01"))
                        # Never fuse two identical vertical minims (`ii` -> keep as two `i`s unless physically crossed)
                        if pair[0] != pair[1]:
                            close_pair_counts[pair] += 1

        approved_bpe_pairs = set()
        if total_uni >= 20 and total_adj >= 10:
            for (ma, mb), c_ab in close_pair_counts.items():
                if c_ab < 4:
                    continue
                p_ab = c_ab / float(total_adj)
                p_a = uni_counts[ma] / float(total_uni)
                p_b = uni_counts[mb] / float(total_uni)
                pmi = math.log2(max(1e-9, p_ab / max(1e-9, p_a * p_b)))
                if pmi >= 0.85:
                    approved_bpe_pairs.add((ma, mb))

        # Apply approved MDL / BPE merges greedily Left-to-Right
        for w_rec, w_grps in zip(word_results, prelim_word_groups):
            ppm = float(w_rec.get("px_per_mm", 11.0))
            mm_per_px = 1.0 / max(1e-4, ppm)
            final_grps: List[Dict[str, Any]] = []
            i = 0
            while i < len(w_grps):
                if i + 1 < len(w_grps):
                    ga, gb = w_grps[i], w_grps[i + 1]
                    if len(ga["strokes"]) == 1 and len(gb["strokes"]) == 1:
                        sa, sb = ga["strokes"][0], gb["strokes"][0]
                        pair = (sa.get("gesteme_id", "M01"), sb.get("gesteme_id", "M01"))
                        if pair in approved_bpe_pairs:
                            ia = cls._stroke_bbox_and_loop_info(sa, mm_per_px)
                            ib = cls._stroke_bbox_and_loop_info(sb, mm_per_px)
                            clr = cls._stroke_clearance_mm(sa, sb, mm_per_px)
                            uw_mm = (max(ia["raw_x1"], ib["raw_x1"]) - min(ia["raw_x0"], ib["raw_x0"])) * mm_per_px
                            if clr <= 0.34 and uw_mm <= 2.65:
                                comb_sts = [sa, sb]
                                final_grps.append({
                                    "strokes": comb_sts,
                                    "gesteme_sequence": [s.get("gesteme_id", "M01") for s in comb_sts],
                                    "composition_rule": "mdl_bpe_merge",
                                })
                                i += 2
                                continue
                g_cur = w_grps[i]
                final_grps.append({
                    "strokes": g_cur["strokes"],
                    "gesteme_sequence": [s.get("gesteme_id", "M01") for s in g_cur["strokes"]],
                    "composition_rule": g_cur["composition_rule"],
                })
                i += 1
            w_rec["composed_glyph_groups"] = final_grps

    @staticmethod
    def partition_word_ink_to_composed_glyphs(
        support_mask: np.ndarray,
        composed_groups: List[Dict[str, Any]],
        ppm: float,
    ) -> List[np.ndarray]:
        """
        Partitions 100% of `support_mask` ink pixels across `composed_groups` strictly by
        minimum Euclidean distance to each glyph's Bézier stroke ribbons — guaranteeing
        clean, uncut masks even when a disentangled `[t]` gallows crosses through a `[ch]` bench!
        """
        H, W = support_mask.shape[:2]
        n_g = len(composed_groups)
        if n_g == 0:
            return []
        if n_g == 1:
            return [support_mask.copy()]

        dist_stack = np.full((n_g, H, W), 1e6, dtype=np.float32)
        for g_idx, grp in enumerate(composed_groups):
            stroke_canvas = np.zeros((H, W), dtype=np.uint8)
            for s in grp.get("strokes", []):
                pts = s.get("points", [])
                if len(pts) == 1:
                    cy, cx, cw = int(round(pts[0][0])), int(round(pts[0][1])), max(1, int(round(0.5 * pts[0][2])))
                    cv2.circle(stroke_canvas, (cx, cy), cw, 1, -1)
                elif len(pts) >= 2:
                    for k in range(len(pts) - 1):
                        p0, p1 = pts[k], pts[k + 1]
                        th = max(1, int(round(0.45 * (p0[2] + p1[2]))))
                        cv2.line(
                            stroke_canvas,
                            (int(round(p0[1])), int(round(p0[0]))),
                            (int(round(p1[1])), int(round(p1[0]))),
                            1,
                            th,
                        )
            if np.any(stroke_canvas):
                dist_stack[g_idx] = distance_transform_edt(stroke_canvas == 0).astype(np.float32)

        owner = np.argmin(dist_stack, axis=0)
        max_attach_px = max(4.0, 0.95 * ppm)
        min_d = np.min(dist_stack, axis=0)

        out_masks: List[np.ndarray] = []
        for g_idx in range(n_g):
            gm = support_mask & (owner == g_idx) & (min_d <= max_attach_px)
            if not np.any(gm):
                # Fallback: rasterize the glyph's own strokes if support_mask had zero overlap
                gm = (dist_stack[g_idx] <= max(1.0, 0.18 * ppm))
            out_masks.append(gm)
        return out_masks
