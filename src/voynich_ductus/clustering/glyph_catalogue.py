"""
Clean-Room Emergent Canonical Alphabet Induction (`glyph_catalogue.py`).

Induces an objective canonical glyph alphabet (`G01..Gnn`) with zero blurry-stamp
EM overwrites and zero dead code:
  1. Joint feature space: physical metric scale (`mm`), continuous Bézier winding/closure,
     crisp `10x10` fixed-mm Bézier canvas, kinematics, and 16-D PCA of DINOv2 embeddings.
  2. Natural Ward-Fisher emergence (`target_alphabet_size=None`) with stationary dots
     held in 1 unsplit stratum (`TINY_SCRIPT__TINY`) so all splits go to real letterforms.
  3. Conservative crisp `40x40` duplicate-only merge (`IoU >= 0.78`), preserving DINOv2
     cluster boundaries while merging true duplicates (dots, 345° open vs 360° closed 'o').
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.ndimage import binary_fill_holes
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from voynich_ductus.clustering.corpus_matcher import CorpusCorrespondenceMatcher
from voynich_ductus.embeddings.geometric_features import GeometricFeatureExtractor
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration


class GlyphCatalogue:
    """Clean-room unsupervised canonical alphabet induction and catalogue builder."""

    def __init__(
        self,
        target_alphabet_size: Optional[int] = None,
        distance_threshold: Optional[float] = None,
        min_cluster_size: int = 3,
        max_samples: int = 36,
    ):
        self.target_alphabet_size = target_alphabet_size
        self.distance_threshold = distance_threshold
        self.min_cluster_size = int(min_cluster_size)
        self.max_samples = int(max_samples)
        self.feature_extractor = GeometricFeatureExtractor()
        self.correspondence_matcher = CorpusCorrespondenceMatcher()
        self._dino_cache: Dict[str, np.ndarray] = {}
        self._dino_disk_loaded = False
        self._dino_engine: Any = None

    # ------------------------------------------------------------------
    # Physical Topology & Crisp Bézier Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def count_glyph_loops(g: Dict[str, Any], stroke_key: str = "strokes") -> int:
        if "loop_count" in g and isinstance(g["loop_count"], (int, np.integer)):
            return int(max(0, min(6, int(g["loop_count"]))))
        hp = g.get("hole_polygons")
        if isinstance(hp, list) and len(hp) > 0:
            return int(min(6, len(hp)))
        strokes = g.get(stroke_key) or g.get("strokes", [])
        loops = 0
        for s in strokes:
            pts = s.get("points", [])
            if len(pts) < 6:
                continue
            ppm = float(s.get("px_per_mm", 10.0))
            mm_per_px = 1.0 / max(1e-4, ppm)
            arr = np.asarray([[float(p[0]), float(p[1])] for p in pts], dtype=np.float64) * mm_per_px
            arc = float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))
            end_d = math.hypot(float(arr[0, 0] - arr[-1, 0]), float(arr[0, 1] - arr[-1, 1]))
            if arc >= 1.35 and end_d <= 0.55:
                loops += 1
        return int(min(6, loops))

    @classmethod
    def classify_glyph_topology(
        cls,
        g: Dict[str, Any],
        scale_calib: Optional[MetricScaleCalibration] = None,
        stroke_key: str = "strokes",
    ) -> str:
        if scale_calib is None:
            scale_calib = MetricScaleCalibration(manuscript_type="voynich")
        h_mm = float(g.get("height_mm", 0.0)) or scale_calib.px_to_mm(float(g.get("height", 20)))
        w_mm = float(g.get("width_mm", 0.0)) or scale_calib.px_to_mm(float(g.get("width", 20)))
        area_mm2 = float(g.get("area_mm2", 0.0)) or (h_mm * w_mm)
        sts = g.get(stroke_key) or g.get("strokes", [])

        if max(h_mm, w_mm) >= scale_calib.MACRO_DRAWING_MIN_HEIGHT_MM or area_mm2 >= scale_calib.MACRO_DRAWING_MIN_AREA_MM2:
            return "DRAWING_DEBRIS"
        is_dot = bool(g.get("is_dot", False)) or (bool(sts) and all(len(s.get("points", [])) <= 1 for s in sts))
        if is_dot or max(h_mm, w_mm) <= scale_calib.TINY_MAX_HEIGHT_MM:
            return "TINY_SCRIPT__TINY"
        if h_mm >= scale_calib.TALL_GALLOWS_MIN_HEIGHT_MM and h_mm >= 1.15 * w_mm:
            return "TALL_GALLOWS__TALL"
        if w_mm >= scale_calib.WIDE_BENCH_MIN_WIDTH_MM and w_mm >= 1.25 * h_mm:
            return "WIDE_LIGATURE__WIDE"
        return "CORE_SCRIPT__CORE"

    @staticmethod
    def extract_canonical_strokes_mm(
        g: Dict[str, Any],
        stroke_key: str = "strokes",
    ) -> List[List[List[float]]]:
        strokes = g.get(stroke_key) or g.get("strokes", [])
        all_pts = [p for s in strokes for p in s.get("points", [])]
        if not all_pts:
            return []
        ys = [float(p[0]) for p in all_pts]
        xs = [float(p[1]) for p in all_pts]
        cy_px, cx_px = 0.5 * (min(ys) + max(ys)), 0.5 * (min(xs) + max(xs))
        h_mm = float(g.get("height_mm", 0.0))
        h_px = float(g.get("height", 0.0))
        ppm = (h_px / h_mm) if (h_mm > 0.1 and h_px > 1.0) else float(strokes[0].get("px_per_mm", 10.0))
        mm_per_px = 1.0 / max(1e-4, ppm)
        out = []
        for s in strokes:
            pts = s.get("points", [])
            if not pts:
                continue
            out.append([
                [
                    round((float(p[0]) - cy_px) * mm_per_px, 3),
                    round((float(p[1]) - cx_px) * mm_per_px, 3),
                    round(max(0.14, (float(p[2]) if len(p) > 2 else 0.42 * ppm) * mm_per_px), 3),
                ]
                for p in pts
            ])
        return out

    @staticmethod
    def render_bezier_mm_canvas(
        strokes_mm: List[List[List[float]]],
        canvas_dim: int = 40,
        window_mm: Optional[float] = 5.2,
    ) -> np.ndarray:
        """Crisp anti-aliased `[0, 1]` Bézier canvas (light sigma=0.35 tolerance)."""
        canvas = np.zeros((canvas_dim, canvas_dim), dtype=np.float32)
        if not strokes_mm:
            return canvas
        if window_mm is None:
            all_y = [p[0] for st in strokes_mm for p in st]
            all_x = [p[1] for st in strokes_mm for p in st]
            if not all_y:
                return canvas
            eff_win = max(0.65, max(max(all_y) - min(all_y), max(all_x) - min(all_x)) + 0.55) / 0.82
        else:
            eff_win = max(1.0, float(window_mm))
        px_per_mm = float(canvas_dim) / eff_win
        half = 0.5 * float(canvas_dim)
        for st in strokes_mm:
            if len(st) == 1:
                cv2.circle(canvas, (int(round(half + st[0][1] * px_per_mm)), int(round(half + st[0][0] * px_per_mm))), max(1, int(round(0.5 * st[0][2] * px_per_mm))), 1.0, -1, cv2.LINE_AA)
            elif len(st) >= 2:
                for k in range(len(st) - 1):
                    p0, p1 = st[k], st[k + 1]
                    th = max(1, int(round(0.5 * (p0[2] + p1[2]) * px_per_mm)))
                    cv2.line(canvas, (int(round(half + p0[1] * px_per_mm)), int(round(half + p0[0] * px_per_mm))), (int(round(half + p1[1] * px_per_mm)), int(round(half + p1[0] * px_per_mm))), 1.0, th, cv2.LINE_AA)
        canvas = cv2.GaussianBlur(np.clip(canvas, 0.0, 1.0), (3, 3), 0.35)
        mx = float(np.max(canvas))
        return (canvas / mx) if mx > 1e-4 else canvas

    @staticmethod
    def _soft_canvas_iou(ca: np.ndarray, cb: np.ndarray) -> float:
        u = float(np.sum(np.maximum(ca, cb)))
        return float(np.sum(np.minimum(ca, cb))) / u if u > 1e-5 else 0.0

    @staticmethod
    def _continuous_bezier_winding_and_closure(strokes_mm: List[List[List[float]]]) -> Tuple[float, float, float]:
        soft_closure, signed_winding, abs_turning = 0.0, 0.0, 0.0
        for st in strokes_mm:
            if len(st) < 3:
                continue
            pts = np.asarray([[p[0], p[1]] for p in st], dtype=np.float64)
            ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
            arc = float(np.sum(ds))
            if arc < 0.35:
                continue
            valid = ds > 1e-4
            ang = np.arctan2(-np.diff(pts[:, 0])[valid], np.diff(pts[:, 1])[valid])
            if len(ang) >= 2:
                da = (np.diff(ang) + np.pi) % (2.0 * np.pi) - np.pi
                sw = float(np.sum(da) / (2.0 * np.pi))
                at = float(np.sum(np.abs(da)) / (2.0 * np.pi))
                signed_winding += sw
                abs_turning += at
                end_d = math.hypot(float(pts[0, 0] - pts[-1, 0]), float(pts[0, 1] - pts[-1, 1]))
                if at >= 0.55 and arc >= 1.25:
                    soft_closure += min(1.0, at / 0.88) * math.exp(-end_d / 0.55)
        return min(1.6, soft_closure), signed_winding, abs_turning

    # ------------------------------------------------------------------
    # Joint DINOv2 + Crisp Bézier + Physical Scale Feature Extraction
    # ------------------------------------------------------------------
    def _compute_dinov2_pca(self, mini_patches: List[np.ndarray], n_components: int = 16) -> np.ndarray:
        n = len(mini_patches)
        if n == 0:
            return np.zeros((0, n_components), dtype=np.float32)

        cache_path = Path("data/intermediate/dinov2_patch_cache.pkl")
        if not self._dino_disk_loaded:
            self._dino_disk_loaded = True
            if cache_path.exists():
                try:
                    with open(cache_path, "rb") as f:
                        self._dino_cache = pickle.load(f)
                except Exception:
                    self._dino_cache = {}

        hashes = [hashlib.sha1(p.tobytes()).hexdigest() for p in mini_patches]
        missing = [(i, hashes[i], mini_patches[i]) for i in range(n) if hashes[i] not in self._dino_cache]
        if missing:
            try:
                if self._dino_engine is None:
                    from voynich_ductus.vectorizer.comparative_vectorizers import DINOv2EmbeddingEngine
                    self._dino_engine = DINOv2EmbeddingEngine()
                uniq: Dict[str, np.ndarray] = {}
                for _, h_k, mp in missing:
                    if h_k not in uniq:
                        uniq[h_k] = mp
                keys_u = list(uniq.keys())
                imgs_u = [cv2.cvtColor(uniq[k], cv2.COLOR_GRAY2RGB) for k in keys_u]
                embs_u = self._dino_engine.extract_batch(imgs_u)
                for k, e in zip(keys_u, embs_u):
                    self._dino_cache[k] = np.asarray(e, dtype=np.float32)
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(cache_path, "wb") as f:
                        pickle.dump(self._dino_cache, f)
                except Exception:
                    pass
            except Exception:
                return np.zeros((n, n_components), dtype=np.float32)

        if not all(h in self._dino_cache for h in hashes):
            return np.zeros((n, n_components), dtype=np.float32)

        raw = np.vstack([self._dino_cache[h] for h in hashes]).astype(np.float32)
        if n < 4:
            out = np.zeros((n, n_components), dtype=np.float32)
            c = min(n_components, raw.shape[1])
            out[:, :c] = raw[:, :c]
            return out
        k_pca = min(n_components, n - 1, raw.shape[1])
        proj = PCA(n_components=k_pca, random_state=42).fit_transform(raw)
        norms = np.maximum(1e-6, np.linalg.norm(proj, axis=1, keepdims=True))
        proj = proj / norms
        if k_pca < n_components:
            pad = np.zeros((n, n_components - k_pca), dtype=np.float32)
            proj = np.hstack([proj, pad])
        return proj.astype(np.float32)

    def extract_glyph_features(self, glyphs: List[Dict[str, Any]], stroke_key: str = "strokes") -> np.ndarray:
        if not glyphs:
            return np.zeros((0, 1), dtype=np.float32)

        mini_patches: List[np.ndarray] = []
        partials: List[List[float]] = []
        patch_dim = 32

        for g in glyphs:
            strokes = g.get(stroke_key) or g.get("strokes", [])
            gw = max(1.0, float(g.get("width", 20)))
            gh = max(1.0, float(g.get("height", 20)))
            area = float(g.get("area", gw * gh))
            h_mm = float(g.get("height_mm", 0.0))
            w_mm = float(g.get("width_mm", 0.0))
            a_mm2 = float(g.get("area_mm2", 0.0))
            log_h = math.log(max(0.2, h_mm if h_mm > 0 else gh))
            log_w = math.log(max(0.2, w_mm if w_mm > 0 else gw))
            log_area = math.log(max(0.05, a_mm2 if a_mm2 > 0 else area))
            aspect = math.log(gw / gh)
            fill = float(g.get("fill_factor", area / max(1.0, gw * gh)))

            strokes_mm = self.extract_canonical_strokes_mm(g, stroke_key=stroke_key)
            soft_cl, swind, aturn = self._continuous_bezier_winding_and_closure(strokes_mm)
            is_s = ("serafini" in str(g.get("page_id", ""))) or (str(g.get("corpus_type", "")) == "seraphinianus")
            bez_10 = self.render_bezier_mm_canvas(strokes_mm, canvas_dim=10, window_mm=(7.4 if is_s else 5.0)).ravel()

            # Build normalized 32x32 patch for DINOv2 & 8x8 spatial density
            mp = np.zeros((patch_dim, patch_dim), dtype=np.uint8)
            g_mask = g.get("mask")
            if isinstance(g_mask, np.ndarray) and g_mask.size >= 4:
                mh, mw = g_mask.shape[:2]
                sc = min(26.0 / max(1, mh), 26.0 / max(1, mw))
                nh, nw = max(2, min(28, int(round(mh * sc)))), max(2, min(28, int(round(mw * sc))))
                res = (g_mask[np.ix_(np.linspace(0, mh - 1, nh).astype(int), np.linspace(0, mw - 1, nw).astype(int))] > 0).astype(np.uint8) * 255
                mp[(patch_dim - nh) // 2:(patch_dim - nh) // 2 + nh, (patch_dim - nw) // 2:(patch_dim - nw) // 2 + nw] = res
            else:
                mp = (self.render_bezier_mm_canvas(strokes_mm, canvas_dim=patch_dim, window_mm=None) * 255.0).astype(np.uint8)
            mini_patches.append(mp)

            pnorm = (mp > 64).astype(np.float32)
            grid_8 = pnorm.reshape(8, 4, 8, 4).mean(axis=(1, 3)).ravel()
            filled_p = binary_fill_holes(pnorm > 0.5)
            hole_ratio = float(np.sum(filled_p & (~(pnorm > 0.5)))) / float(max(1, np.sum(filled_p)))

            if strokes:
                s_feats = self.feature_extractor.extract_batch(strokes)
                mf = np.mean(s_feats, axis=0) if len(s_feats) > 0 else np.zeros(16, dtype=np.float32)
            else:
                mf = np.zeros(16, dtype=np.float32)

            vec = [
                soft_cl, swind, aturn, log_h, log_w, log_area, hole_ratio, aspect, fill, float(len(strokes)),
                float(mf[0]), float(mf[2]), float(mf[7]), float(mf[8]),
                float(mf[11]), float(mf[12]), float(mf[13]), float(mf[14]), float(mf[15]),
            ]
            vec.extend(bez_10.tolist())
            vec.extend(grid_8.tolist())
            partials.append(vec)

        X_base = np.asarray(partials, dtype=np.float32)
        X_dino = self._compute_dinov2_pca(mini_patches, n_components=16)
        X_raw = np.hstack([X_base, X_dino])
        X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
        X_scaled = StandardScaler().fit_transform(X_raw).astype(np.float32)

        # Dimension-balanced post-scaler weights (normalize block L2 energy by sqrt(block_dim)!)
        weights = np.ones(X_scaled.shape[1], dtype=np.float32)
        weights[0:3] = 1.80     # continuous winding & soft closure (3 dims)
        weights[3:6] = 1.40     # physical mm scale (3 dims, moderated so '8' != '9')
        weights[6:10] = 1.10    # hole_ratio, aspect, fill, stroke_count (4 dims)
        weights[19:119] = 0.38  # 10x10 fixed-mm Bézier canvas (100 dims -> block norm ~3.8)
        weights[119:183] = 0.20 # 8x8 density grid (64 dims -> block norm ~1.6)
        weights[183:] = 1.60    # 16-D DINOv2 visual embeddings (16 dims -> block norm ~6.4, dominant)
        return X_scaled * weights[None, :]

    # ------------------------------------------------------------------
    # Natural Ward-Fisher Emergence & Conservative Duplicate Merge
    # ------------------------------------------------------------------
    @staticmethod
    def _discover_emergent_clusters(
        glyphs: List[Dict[str, Any]],
        X_scaled: np.ndarray,
        topo_groups: Dict[str, List[int]],
    ) -> Tuple[List[Tuple[int, List[int], List[Dict[str, Any]]]], Dict[str, Any]]:
        debris_groups = {tg: idxs for tg, idxs in topo_groups.items() if tg.startswith("DRAWING_DEBRIS")}
        raw_lexical = {tg: idxs for tg, idxs in topo_groups.items() if not tg.startswith("DRAWING_DEBRIS")}
        N_lex = sum(len(v) for v in raw_lexical.values())
        min_support = max(4, min(14, int(round(0.0020 * N_lex)))) if N_lex >= 20 else max(1, N_lex // 4)

        lexical_strata: Dict[str, List[int]] = {}
        sparse: List[int] = []
        for tg, idxs in raw_lexical.items():
            if len(idxs) >= min_support or N_lex < 20:
                lexical_strata[tg] = list(idxs)
            else:
                sparse.extend(idxs)
        if sparse:
            target_k = max(lexical_strata.keys(), key=lambda k: len(lexical_strata[k])) if lexical_strata else "CORE_SCRIPT__CORE"
            lexical_strata.setdefault(target_k, []).extend(sparse)

        if N_lex < 8 or not lexical_strata:
            out = [(i, idxs, [glyphs[j] for j in idxs]) for i, idxs in enumerate(list(lexical_strata.values()) + list(debris_groups.values()))]
            return out, {"induction_mode": "emergent_small_sample", "lexical_archetypes": len(lexical_strata), "debris_bins": len(debris_groups)}

        all_lex = [i for idxs in lexical_strata.values() for i in idxs]
        tss = max(1e-6, float(np.sum((X_scaled[all_lex] - np.mean(X_scaled[all_lex], axis=0, keepdims=True)) ** 2)))

        def _stats(idxs: List[int]) -> Tuple[np.ndarray, float]:
            pts = X_scaled[idxs]
            mu = np.mean(pts, axis=0)
            return mu, float(np.sum((pts - mu) ** 2))

        trees: Dict[str, Tuple[Dict[int, List[int]], Dict[int, Tuple[int, int]], float]] = {}
        overflow: Dict[str, List[int]] = {}
        leaves: List[Tuple[str, int, List[int], float]] = []
        pq: List[Tuple[float, int, str, int, int, int, float, float, float]] = []
        uid = 0

        for tg, idxs in lexical_strata.items():
            m = len(idxs)
            _, w0 = _stats(idxs)
            if m < 2 * min_support or tg.startswith("TINY_SCRIPT"):
                leaves.append((tg, 0, idxs, w0))
                continue
            if m > 3600:
                sel = np.linspace(0, m - 1, 3600, dtype=int)
                sel_s = set(int(v) for v in sel)
                active = [idxs[k] for k in sel]
                overflow[tg] = [idxs[k] for k in range(m) if k not in sel_s]
                w_sc = float(m) / float(len(active))
                ms_eff = max(4, int(round(min_support / w_sc)))
            else:
                active, w_sc, ms_eff = idxs, 1.0, min_support

            mc = len(active)
            Z = linkage(X_scaled[active], method="ward")
            nm = {k: [active[k]] for k in range(mc)}
            nc = {}
            for s_i in range(mc - 1):
                c1, c2 = int(Z[s_i, 0]), int(Z[s_i, 1])
                nm[mc + s_i] = nm[c1] + nm[c2]
                nc[mc + s_i] = (c1, c2)
            root = 2 * mc - 2
            trees[tg] = (nm, nc, w_sc)
            leaves.append((tg, root, nm[root], w0))
            c1, c2 = nc[root]
            if len(nm[c1]) >= ms_eff and len(nm[c2]) >= ms_eff:
                mu1, w1 = _stats(nm[c1])
                mu2, w2 = _stats(nm[c2])
                rho = float(np.linalg.norm(mu1 - mu2)) / math.sqrt(max(1e-6, (w1 + w2) / float(len(nm[c1]) + len(nm[c2]))))
                sc = rho * (((len(nm[c1]) + len(nm[c2])) * w_sc) / float(N_lex)) ** 0.35
                uid += 1
                heapq.heappush(pq, (-sc, uid, tg, root, c1, c2, w1 * w_sc, w2 * w_sc, rho))

        max_horizon = min(84, max(48, N_lex // max(1, min_support)))
        snapshots = [(len(leaves), sum(x[3] for x in leaves) / tss, 9.99, list(leaves))]
        while pq and len(leaves) < max_horizon:
            _, _, tg_k, nid, c1, c2, w1, w2, rho = heapq.heappop(pq)
            pos = next((i for i, x in enumerate(leaves) if x[0] == tg_k and x[1] == nid), -1)
            if pos < 0:
                continue
            nm_l, nc_l, w_sc_l = trees[tg_k]
            ms_l = max(4, int(round(min_support / w_sc_l)))
            leaves.pop(pos)
            leaves.append((tg_k, c1, nm_l[c1], w1))
            leaves.append((tg_k, c2, nm_l[c2], w2))
            for ch in (c1, c2):
                if ch in nc_l:
                    cc1, cc2 = nc_l[ch]
                    if len(nm_l[cc1]) >= ms_l and len(nm_l[cc2]) >= ms_l:
                        mu1, cw1 = _stats(nm_l[cc1])
                        mu2, cw2 = _stats(nm_l[cc2])
                        r_c = float(np.linalg.norm(mu1 - mu2)) / math.sqrt(max(1e-6, (cw1 + cw2) / float(len(nm_l[cc1]) + len(nm_l[cc2]))))
                        sc_c = r_c * (((len(nm_l[cc1]) + len(nm_l[cc2])) * w_sc_l) / float(N_lex)) ** 0.35
                        uid += 1
                        heapq.heappush(pq, (-sc_c, uid, tg_k, ch, cc1, cc2, cw1 * w_sc_l, cw2 * w_sc_l, r_c))
            snapshots.append((len(leaves), sum(x[3] for x in leaves) / tss, rho, list(leaves)))

        if len(snapshots) >= 3:
            ks = np.array([s[0] for s in snapshots], dtype=np.float64)
            ds = np.array([s[1] for s in snapshots], dtype=np.float64)
            kn = (ks - ks[0]) / max(1.0, ks[-1] - ks[0])
            dn = (ds - ds[-1]) / max(1e-6, ds[0] - ds[-1])
            knee = 1.0 - kn - dn
            elig = [i for i in range(len(snapshots)) if ds[i] <= 0.44] or [i for i in range(len(snapshots)) if ks[i] >= min(52, int(ks[-1]))]
            elbow = max(elig, key=lambda i: float(knee[i])) if elig else int(np.argmax(knee))
        else:
            elbow = len(snapshots) - 1

        chosen_k, chosen_ds, chosen_rho, chosen_leaves = snapshots[elbow]
        by_tg: Dict[str, List[List[int]]] = {}
        ordered_lists: List[List[int]] = []
        for tg_l, _, mems, _ in chosen_leaves:
            ml = list(mems)
            ordered_lists.append(ml)
            by_tg.setdefault(tg_l, []).append(ml)

        for tg_ov, ov in overflow.items():
            tl = by_tg.get(tg_ov, [])
            if len(tl) == 1:
                tl[0].extend(ov)
            elif len(tl) > 1 and ov:
                mus = np.vstack([np.mean(X_scaled[ll], axis=0) for ll in tl])
                for b0 in range(0, len(ov), 4096):
                    bi = ov[b0:b0 + 4096]
                    for g_i, li in zip(bi, np.argmin(pairwise_distances(X_scaled[bi], mus), axis=1)):
                        tl[int(li)].append(g_i)

        raw_out = []
        for cid, ml in enumerate(ordered_lists + list(debris_groups.values())):
            raw_out.append((cid, ml, [glyphs[i] for i in ml]))
        return raw_out, {
            "induction_mode": "emergent_kneedle_fisher",
            "lexical_archetypes": int(chosen_k),
            "debris_bins": len(debris_groups),
            "kneedle_wcss_ratio": round(float(chosen_ds), 4),
            "fisher_rho_at_elbow": round(float(chosen_rho), 3),
        }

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
        Conservative crisp 40x40 duplicate-only merge (ZERO destructive EM overwrite!):
        merges stationary dots into 1 dot archetype, and merges near-identical medoids
        (`IoU >= 0.78`, `scale <= 1.25x`, matching loop count OR both soft-closed 'o' bowls).
        """
        win_mm = 7.6 if corpus_type.lower() == "seraphinianus" else 5.2
        strokes_mm_all = [cls.extract_canonical_strokes_mm(g, stroke_key=stroke_key) for g in glyphs]
        canv_f = [cls.render_bezier_mm_canvas(sm, canvas_dim=40, window_mm=win_mm) for sm in strokes_mm_all]
        canv_n = [cls.render_bezier_mm_canvas(sm, canvas_dim=32, window_mm=None) for sm in strokes_mm_all]
        soft_cl_all = [cls._continuous_bezier_winding_and_closure(sm)[0] for sm in strokes_mm_all]

        lexical_lists = [list(idxs) for _, idxs, cg in raw_clusters if idxs and not cg[0].get("topology_group", "").startswith("DRAWING_DEBRIS")]
        debris_lists = [list(idxs) for _, idxs, cg in raw_clusters if idxs and cg[0].get("topology_group", "").startswith("DRAWING_DEBRIS")]

        def _medoid(m_idxs: List[int]) -> int:
            if len(m_idxs) == 1:
                return m_idxs[0]
            mu = np.mean(X_scaled[m_idxs], axis=0, keepdims=True)
            return m_idxs[int(np.argmin(pairwise_distances(X_scaled[m_idxs], mu).ravel()))]

        def _is_dot(g: Dict[str, Any]) -> bool:
            if g.get("is_dot"):
                return True
            sts = g.get(stroke_key) or g.get("strokes", [])
            if sts and all(len(s.get("points", [])) <= 1 for s in sts):
                return True
            return float(g.get("height_mm", 2.0)) <= 1.5 and float(g.get("width_mm", 2.0)) <= 1.5 and cls.count_glyph_loops(g, stroke_key) == 0 and sum(float(s.get("length_mm", 0.0)) for s in sts) <= 0.35

        merges_done = 0
        merged_any = True
        while merged_any and len(lexical_lists) >= 2:
            merged_any = False
            meds = [_medoid(ml) for ml in lexical_lists]
            best_pair, best_iou = None, 0.78
            for i in range(len(lexical_lists)):
                ga = glyphs[meds[i]]
                ha, wa = max(0.3, float(ga.get("height_mm", 2.0))), max(0.3, float(ga.get("width_mm", 2.0)))
                la, da = cls.count_glyph_loops(ga, stroke_key), _is_dot(ga)
                for j in range(i + 1, len(lexical_lists)):
                    gb = glyphs[meds[j]]
                    hb, wb = max(0.3, float(gb.get("height_mm", 2.0))), max(0.3, float(gb.get("width_mm", 2.0)))
                    lb, db = cls.count_glyph_loops(gb, stroke_key), _is_dot(gb)
                    if da and db:
                        best_pair, best_iou = (i, j), 1.0
                        break
                    if da != db:
                        continue
                    # Allow 345° slightly-open 'o' (0L) to merge with 360° closed 'o' (1L) when both have high soft_closure
                    both_soft_closed = (soft_cl_all[meds[i]] >= 0.45 and soft_cl_all[meds[j]] >= 0.45)
                    if la != lb and not (abs(la - lb) == 1 and both_soft_closed):
                        continue
                    if max(ha / hb, hb / ha) > 1.25 or max(wa / wb, wb / wa) > 1.25:
                        continue
                    comb = 0.55 * cls._soft_canvas_iou(canv_f[meds[i]], canv_f[meds[j]]) + 0.45 * cls._soft_canvas_iou(canv_n[meds[i]], canv_n[meds[j]])
                    if comb > best_iou:
                        best_iou, best_pair = comb, (i, j)
                if best_pair is not None and best_iou == 1.0:
                    break
            if best_pair is not None:
                i, j = best_pair
                lexical_lists[i] = lexical_lists[i] + lexical_lists[j]
                lexical_lists.pop(j)
                merges_done += 1
                merged_any = True

        out = [(cid, ml, [glyphs[i] for i in ml]) for cid, ml in enumerate(lexical_lists + debris_lists)]
        return out, {"forger_splits": 0, "forger_merges": merges_done, "generative_em_reassigned": 0, "final_lexical_archetypes": len(lexical_lists)}

    # ------------------------------------------------------------------
    # Public Catalogue Builders & Exporter
    # ------------------------------------------------------------------
    def build_catalogue(
        self,
        glyphs: List[Dict[str, Any]],
        corpus_type: str = "voynich",
        scale_calib: Optional[MetricScaleCalibration] = None,
        stroke_key: str = "strokes",
        tag_field: str = "canonical_type",
    ) -> Dict[str, Any]:
        if not glyphs:
            return {"total_glyphs": 0, "canonical_alphabet_size": 0, "alphabet": []}
        if scale_calib is None:
            scale_calib = MetricScaleCalibration(manuscript_type=corpus_type)

        X_scaled = self.extract_glyph_features(glyphs, stroke_key=stroke_key)
        topo_groups: Dict[str, List[int]] = {}
        for idx, g in enumerate(glyphs):
            g["loop_count"] = self.count_glyph_loops(g, stroke_key=stroke_key)
            g["topology_group"] = self.classify_glyph_topology(g, scale_calib=scale_calib, stroke_key=stroke_key)
            topo_groups.setdefault(g["topology_group"], []).append(idx)

        emergence_meta: Dict[str, Any] = {"induction_mode": "explicit_target"}
        if self.target_alphabet_size is None:
            raw_clusters, emergence_meta = self._discover_emergent_clusters(glyphs, X_scaled, topo_groups)
            if len(glyphs) >= 12:
                raw_clusters, gate_stats = self._apply_generative_forger_gate(glyphs, X_scaled, raw_clusters, corpus_type=corpus_type, stroke_key=stroke_key)
                emergence_meta.update(gate_stats)
        else:
            raw_clusters = []
            cid = 0
            eff_tot = max(1, sum(len(v) for k, v in topo_groups.items() if not k.startswith("DRAWING_DEBRIS")))
            for tg, indices in topo_groups.items():
                if tg.startswith("DRAWING_DEBRIS") or len(indices) <= 2:
                    raw_clusters.append((cid, indices, [glyphs[i] for i in indices]))
                    cid += 1
                    continue
                k_sub = max(1, min(int(round(self.target_alphabet_size * (len(indices) / float(eff_tot)))), len(indices)))
                if k_sub == 1:
                    raw_clusters.append((cid, indices, [glyphs[i] for i in indices]))
                    cid += 1
                else:
                    lbls = AgglomerativeClustering(n_clusters=k_sub, metric="euclidean", linkage="ward").fit_predict(X_scaled[indices])
                    for sl in sorted(set(lbls)):
                        sub_i = [indices[i] for i in np.where(lbls == sl)[0]]
                        raw_clusters.append((cid, sub_i, [glyphs[i] for i in sub_i]))
                        cid += 1

        raw_clusters.sort(key=lambda item: (1 if item[2][0].get("topology_group", "").startswith("DRAWING_DEBRIS") else 0, -len(item[2])))

        alphabet_entries: List[Dict[str, Any]] = []
        assigned_codes = set()
        win_m = 7.6 if corpus_type.lower() == "seraphinianus" else 5.2

        for rank, (cluster_id, indices, c_glyphs) in enumerate(raw_clusters, start=1):
            c_pts = X_scaled[indices]
            centroid = np.mean(c_pts, axis=0, keepdims=True)
            dists = pairwise_distances(c_pts, centroid).ravel()

            # Select consensus-aligned medoid: build 48x48 mean consensus raster of the closest 32 members
            # and pick the candidate exemplar with highest soft IoU against the cluster consensus!
            best_loc = int(np.argmin(dists))
            if len(indices) > 2:
                cands = np.argsort(dists)[:min(24, len(indices))]
                evals = np.argsort(dists)[:min(36, len(indices))]
                union_l = sorted(set(int(x) for x in cands) | set(int(x) for x in evals))
                cf = {li: self.render_bezier_mm_canvas(self.extract_canonical_strokes_mm(c_glyphs[li], stroke_key), 48, win_m).ravel() for li in union_l}
                cn = {li: self.render_bezier_mm_canvas(self.extract_canonical_strokes_mm(c_glyphs[li], stroke_key), 36, None).ravel() for li in union_l}
                cons_f = np.mean([cf[int(li)] for li in evals], axis=0)
                cons_n = np.mean([cn[int(li)] for li in evals], axis=0)
                best_sc = -1e9
                for li in cands:
                    li = int(li)
                    uf = float(np.sum(np.maximum(cons_f, cf[li])))
                    un = float(np.sum(np.maximum(cons_n, cn[li])))
                    sc_f = float(np.sum(np.minimum(cons_f, cf[li]))) / max(1e-5, uf)
                    sc_n = float(np.sum(np.minimum(cons_n, cn[li]))) / max(1e-5, un)
                    sc = 0.55 * sc_f + 0.45 * sc_n
                    if sc > best_sc:
                        best_sc, best_loc = sc, li

            exemplar = c_glyphs[best_loc]
            med_strokes_mm = self.extract_canonical_strokes_mm(exemplar, stroke_key=stroke_key)
            if not med_strokes_mm:
                for cand_i in np.argsort(dists):
                    cand_sm = self.extract_canonical_strokes_mm(c_glyphs[int(cand_i)], stroke_key=stroke_key)
                    if cand_sm:
                        exemplar = c_glyphs[int(cand_i)]
                        med_strokes_mm = cand_sm
                        break
            type_name = f"G{rank:02d}"
            c_topo = exemplar.get("topology_group", "CORE_SCRIPT__CORE")
            c_loops = int(exemplar.get("loop_count", 0))

            # Clean outlier tagging (distance threshold or > 2.5 MAD from cluster median)
            med_d = float(np.median(dists))
            mad_d = max(0.5, float(np.median(np.abs(dists - med_d))) * 1.4826)
            thr = float(self.distance_threshold) if self.distance_threshold is not None else (med_d + 2.8 * mad_d)
            inliers, outliers = 0, 0
            rej_bins: Dict[str, int] = {"INLIER_CONFORMANT": 0}
            for li, g in enumerate(c_glyphs):
                g[tag_field] = type_name
                g["medoid_distance"] = round(float(dists[li]), 3)
                is_out = bool(dists[li] > thr) and (li != best_loc)
                g["is_outlier"] = is_out
                g["outlier_bin"] = "FEATURE_DISTANCE_OUTLIER" if is_out else "INLIER_CONFORMANT"
                rej_bins[g["outlier_bin"]] = rej_bins.get(g["outlier_bin"], 0) + 1
                if is_out:
                    outliers += 1
                else:
                    inliers += 1

            # Up to 36 conformant sample instances sorted by ascending distance to medoid, interleaved across pages
            by_page: Dict[str, List[int]] = {}
            for li in np.argsort(dists):
                li = int(li)
                if not c_glyphs[li].get("is_outlier", False) or li == best_loc:
                    by_page.setdefault(str(c_glyphs[li].get("page_id", "")), []).append(li)
            picked: List[int] = [best_loc]
            seen = {best_loc}
            pkeys = sorted(by_page.keys())
            ptrs = {pk: 0 for pk in pkeys}
            while len(picked) < self.max_samples:
                added = False
                for pk in pkeys:
                    while ptrs[pk] < len(by_page[pk]) and by_page[pk][ptrs[pk]] in seen:
                        ptrs[pk] += 1
                    if ptrs[pk] < len(by_page[pk]):
                        li = by_page[pk][ptrs[pk]]
                        ptrs[pk] += 1
                        picked.append(li)
                        seen.add(li)
                        added = True
                        if len(picked) >= self.max_samples:
                            break
                if not added:
                    break

            samples = []
            for li in picked:
                g = c_glyphs[li]
                samples.append({
                    "glyph_id": g.get("glyph_id", ""),
                    "page_id": g.get("page_id", ""),
                    "line_id": g.get("line_id", ""),
                    "word_id": g.get("word_id", ""),
                    "bbox": [int(x) for x in g.get("bbox", [0, 0, 0, 0])],
                    "polygon": g.get("polygon", []),
                    "width": int(g.get("width", 0)),
                    "height": int(g.get("height", 0)),
                    "height_mm": float(g.get("height_mm", 0.0)),
                    "width_mm": float(g.get("width_mm", 0.0)),
                    "height_dmm": float(g.get("height_dmm", 0.0)),
                    "width_dmm": float(g.get("width_dmm", 0.0)),
                    "area_mm2": float(g.get("area_mm2", 0.0)),
                    "stroke_count": len(g.get(stroke_key) or g.get("strokes", [])),
                    "loop_count": int(g.get("loop_count", 0)),
                    "topology_group": g.get("topology_group", ""),
                    "gesteme_sequence": g.get("gesteme_sequence", []),
                    "eva_char": g.get("eva_char", ""),
                    "crop_uri": g.get("crop_uri", ""),
                    "svg_content": g.get("svg_content", g.get("ductus_svg", "")),
                    "euler_svg_content": g.get("euler_svg_content", ""),
                    "euler_stroke_count": int(g.get("euler_stroke_count", 0)),
                    "png_rel": g.get("png_rel", ""),
                    "svg_rel": g.get("svg_rel", ""),
                    "is_outlier": bool(g.get("is_outlier", False)),
                    "outlier_bin": g.get("outlier_bin", "INLIER_CONFORMANT"),
                    "medoid_distance": float(g.get("medoid_distance", 0.0)),
                    "hole_polygons": g.get("hole_polygons", []),
                })

            mean_h = round(float(np.mean([g.get("height", 20) for g in c_glyphs])), 1)
            mean_w = round(float(np.mean([g.get("width", 20) for g in c_glyphs])), 1)
            mean_s = round(float(np.mean([len(g.get(stroke_key) or g.get("strokes", [])) for g in c_glyphs])), 2)
            if corpus_type.lower() == "seraphinianus":
                c_match = self.correspondence_matcher.match_serafini_archetype(type_name, mean_s, mean_w, mean_h, rank, cluster_glyphs=c_glyphs)
            else:
                c_match = self.correspondence_matcher.match_voynich_archetype(type_name, mean_s, mean_w, mean_h, rank, cluster_glyphs=c_glyphs)
            m_matches = self.correspondence_matcher.match_all_schemes(corpus_type, type_name, mean_s, mean_w, mean_h, rank, cluster_glyphs=c_glyphs)
            pages = sorted({str(g.get("page_id", "")) for g in c_glyphs if g.get("page_id")})

            alphabet_entries.append({
                "type_id": type_name,
                "rank": rank,
                "cluster_index": int(cluster_id),
                "ductus_engine": "euler_bernoulli" if stroke_key == "euler_strokes" else "quill_40",
                "frequency": len(c_glyphs),
                "folio_frequency": len(c_glyphs),
                "percentage": round(len(c_glyphs) / float(max(1, len(glyphs))) * 100.0, 2),
                "indexed_pages": pages,
                "page_count": len(pages),
                "topology_group": c_topo,
                "loop_count": c_loops,
                "exemplar_id": exemplar.get("glyph_id", ""),
                "exemplar_page_id": exemplar.get("page_id", ""),
                "exemplar_bbox": [int(x) for x in exemplar.get("bbox", [0, 0, 0, 0])],
                "exemplar_crop_uri": exemplar.get("crop_uri", ""),
                "exemplar_png": exemplar.get("png_rel", ""),
                "exemplar_svg": exemplar.get("svg_rel", ""),
                "exemplar_svg_content": exemplar.get("svg_content", exemplar.get("ductus_svg", "")),
                "exemplar_euler_svg_content": exemplar.get("euler_svg_content", ""),
                "canonical_strokes_mm": med_strokes_mm,
                "gesteme_sequence": exemplar.get("gesteme_sequence", []),
                "mean_strokes": round(float(np.mean([len(g.get(stroke_key) or g.get("strokes", [])) for g in c_glyphs])), 2),
                "mean_height": mean_h,
                "mean_width": mean_w,
                "mean_height_mm": float(exemplar.get("height_mm", 0.0)) or round(scale_calib.px_to_mm(mean_h), 2),
                "mean_width_mm": float(exemplar.get("width_mm", 0.0)) or round(scale_calib.px_to_mm(mean_w), 2),
                "mean_height_dmm": float(exemplar.get("height_dmm", 0.0)) or round(scale_calib.px_to_tenths_mm(mean_h), 1),
                "mean_width_dmm": float(exemplar.get("width_dmm", 0.0)) or round(scale_calib.px_to_tenths_mm(mean_w), 1),
                "inliers_count": inliers,
                "outliers_count": outliers,
                "outlier_ratio": round(outliers / max(1, len(c_glyphs)), 3),
                "rejection_bins": rej_bins,
                "corpus_match": c_match,
                "corpus_matches": m_matches,
                "total_instances_count": len(c_glyphs),
                "folio_instances_count": len(c_glyphs),
                "all_instances": samples,
                "sample_instances": samples,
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
        scale_calib: Optional[MetricScaleCalibration] = None,
    ) -> Dict[str, Any]:
        quill_cat = self.build_catalogue(glyphs, corpus_type=corpus_type, scale_calib=scale_calib, stroke_key="strokes", tag_field="canonical_type")
        euler_cat = self.build_catalogue(glyphs, corpus_type=corpus_type, scale_calib=scale_calib, stroke_key="euler_strokes", tag_field="euler_canonical_type")
        quill_cat["euler_alphabet"] = euler_cat.get("alphabet", [])
        quill_cat["euler_alphabet_size"] = len(quill_cat["euler_alphabet"])
        return quill_cat

    def export_catalogue_json(self, catalogue: Dict[str, Any], output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(catalogue, f, indent=2, ensure_ascii=False)
