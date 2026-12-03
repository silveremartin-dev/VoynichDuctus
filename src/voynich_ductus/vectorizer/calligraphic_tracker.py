"""
Clean-Room Biomechanical Calligraphic Vectorizer (`calligraphic_tracker.py`).

Converts a 2D ink mask into ordered `(y, x, w_px)` strokes governed in physical
millimeters (`mm`) by two clean, non-contradictory pen models:
  1. **Voynich Split Goose Quill (`single_stroke_mode=False`, 40° bevel)**:
     - 1-4 honest strokes per glyph, zero double-passing.
     - Closed 'o' bowls split into 2 descending strokes (left crescent + right arc).
     - Tall vertical gallows stems execute straight top-to-bottom FIRST, head/crossbar SECOND.
  2. **Codex Seraphinianus Continuous Cursive (`single_stroke_mode=True`)**:
     - Single unbroken L->R cursive tour per connected component.
     - Straight oblique slashes (`/`) remain 100% straight (zero micro-loops).
     - Protruding vertical lobes (`>= 2.2 px`, e.g. tiny 'e' wavelets in G19/G21 and 'ω' cusps)
       are preserved and opened into genuine round elliptical cursive loops.
     - Single gentle C2 smoothing pass (never collapses open loops).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import cv2
import networkx as nx
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter1d, label
from skimage.morphology import skeletonize

from voynich_ductus.vectorizer.stroke_graph import StrokeGraphExtractor

if TYPE_CHECKING:
    from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration


class CalligraphicVectorizer:
    """Clean-room biomechanical pen-nib stroke extractor in physical millimeters."""

    _DEG_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)

    def __init__(
        self,
        nib_angle_deg: float = 40.0,
        min_nib_width: float = 1.0,
        max_nib_width: float = 4.0,
    ):
        self.nib_angle_deg = float(nib_angle_deg)
        self.nib_angle_rad = float(np.deg2rad(self.nib_angle_deg))
        self.min_nib_width = float(min_nib_width)
        self.max_nib_width = float(max_nib_width)
        self._graph_extractor = StrokeGraphExtractor()

    # ------------------------------------------------------------------
    # Core Geometry & Nib Physics Helpers
    # ------------------------------------------------------------------
    def estimate_nib_width(self, stroke_angle_rad: float) -> float:
        """Broad-edge quill projection: max width perpendicular to nib, min parallel."""
        s = abs(math.sin(float(stroke_angle_rad) - self.nib_angle_rad))
        return float(self.min_nib_width + (self.max_nib_width - self.min_nib_width) * s)

    @staticmethod
    def _polyline_arc_mm(points: List[Tuple[float, ...]], mm_per_px: float) -> float:
        if len(points) < 2:
            return 0.0
        arr = np.asarray([[p[0], p[1]] for p in points], dtype=np.float64)
        ds = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        return float(np.sum(ds) * mm_per_px)

    @staticmethod
    def _signed_ring_area_xy(points: List[Tuple[float, ...]]) -> float:
        """Signed shoelace area in (x, y) image coords (negative = CCW in visual screen coords)."""
        if len(points) < 3:
            return 0.0
        xs = np.asarray([float(p[1]) for p in points], dtype=np.float64)
        ys = np.asarray([float(p[0]) for p in points], dtype=np.float64)
        return 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))

    @staticmethod
    def prune_skeleton_spurs(
        skel: np.ndarray,
        dist_map: np.ndarray,
        min_spur_len: int = 4,
        preserve_protrusions: bool = False,
    ) -> np.ndarray:
        """
        Removes tiny raster-staircase skeleton hairs while preserving genuine protrusions.
        When `preserve_protrusions=True` (Seraphinianus), ONLY 1-2px corner pimples are
        pruned so small 3-6px cursive 'e' wavelets (G19, G21) and 'ω' cusps are 100% kept.
        """
        pruned = skel.astype(bool).copy()
        h, w = pruned.shape
        if int(np.sum(pruned)) <= 5:
            return pruned

        def _deg(s: np.ndarray) -> np.ndarray:
            u8 = s.astype(np.uint8)
            return (cv2.filter2D(u8, cv2.CV_16U, CalligraphicVectorizer._DEG_KERNEL, borderType=cv2.BORDER_CONSTANT) * u8).astype(np.int32)

        for _ in range(3):
            deg = _deg(pruned)
            if not np.any(deg >= 3):
                break
            changed = False
            rem_count = int(np.sum(pruned))
            for ey, ex in np.argwhere(deg == 1):
                if not pruned[ey, ex]:
                    continue
                chain = [(int(ey), int(ex))]
                cy, cx = int(ey), int(ex)
                hit_j = False
                jy, jx = cy, cx
                max_walk = 3 if preserve_protrusions else max(min_spur_len + 2, int(round(float(dist_map[ey, ex]) * 1.6)) + 2)
                for _step in range(max_walk):
                    nbs = [
                        (ny, nx)
                        for ny in range(max(0, cy - 1), min(h, cy + 2))
                        for nx in range(max(0, cx - 1), min(w, cx + 2))
                        if (ny != cy or nx != cx) and pruned[ny, nx] and (ny, nx) not in chain
                    ]
                    if not nbs:
                        break
                    j_nbs = [p for p in nbs if deg[p[0], p[1]] >= 3]
                    ny, nx = j_nbs[0] if j_nbs else nbs[0]
                    if deg[ny, nx] >= 3:
                        hit_j = True
                        jy, jx = ny, nx
                        break
                    chain.append((ny, nx))
                    cy, cx = ny, nx

                if hit_j and (rem_count - len(chain)) >= 4:
                    tip_dist = math.hypot(float(ey - jy), float(ex - jx))
                    lim = 1.5 if preserve_protrusions else max(float(min_spur_len), float(dist_map[jy, jx]) * 1.35 + 0.6)
                    if tip_dist <= lim:
                        for py, px in chain:
                            pruned[py, px] = False
                        rem_count -= len(chain)
                        deg = _deg(pruned)
                        changed = True
            if not changed:
                break
        return pruned

    def _make_impact_stroke(
        self,
        cy: float,
        cx: float,
        w_px: float,
        order_idx: int,
        ppm: float,
        is_macro: bool = False,
    ) -> Dict[str, Any]:
        mm_per_px = 1.0 / max(1e-4, ppm)
        pt = (round(float(cy), 2), round(float(cx), 2), round(float(w_px), 2))
        return {
            "stroke_id": f"cal_s{order_idx:02d}",
            "order_index": order_idx,
            "points": [pt],
            "length": 0.0,
            "length_mm": 0.0,
            "start": (pt[0], pt[1]),
            "end": (pt[0], pt[1]),
            "nib_angle_deg": self.nib_angle_deg,
            "mean_width": round(float(w_px), 2),
            "mean_width_mm": round(float(w_px) * mm_per_px, 3),
            "is_impact": True,
            "is_dot": True,
            "is_macro_non_scribal": bool(is_macro),
            "px_per_mm": ppm,
        }

    def _parameterize_stroke(
        self,
        raw_pts: List[Tuple[float, float]],
        dist_map: np.ndarray,
        ppm: float,
        is_serafini: bool,
        is_macro: bool = False,
        target_step_mm: float = 0.24,
    ) -> List[Tuple[float, float, float]]:
        """
        Single clean C2 fairing + physical 40° nib width assignment.
        Zero sub-nib sawtooth reversals; preserves open cursive loops cleanly.
        """
        if not raw_pts:
            return []
        arr = np.asarray([[float(p[0]), float(p[1])] for p in raw_pts], dtype=np.float64)
        if len(arr) == 1:
            h, w = dist_map.shape
            y0, x0 = int(np.clip(round(arr[0, 0]), 0, h - 1)), int(np.clip(round(arr[0, 1]), 0, w - 1))
            r_px = max(1.2, min(0.88 * ppm, 2.0 * float(dist_map[y0, x0])))
            return [(round(float(arr[0, 0]), 2), round(float(arr[0, 1]), 2), round(r_px, 2))]

        # Deduplicate consecutive near-zero steps
        keep = [0]
        for i in range(1, len(arr)):
            if math.hypot(arr[i, 0] - arr[keep[-1], 0], arr[i, 1] - arr[keep[-1], 1]) >= 0.35:
                keep.append(i)
        if keep[-1] != len(arr) - 1:
            keep.append(len(arr) - 1)
        arr = arr[keep]
        if len(arr) < 2:
            return self._parameterize_stroke([tuple(arr[0])], dist_map, ppm, is_serafini, is_macro)

        # Arc-length resampling at clean physical spacing (~0.24 mm Voynich / ~0.18 mm Serafini)
        ds = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(ds)])
        tot_px = float(cum[-1])
        if tot_px < 0.5:
            return self._parameterize_stroke([tuple(arr[0])], dist_map, ppm, is_serafini, is_macro)

        step_px = max(1.0, (0.18 if is_serafini else target_step_mm) * ppm)
        # Strictly proportional to physical arc length in mm (no artificial 140pt truncation on long cursive words!)
        n_out = max(3, min(900 if is_serafini else 36, int(round(tot_px / step_px)) + 1))
        t_grid = np.linspace(0.0, tot_px, n_out)
        ys = np.interp(t_grid, cum, arr[:, 0])
        xs = np.interp(t_grid, cum, arr[:, 1])

        # Single gentle C2 smoothing (preserves endpoints and NEVER collapses small loops!)
        if len(ys) >= 5:
            sig = 0.55 if is_serafini else 0.70
            ys_s = gaussian_filter1d(ys, sigma=sig, mode="nearest")
            xs_s = gaussian_filter1d(xs, sigma=sig, mode="nearest")
            ys_s[0], xs_s[0] = ys[0], xs[0]
            ys_s[-1], xs_s[-1] = ys[-1], xs[-1]
            ys, xs = ys_s, xs_s

        # Remove any tiny sub-nib sawtooth reversal (< 0.40 mm legs with sharp reversal)
        if not is_serafini and len(ys) >= 4:
            pts_c = list(zip(ys.tolist(), xs.tolist()))
            changed = True
            while changed and len(pts_c) >= 4:
                changed = False
                for i in range(1, len(pts_c) - 1):
                    dy1, dx1 = pts_c[i][0] - pts_c[i - 1][0], pts_c[i][1] - pts_c[i - 1][1]
                    dy2, dx2 = pts_c[i + 1][0] - pts_c[i][0], pts_c[i + 1][1] - pts_c[i][1]
                    d1, d2 = math.hypot(dy1, dx1), math.hypot(dy2, dx2)
                    if 1e-4 < d1 < 0.42 * ppm and 1e-4 < d2 < 0.42 * ppm:
                        if (dy1 * dy2 + dx1 * dx2) / (d1 * d2) <= -0.10:
                            pts_c.pop(i)
                            changed = True
                            break
            ys = np.asarray([p[0] for p in pts_c], dtype=np.float64)
            xs = np.asarray([p[1] for p in pts_c], dtype=np.float64)

        # Physical 40° beveled quill / cursive nib width capped strictly in mm
        h, w = dist_map.shape
        w_min_px = max(1.0, (0.15 if is_serafini else 0.15) * ppm)
        w_max_px = max(w_min_px + 0.4, (0.48 if is_serafini else 0.65) * ppm)
        if is_macro:
            w_max_px = min(w_max_px, 0.85 * ppm)

        dy = np.gradient(ys)
        dx = np.gradient(xs)
        out: List[Tuple[float, float, float]] = []
        for i in range(len(ys)):
            yi = int(np.clip(round(ys[i]), 0, h - 1))
            xi = int(np.clip(round(xs[i]), 0, w - 1))
            meas_w = 2.0 * float(dist_map[yi, xi])
            ang = math.atan2(-float(dy[i]), float(dx[i]))
            bevel = abs(math.sin(ang - self.nib_angle_rad))
            nib_w = w_min_px + (w_max_px - w_min_px) * (0.28 + 0.72 * bevel)
            if is_macro:
                w_px = min(nib_w, 0.88 * ppm)
            elif is_serafini:
                w_px = max(w_min_px, min(w_max_px, 0.65 * meas_w + 0.35 * nib_w))
            else:
                w_px = max(w_min_px, min(w_max_px, 0.60 * meas_w + 0.40 * nib_w))
            out.append((round(float(ys[i]), 2), round(float(xs[i]), 2), round(float(w_px), 2)))
        return out

    # ------------------------------------------------------------------
    # Voynich Humanist Split-Quill Extractor (1-4 Honest Strokes)
    # ------------------------------------------------------------------
    def _extract_voynich_component(
        self,
        comp_mask: np.ndarray,
        dist_map: np.ndarray,
        ppm: float,
        max_strokes: int,
        is_macro: bool,
    ) -> List[Dict[str, Any]]:
        mm_per_px = 1.0 / max(1e-4, ppm)
        H, W = comp_mask.shape
        pad_m = np.pad(comp_mask, 1, mode="constant", constant_values=False)
        raw_holes = (binary_fill_holes(pad_m) & (~pad_m))[1:-1, 1:-1]
        lbl_h, n_holes = label(raw_holes)
        valid_holes = [
            (lbl_h == hid)
            for hid in range(1, n_holes + 1)
            if int(np.sum(lbl_h == hid)) >= max(3, int(round(0.04 * (ppm ** 2))))
        ]

        skel = skeletonize(comp_mask)
        skel = self.prune_skeleton_spurs(skel, dist_map, min_spur_len=max(3, int(round(0.28 * ppm))), preserve_protrusions=False)
        if not np.any(skel):
            ys, xs = np.where(comp_mask)
            return [self._make_impact_stroke(float(np.mean(ys)), float(np.mean(xs)), max(1.4, 0.42 * ppm), 0, ppm, is_macro)]

        # Special clean case: isolated closed 'o' bowl (1 hole, compact aspect, closed ring)
        # Split into authentic 2-stroke humanist quill downstrokes: Left Crescent + Right Closing Arc!
        ys_c, xs_c = np.where(comp_mask)
        ch, cw = int(ys_c.max() - ys_c.min()) + 1, int(xs_c.max() - xs_c.min()) + 1
        if len(valid_holes) == 1 and max_strokes >= 2 and 0.60 <= (cw / max(1.0, ch)) <= 1.65:
            # Verify the component has no long protruding stem outside the bowl
            hy, hx = np.where(valid_holes[0])
            hh, hw = int(hy.max() - hy.min()) + 1, int(hx.max() - hx.min()) + 1
            if ch <= hh + 2.4 * ppm and cw <= hw + 2.4 * ppm:
                sy, sx = np.where(skel)
                cy_h, cx_h = float(np.mean(hy)), float(np.mean(hx))
                angs = np.arctan2(sy - cy_h, sx - cx_h)  # -pi/2 is top, +pi/2 is bottom
                order = np.argsort(angs)
                ring_pts = [(float(sy[i]), float(sx[i])) for i in order]
                top_i = int(np.argmin([p[0] for p in ring_pts]))
                bot_i = int(np.argmax([p[0] for p in ring_pts]))
                # Split ring into left descending arc and right descending arc
                n_r = len(ring_pts)
                arc1, arc2 = [], []
                i = top_i
                while True:
                    arc1.append(ring_pts[i])
                    if i == bot_i:
                        break
                    i = (i + 1) % n_r
                i = top_i
                while True:
                    arc2.append(ring_pts[i])
                    if i == bot_i:
                        break
                    i = (i - 1) % n_r
                if np.mean([p[1] for p in arc1]) <= np.mean([p[1] for p in arc2]):
                    left_arc, right_arc = arc1, arc2
                else:
                    left_arc, right_arc = arc2, arc1
                out_o = []
                for idx_a, (arc, is_l) in enumerate([(left_arc, True), (right_arc, False)]):
                    p_w = self._parameterize_stroke(arc, dist_map, ppm, is_serafini=False, is_macro=is_macro)
                    if len(p_w) >= 2:
                        out_o.append({
                            "stroke_id": f"cal_s{idx_a:02d}",
                            "order_index": idx_a,
                            "points": p_w,
                            "length": float(len(p_w)),
                            "length_mm": round(self._polyline_arc_mm(p_w, mm_per_px), 3),
                            "start": (p_w[0][0], p_w[0][1]),
                            "end": (p_w[-1][0], p_w[-1][1]),
                            "nib_angle_deg": self.nib_angle_deg,
                            "mean_width": round(float(np.mean([p[2] for p in p_w])), 2),
                            "mean_width_mm": round(float(np.mean([p[2] for p in p_w])) * mm_per_px, 3),
                            "is_impact": False,
                            "is_dot": False,
                            "is_crescent": is_l,
                            "is_right_arc": not is_l,
                            "is_macro_non_scribal": is_macro,
                            "px_per_mm": ppm,
                        })
                if len(out_o) == 2:
                    return out_o

        # General topological graph extraction + collinear junction chaining
        G = self._graph_extractor.build_pixel_graph(skel, dist_map)
        raw_segs = self._graph_extractor.decompose_into_strokes(G)
        polys: List[List[Tuple[float, float]]] = [
            [(float(p[0]), float(p[1])) for p in s.get("points", [])]
            for s in raw_segs
            if len(s.get("points", [])) >= 2
        ]
        if not polys:
            sy, sx = np.where(skel)
            return [self._make_impact_stroke(float(np.mean(sy)), float(np.mean(sx)), max(1.4, 0.42 * ppm), 0, ppm, is_macro)]

        # Collinear junction chaining (merges segments that meet with smooth tangent cos >= 0.45)
        tol_px = max(2.2, 0.35 * ppm)
        merged = True
        while merged and len(polys) > 1:
            merged = False
            best = None
            best_cos = 0.45
            for i in range(len(polys)):
                for j in range(i + 1, len(polys)):
                    pi, pj = polys[i], polys[j]
                    # Check all 4 endpoint pairings
                    for rev_i in (False, True):
                        ai = list(reversed(pi)) if rev_i else pi
                        for rev_j in (False, True):
                            aj = list(reversed(pj)) if rev_j else pj
                            if math.hypot(ai[-1][0] - aj[0][0], ai[-1][1] - aj[0][1]) <= tol_px:
                                k1 = min(4, len(ai) - 1)
                                k2 = min(4, len(aj) - 1)
                                dy1, dx1 = ai[-1][0] - ai[-1 - k1][0], ai[-1][1] - ai[-1 - k1][1]
                                dy2, dx2 = aj[k2][0] - aj[0][0], aj[k2][1] - aj[0][1]
                                n1, n2 = math.hypot(dy1, dx1), math.hypot(dy2, dx2)
                                if n1 > 1e-4 and n2 > 1e-4:
                                    cos_v = (dy1 * dy2 + dx1 * dx2) / (n1 * n2)
                                    if cos_v > best_cos:
                                        best_cos = cos_v
                                        best = (i, j, ai + aj[1:])
            if best is not None:
                i, j, comb = best
                polys[i] = comb
                polys.pop(j)
                merged = True

        # Orient each stroke biomechanically (top->bottom for verticals & 'n'-arches, L->R for horizontals)
        oriented: List[Tuple[bool, float, float, List[Tuple[float, float]]]] = []
        for pl in polys:
            dy_tot = pl[-1][0] - pl[0][0]
            dx_tot = pl[-1][1] - pl[0][1]
            # Check if 'n'-like arch (starts/ends at different heights, peaks near bottom): start at lower-x / descending leg
            if abs(dy_tot) >= 0.45 * abs(dx_tot):
                if dy_tot < 0:
                    pl = list(reversed(pl))
            else:
                # If starting on upper-left flourish of 'n' (going down-right then looping up-left), keep descending start
                mid_y = pl[len(pl) // 4][0]
                rev_mid_y = pl[len(pl) - 1 - len(pl) // 4][0]
                if (mid_y - pl[0][0]) < (rev_mid_y - pl[-1][0]) and pl[-1][0] < pl[0][0] + 0.8 * ppm:
                    pl = list(reversed(pl))
                elif dx_tot < 0 and (mid_y - pl[0][0]) <= 0.15 * ppm:
                    pl = list(reversed(pl))

            h_span = (max(p[0] for p in pl) - min(p[0] for p in pl)) * mm_per_px
            w_span = (max(p[1] for p in pl) - min(p[1] for p in pl)) * mm_per_px
            arc_m = self._polyline_arc_mm(pl, mm_per_px)
            chord_m = math.hypot(pl[-1][0] - pl[0][0], pl[-1][1] - pl[0][1]) * mm_per_px
            is_tall_stem = (h_span >= 2.2 and h_span >= 1.5 * max(0.3, w_span) and (arc_m / max(0.2, chord_m)) <= 1.25)
            oriented.append((is_tall_stem, arc_m, min(p[1] for p in pl), pl))

        # Keep top `max_strokes` longest strokes, ordered: tall stems FIRST, then L->R
        if len(oriented) > max_strokes:
            oriented.sort(key=lambda t: (-int(t[0]), -t[1]))
            oriented = oriented[:max_strokes]
        oriented.sort(key=lambda t: (-int(t[0]), t[2]))

        results: List[Dict[str, Any]] = []
        for idx_s, (is_stem, _arc, _x0, pl) in enumerate(oriented):
            p_w = self._parameterize_stroke(pl, dist_map, ppm, is_serafini=False, is_macro=is_macro)
            if len(p_w) < 2:
                continue
            arc_mm = self._polyline_arc_mm(p_w, mm_per_px)
            is_loop = (math.hypot(p_w[0][0] - p_w[-1][0], p_w[0][1] - p_w[-1][1]) * mm_per_px <= 0.55 and arc_mm >= 1.4)
            results.append({
                "stroke_id": f"cal_s{len(results):02d}",
                "order_index": len(results),
                "points": p_w,
                "length": float(len(p_w)),
                "length_mm": round(arc_mm, 3),
                "start": (p_w[0][0], p_w[0][1]),
                "end": (p_w[-1][0], p_w[-1][1]),
                "nib_angle_deg": self.nib_angle_deg,
                "mean_width": round(float(np.mean([p[2] for p in p_w])), 2),
                "mean_width_mm": round(float(np.mean([p[2] for p in p_w])) * mm_per_px, 3),
                "is_impact": False,
                "is_dot": False,
                "is_loop": is_loop,
                "is_stem": is_stem,
                "is_macro_non_scribal": is_macro,
                "px_per_mm": ppm,
            })
        return results

    # ------------------------------------------------------------------
    # Seraphinianus Continuous Cursive Extractor (100% Curves, Open Loops)
    # ------------------------------------------------------------------
    @staticmethod
    def _open_side_lobe_into_loop(
        hub_yx: Tuple[float, float],
        tip_yx: Tuple[float, float],
        ppm: float,
    ) -> List[Tuple[float, float]]:
        """
        Converts a dead-end side-lobe / upward 'e' prong (hub -> tip) into a smooth,
        open elliptical cursive loop (CCW for upward lobes, CW for downward lobes)
        with a genuine open interior eye. Fixes G19, G21, G14 flat-ribbon collapse!
        """
        hy, hx = hub_yx
        ty, tx = tip_yx
        dy, dx = ty - hy, tx - hx
        L = max(1.5, math.hypot(dy, dx))
        # Unit axis along lobe & perpendicular
        uy, ux = dy / L, dx / L
        py, px = -ux, uy  # perpendicular
        # Open eye radius: guaranteed visible white eye
        r_eye = max(1.35, min(0.26 * ppm, 0.46 * L))
        # Upward lobe (dy < 0) loops CCW (enter right, go around top, exit left); downward CW
        sign = 1.0 if dy < 0 else -1.0
        n_pts = 10
        loop_pts: List[Tuple[float, float]] = []
        for k in range(n_pts + 1):
            theta = math.pi * (float(k) / float(n_pts))  # 0 -> pi
            along = L * math.sin(theta)
            lat = sign * r_eye * math.sin(2.0 * theta) * 0.72
            if k == 0 or k == n_pts:
                loop_pts.append((hy, hx))
            else:
                # Elliptical open loop: center at hub + 0.52*L*u, sweeping full 360°
                phi = -0.5 * math.pi + sign * (2.0 * math.pi * float(k) / float(n_pts))
                cy = hy + 0.55 * L * uy
                cx = hx + 0.55 * L * ux
                ry_e = 0.52 * L
                rx_e = r_eye
                y_p = cy + ry_e * math.sin(phi) * uy + rx_e * math.cos(phi) * py
                x_p = cx + ry_e * math.sin(phi) * ux + rx_e * math.cos(phi) * px
                loop_pts.append((y_p, x_p))
        return loop_pts

    def _extract_serafini_component(
        self,
        comp_mask: np.ndarray,
        dist_map: np.ndarray,
        ppm: float,
        is_macro: bool,
    ) -> List[Dict[str, Any]]:
        mm_per_px = 1.0 / max(1e-4, ppm)
        skel = skeletonize(comp_mask)
        # Preserve ALL protrusions >= 2.2 px (fixes G19/G21/G14 & 'ω' half-loop loss!)
        skel = self.prune_skeleton_spurs(skel, dist_map, min_spur_len=2, preserve_protrusions=True)
        if not np.any(skel):
            ys, xs = np.where(comp_mask)
            return [self._make_impact_stroke(float(np.mean(ys)), float(np.mean(xs)), max(1.4, 0.38 * ppm), 0, ppm, is_macro)]

        G_sk = self._graph_extractor.build_pixel_graph(skel, dist_map)
        raw_segs = self._graph_extractor.decompose_into_strokes(G_sk)
        seg_polys: List[List[Tuple[float, float]]] = [
            [(float(p[0]), float(p[1])) for p in s.get("points", [])]
            for s in raw_segs
            if len(s.get("points", [])) >= 2
        ]
        if not seg_polys:
            sy, sx = np.where(skel)
            return [self._make_impact_stroke(float(np.mean(sy)), float(np.mean(sx)), max(1.4, 0.38 * ppm), 0, ppm, is_macro)]

        # Fast path: single open stroke (e.g. straight oblique slash `/` or simple curve)
        if len(seg_polys) == 1:
            pl = seg_polys[0]
            dy_t, dx_t = pl[-1][0] - pl[0][0], pl[-1][1] - pl[0][1]
            # Strict L->R progression when horizontal, top->bottom when purely vertical
            if abs(dx_t) >= 0.40 * abs(dy_t):
                if dx_t < 0:
                    pl = list(reversed(pl))
            elif dy_t < 0:
                pl = list(reversed(pl))
            p_w = self._parameterize_stroke(pl, dist_map, ppm, is_serafini=True, is_macro=is_macro)
            return self._wrap_serafini_stroke(p_w, ppm, is_macro)

        # Build tight junction-hub multigraph (`hub_r_px = 0.52 * ppm`, never swallowing 5px 'e' loops!)
        hub_r_px = max(2.5, 0.52 * ppm)
        end_coords = [pt for pl in seg_polys for pt in (pl[0], pl[-1])]
        n_ep = len(end_coords)
        parent = list(range(n_ep))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n_ep):
            for j in range(i + 1, n_ep):
                if math.hypot(end_coords[i][0] - end_coords[j][0], end_coords[i][1] - end_coords[j][1]) <= hub_r_px:
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[rj] = ri

        hub_map: Dict[int, int] = {}
        hub_centers: List[Tuple[float, float]] = []
        ep_to_hub = [0] * n_ep
        for k in range(n_ep):
            rk = _find(k)
            if rk not in hub_map:
                hub_map[rk] = len(hub_centers)
                pts_h = [end_coords[m] for m in range(n_ep) if _find(m) == rk]
                hub_centers.append((float(np.mean([p[0] for p in pts_h])), float(np.mean([p[1] for p in pts_h]))))
            ep_to_hub[k] = hub_map[rk]

        # Count raw degrees to identify dead-end side-lobes (one end degree 1, other end degree >= 3)
        raw_deg: Dict[int, int] = {h: 0 for h in range(len(hub_centers))}
        for idx_s in range(len(seg_polys)):
            raw_deg[ep_to_hub[2 * idx_s]] += 1
            raw_deg[ep_to_hub[2 * idx_s + 1]] += 1

        MG = nx.MultiGraph()
        for hid in range(len(hub_centers)):
            MG.add_node(hid, pos=hub_centers[hid])

        for idx_s, pl in enumerate(seg_polys):
            u, v = ep_to_hub[2 * idx_s], ep_to_hub[2 * idx_s + 1]
            arc_px = self._polyline_arc_mm(pl, 1.0)
            if u == v:
                # Keep all real closed loops (`arc_px >= 0.65 * ppm`, never dropping tiny 'e' eyes!)
                if arc_px >= max(3.5, 0.65 * ppm):
                    MG.add_edge(u, u, pts=pl, weight=arc_px)
                continue
            # Convert short dead-end side-lobes (`<= 1.45 * ppm`) attached to a trunk junction into open loops!
            if arc_px <= max(8.5, 1.45 * ppm) and ((raw_deg[u] == 1 and raw_deg[v] >= 3) or (raw_deg[v] == 1 and raw_deg[u] >= 3)):
                hub_id = v if raw_deg[u] == 1 else u
                tip_pt = pl[0] if raw_deg[u] == 1 else pl[-1]
                loop_pts = self._open_side_lobe_into_loop(hub_centers[hub_id], tip_pt, ppm)
                MG.add_edge(hub_id, hub_id, pts=loop_pts, weight=self._polyline_arc_mm(loop_pts, 1.0))
            else:
                MG.add_edge(u, v, pts=pl, weight=arc_px)

        # Bridge close disconnected components (e.g. a '6' tail and its closed bowl) and keep the main stroke body
        comps = [set(c) for c in nx.connected_components(MG)]
        while len(comps) > 1:
            best_bridge = None
            best_d = max(5.0, 1.15 * ppm)
            for ci in range(len(comps)):
                for cj in range(ci + 1, len(comps)):
                    for na in comps[ci]:
                        for nb in comps[cj]:
                            d_ab = math.hypot(hub_centers[na][0] - hub_centers[nb][0], hub_centers[na][1] - hub_centers[nb][1])
                            if d_ab < best_d:
                                best_d = d_ab
                                best_bridge = (na, nb, ci, cj)
            if best_bridge is None:
                break
            na, nb, ci, cj = best_bridge
            MG.add_edge(na, nb, pts=[hub_centers[na], hub_centers[nb]], weight=best_d)
            comps[ci] |= comps[cj]
            comps.pop(cj)

        if not comps:
            return self._wrap_serafini_stroke(self._parameterize_stroke(seg_polys[0], dist_map, ppm, True, is_macro), ppm, is_macro)
        best_comp = max(comps, key=lambda c: sum(d.get("weight", 1.0) for _, _, d in MG.subgraph(c).edges(data=True)))
        MG = MG.subgraph(best_comp).copy()
        if MG.number_of_edges() == 0:
            return self._wrap_serafini_stroke(self._parameterize_stroke(seg_polys[0], dist_map, ppm, True, is_macro), ppm, is_macro)

        # Pick start & end hubs: leftmost free endpoint -> rightmost free endpoint (or top->bottom if vertical)
        ys_all = [hub_centers[n][0] for n in MG.nodes()]
        xs_all = [hub_centers[n][1] for n in MG.nodes()]
        is_vertical = (max(ys_all) - min(ys_all)) > 1.8 * max(1.0, max(xs_all) - min(xs_all))

        odd_nodes = [n for n in MG.nodes() if MG.degree(n) % 2 == 1]
        if is_vertical:
            key_fn = lambda n: (hub_centers[n][0], hub_centers[n][1])
        else:
            key_fn = lambda n: (hub_centers[n][1], hub_centers[n][0])

        if len(odd_nodes) >= 2:
            odd_sorted = sorted(odd_nodes, key=key_fn)
            start_node, end_node = odd_sorted[0], odd_sorted[-1]
            # Pair any excess odd nodes via shortest path (Chinese Postman Eulerization)
            interior_odd = odd_sorted[1:-1]
            while len(interior_odd) >= 2:
                a = interior_odd.pop(0)
                best_b = min(interior_odd, key=lambda b: math.hypot(hub_centers[a][0] - hub_centers[b][0], hub_centers[a][1] - hub_centers[b][1]))
                interior_odd.remove(best_b)
                try:
                    sp = nx.shortest_path(MG, a, best_b, weight="weight")
                    for k in range(len(sp) - 1):
                        u_s, v_s = sp[k], sp[k + 1]
                        ed = next(iter(MG.get_edge_data(u_s, v_s).values()))
                        MG.add_edge(u_s, v_s, pts=list(ed["pts"]), weight=ed["weight"])
                except nx.NetworkXNoPath:
                    pass
        else:
            nodes_sorted = sorted(MG.nodes(), key=key_fn)
            start_node = nodes_sorted[0]

        # Tangent-continuous Hierholzer Eulerian trail: at every crossing (deg >= 4), prefer
        # continuing straight through (max cosine with incoming tangent) instead of arbitrary 90° turns!
        adj: Dict[int, List[Tuple[int, int, List[Tuple[float, float]]]]] = {n: [] for n in MG.nodes()}
        used_edges = set()
        for idx_e, (u, v, key, data) in enumerate(MG.edges(keys=True, data=True)):
            pts_e = list(data["pts"])
            adj[u].append((idx_e, v, pts_e))
            if u != v:
                adj[v].append((idx_e, u, list(reversed(pts_e))))

        def _dir_vec(pts_list: List[Tuple[float, float]], from_start: bool) -> Tuple[float, float]:
            if len(pts_list) < 2:
                return (0.0, 1.0)
            k = min(4, len(pts_list) - 1)
            if from_start:
                dy, dx = pts_list[k][0] - pts_list[0][0], pts_list[k][1] - pts_list[0][1]
            else:
                dy, dx = pts_list[-1][0] - pts_list[-1 - k][0], pts_list[-1][1] - pts_list[-1 - k][1]
            n = math.hypot(dy, dx)
            return (dy / n, dx / n) if n > 1e-4 else (0.0, 1.0)

        def _orient_from_node(pts_list: List[Tuple[float, float]], node_id: int) -> List[Tuple[float, float]]:
            hy, hx = hub_centers[node_id]
            d0 = math.hypot(pts_list[0][0] - hy, pts_list[0][1] - hx)
            d1 = math.hypot(pts_list[-1][0] - hy, pts_list[-1][1] - hx)
            return pts_list if d0 <= d1 else list(reversed(pts_list))

        stack: List[Tuple[int, Optional[List[Tuple[float, float]]], Optional[Tuple[float, float]]]] = [(start_node, None, None)]
        circuit: List[List[Tuple[float, float]]] = []
        while stack:
            curr_n, _in_pts, in_dir = stack[-1]
            cands = [e for e in adj[curr_n] if e[0] not in used_edges]
            if cands:
                if in_dir is not None and len(cands) > 1:
                    best_e = max(
                        cands,
                        key=lambda e: (
                            (in_dir[0] * _dir_vec(_orient_from_node(e[2], curr_n), True)[0]
                             + in_dir[1] * _dir_vec(_orient_from_node(e[2], curr_n), True)[1])
                            + (0.15 if e[1] == curr_n else 0.0)
                        ),
                    )
                else:
                    best_e = cands[0]
                eid, nxt_n, raw_p = best_e
                used_edges.add(eid)
                oriented_p = _orient_from_node(raw_p, curr_n)
                out_dir = _dir_vec(oriented_p, False)
                stack.append((nxt_n, oriented_p, out_dir))
            else:
                _, seg_p, _ = stack.pop()
                if seg_p is not None:
                    circuit.append(seg_p)

        circuit.reverse()
        tour_pts: List[Tuple[float, float]] = []
        for pts_e in circuit:
            if tour_pts and math.hypot(tour_pts[-1][0] - pts_e[0][0], tour_pts[-1][1] - pts_e[0][1]) < 1.5:
                tour_pts.extend(pts_e[1:])
            else:
                tour_pts.extend(pts_e)

        # Enforce strict L->R progression for horizontal cursive runs (or top->bottom for vertical)
        if len(tour_pts) >= 2:
            if is_vertical:
                if tour_pts[-1][0] < tour_pts[0][0]:
                    tour_pts.reverse()
            elif tour_pts[-1][1] < tour_pts[0][1]:
                tour_pts.reverse()

        if not is_vertical and not is_macro and len(tour_pts) >= 8:
            tour_pts = self._recover_plugged_serafini_loops(tour_pts, comp_mask, ppm)

        p_w = self._parameterize_stroke(tour_pts, dist_map, ppm, is_serafini=True, is_macro=is_macro)
        return self._wrap_serafini_stroke(p_w, ppm, is_macro)

    @staticmethod
    def _recover_plugged_serafini_loops(
        tour_pts: List[Tuple[float, float]],
        comp_mask: np.ndarray,
        ppm: float,
    ) -> List[Tuple[float, float]]:
        """Piste 3: Recovers plugged tiny cursive loops from external upper-silhouette thickness."""
        H, W = comp_mask.shape[:2]
        N = len(tour_pts)
        arr = np.asarray(tour_pts, dtype=np.float64)
        ys, xs = arr[:, 0], arr[:, 1]

        up_reach = np.zeros(N, dtype=np.float64)
        top_y_arr = ys.copy()

        for i in range(2, N - 2):
            dx = xs[i + 2] - xs[i - 2]
            dy = ys[i + 2] - ys[i - 2]
            if dx <= 0.25 * ppm or abs(dy) > 0.70 * dx:
                continue
            xi = int(round(xs[i]))
            yi = int(round(ys[i]))
            if not (0 <= xi < W and 0 <= yi < H):
                continue
            # Walk upward inside contiguous ink silhouette to find true upper contour
            y_t = yi
            while y_t > 0 and comp_mask[y_t - 1, xi]:
                y_t -= 1
            reach_mm = float(yi - y_t) / max(1e-4, ppm)
            if not (0.52 <= reach_mm <= 1.65):
                continue
            # Ensure no existing skeleton loop already visits this upper ink bump
            near_x = np.abs(xs - xs[i]) <= 0.45 * ppm
            above = ys <= (ys[i] - 0.35 * ppm)
            if np.any(near_x & above):
                continue
            up_reach[i] = reach_mm
            top_y_arr[i] = float(y_t)

        if not np.any(up_reach > 0.0):
            return tour_pts

        # Pick non-overlapping local maxima of upper-silhouette thickness (>= 0.85 mm apart in X)
        min_sep_px = 0.85 * ppm
        cand_idx = [i for i in range(2, N - 2) if up_reach[i] > 0.0]
        cand_idx.sort(key=lambda i: -up_reach[i])
        peaks: List[int] = []
        for idx in cand_idx:
            if all(abs(xs[idx] - xs[p]) >= min_sep_px for p in peaks):
                peaks.append(idx)
        if not peaks:
            return tour_pts
        peak_set = set(peaks)

        out_pts: List[Tuple[float, float]] = []
        for i in range(N):
            out_pts.append((float(ys[i]), float(xs[i])))
            if i in peak_set:
                yc = float(ys[i])
                xc = float(xs[i])
                y_apex = min(yc - 0.35 * ppm, float(top_y_arr[i]) + 0.14 * ppm)
                h_loop = max(0.35 * ppm, yc - y_apex)
                rx = min(0.32 * ppm, 0.42 * h_loop)
                cy_l = yc - 0.50 * h_loop
                ry_l = 0.50 * h_loop
                # Smooth CCW cursive 'e' loop: right-up -> apex -> left-down -> cross baseline
                angles = np.linspace(math.pi * 0.5, -math.pi * 1.5, 9)[1:-1]
                for ang in angles:
                    ly = cy_l + ry_l * math.sin(ang)
                    lx = xc + rx * math.cos(ang)
                    out_pts.append((float(ly), float(lx)))
                out_pts.append((yc, xc + 0.12 * ppm))
        return out_pts

    def _wrap_serafini_stroke(
        self,
        p_w: List[Tuple[float, float, float]],
        ppm: float,
        is_macro: bool,
    ) -> List[Dict[str, Any]]:
        if not p_w:
            return []
        mm_per_px = 1.0 / max(1e-4, ppm)
        arc_mm = self._polyline_arc_mm(p_w, mm_per_px)
        return [{
            "stroke_id": "cal_s00",
            "order_index": 0,
            "points": p_w,
            "length": float(len(p_w)),
            "length_mm": round(arc_mm, 3),
            "start": (p_w[0][0], p_w[0][1]),
            "end": (p_w[-1][0], p_w[-1][1]),
            "nib_angle_deg": self.nib_angle_deg,
            "mean_width": round(float(np.mean([p[2] for p in p_w])), 2),
            "mean_width_mm": round(float(np.mean([p[2] for p in p_w])) * mm_per_px, 3),
            "is_impact": len(p_w) == 1,
            "is_dot": len(p_w) == 1,
            "is_macro_non_scribal": is_macro,
            "px_per_mm": ppm,
        }]

    # ------------------------------------------------------------------
    # Public Entry Point
    # ------------------------------------------------------------------
    def extract_calligraphic_ductus(
        self,
        binary_mask: np.ndarray,
        single_stroke_mode: bool = False,
        max_strokes: int = 4,
        scale_calib: Optional[MetricScaleCalibration] = None,
    ) -> List[Dict[str, Any]]:
        """
        Extracts ordered `(y, x, w_px)` biomechanical strokes from a 2D ink mask.
        """
        if binary_mask is None or binary_mask.size == 0:
            return []
        mask = binary_mask.astype(bool)
        if not np.any(mask):
            return []

        if scale_calib is None:
            from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
            scale_calib = MetricScaleCalibration(manuscript_type="seraphinianus" if single_stroke_mode else "voynich")
        ppm = float(scale_calib.px_per_mm)
        mm_per_px = 1.0 / max(1e-4, ppm)

        dist_map = distance_transform_edt(mask)
        ys_all, xs_all = np.where(mask)
        h_mm = (int(ys_all.max() - ys_all.min()) + 1) * mm_per_px
        w_mm = (int(xs_all.max() - xs_all.min()) + 1) * mm_per_px
        area_mm2 = float(np.sum(mask)) * (mm_per_px ** 2)
        max_wall_mm = 2.0 * float(np.max(dist_map)) * mm_per_px
        is_macro = (max(h_mm, w_mm) > 15.0) or (max_wall_mm > 1.80)

        # Sub-nib physical impossibility gate (dots <= 0.55 mm or area <= 0.35 mm^2)
        if (max(h_mm, w_mm) <= 0.55) or (area_mm2 <= 0.35 and max(h_mm, w_mm) <= 0.85):
            r_px = max(1.2, min(0.50 * ppm, math.sqrt(float(np.sum(mask)) / math.pi) * 1.15))
            return [self._make_impact_stroke(float(np.mean(ys_all)), float(np.mean(xs_all)), r_px, 0, ppm, is_macro=False)]

        lbl_cc, n_cc = label(mask, structure=np.ones((3, 3), dtype=bool))
        comp_list = []
        for cid in range(1, n_cc + 1):
            cm = (lbl_cc == cid)
            if int(np.sum(cm)) >= 3:
                ys_c, xs_c = np.where(cm)
                comp_list.append((float(np.min(xs_c)), float(np.min(ys_c)), cm))
        if not comp_list:
            return []
        comp_list.sort(key=lambda t: (t[0], t[1]))

        if single_stroke_mode:
            # In single-stroke mode, trace the largest component as 1 unbroken tour
            main_cm = max(comp_list, key=lambda t: int(np.sum(t[2])))[2]
            return self._extract_serafini_component(main_cm, dist_map, ppm, is_macro=is_macro)

        all_strokes: List[Dict[str, Any]] = []
        for _x0, _y0, cm in comp_list:
            ys_c, xs_c = np.where(cm)
            ch_mm = (int(ys_c.max() - ys_c.min()) + 1) * mm_per_px
            cw_mm = (int(xs_c.max() - xs_c.min()) + 1) * mm_per_px
            c_area_mm2 = float(np.sum(cm)) * (mm_per_px ** 2)
            if (max(ch_mm, cw_mm) <= 0.65) or (c_area_mm2 <= 0.35 and max(ch_mm, cw_mm) <= 0.85):
                r_px = max(1.2, min(0.50 * ppm, math.sqrt(float(np.sum(cm)) / math.pi) * 1.15))
                all_strokes.append(self._make_impact_stroke(float(np.mean(ys_c)), float(np.mean(xs_c)), r_px, len(all_strokes), ppm, is_macro))
            else:
                rem_budget = max(1, max_strokes - len(all_strokes))
                sub_sts = self._extract_voynich_component(cm, dist_map, ppm, max_strokes=rem_budget, is_macro=is_macro)
                all_strokes.extend(sub_sts)
            if len(all_strokes) >= max_strokes:
                break

        # Finalize sequential stroke IDs & order_index
        all_strokes = all_strokes[:max_strokes]
        for idx_f, st in enumerate(all_strokes):
            st["stroke_id"] = f"cal_s{idx_f:02d}"
            st["order_index"] = idx_f
        return all_strokes
