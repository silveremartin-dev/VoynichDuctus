"""Closed-Loop Stage 3 Analysis-by-Synthesis Refiner (Level A + Level B).

Closes the feedback loop between the induced canonical alphabet (`G01..Gnn`)
and the observed Stage 2 word ink field:

- **Level A (Local Archetype Registration & Generative Reassignment)**:
  For each glyph, optimizes a small physical registration offset `(dx, dy)` and
  scale `(sx, sy)` of its canonical Bézier strokes against the observed Stage 2
  ink mask, and reassigns `canonical_type` only when a scale-compatible
  competitor strictly improves rendered IoU by at least `reassign_margin`.
- **Level B (Dictionary-Guided Viterbi DP Word Re-Segmentation)**:
  Runs a 1D horizontal Viterbi dynamic program across multi-glyph words to find
  the globally optimal left-to-right sequence of canonical archetypes `G01..Gnn`
  explaining the word's Stage 2 ink field. Accepted strictly monotonically when
  whole-word rendered IoU improves over Level A by at least `viterbi_margin`,
  while preserving 100% of underlying Stage 2 strokes untouched.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def rasterize_strokes_px(
    strokes_px: List[List[Tuple[float, float, float]]],
    canvas_shape: Tuple[int, int],
    is_voynich: bool = True,
) -> np.ndarray:
    """Rasterizes pixel strokes onto a binary mask using the exact 40° quill / monoline model."""
    H, W = int(canvas_shape[0]), int(canvas_shape[1])
    mask = np.zeros((H, W), dtype=np.uint8)
    if H <= 0 or W <= 0 or not strokes_px:
        return mask

    nib_rad = math.radians(40.0)
    cos_n, sin_n = math.cos(nib_rad), math.sin(nib_rad)

    for pts in strokes_px:
        if not pts:
            continue
        if len(pts) == 1:
            y, x, w = pts[0]
            rad = max(1, int(round((w or 3.0) * (0.55 if is_voynich else 0.65))))
            cv2.circle(mask, (int(round(x)), int(round(y))), rad, 1, -1)
            continue
        if not is_voynich:
            for k in range(len(pts) - 1):
                y0, x0, w0 = pts[k]
                y1, x1, w1 = pts[k + 1]
                th = max(1, int(round(min(2.35, 0.5 * ((w0 or 2.2) + (w1 or 2.2)) * 0.60))))
                cv2.line(mask, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), 1, th)
            continue
        for k in range(len(pts) - 1):
            y0, x0, w0 = pts[k]
            y1, x1, w1 = pts[k + 1]
            dy, dx = y1 - y0, x1 - x0
            seg = math.hypot(dy, dx)
            down_boost = max(-0.10, min(0.18, (dy / seg) * 0.22)) if seg > 1e-3 else 0.0
            hwA = 0.52 * max(2.6, min(10.0, (w0 or 4.8) * 1.24)) * (1.0 + down_boost)
            hwB = 0.52 * max(2.6, min(10.0, (w1 or 4.8) * 1.24)) * (1.0 + down_boost)
            hxA, hyA = hwA * cos_n, -hwA * sin_n
            hxB, hyB = hwB * cos_n, -hwB * sin_n
            quad = np.array(
                [
                    [x0 + hxA, y0 + hyA],
                    [x1 + hxB, y1 + hyB],
                    [x1 - hxB, y1 - hyB],
                    [x0 - hxA, y0 - hyA],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [quad], 1)
            cv2.line(
                mask,
                (int(round(x0)), int(round(y0))),
                (int(round(x1)), int(round(y1))),
                1,
                max(2, int(round(0.56 * (hwA + hwB)))),
            )
    return mask


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero((a > 0) & (b > 0)))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero((a > 0) | (b > 0)))
    return float(inter) / float(max(1, union))


def _render_arch_mask(
    c_strokes_mm: List[List[List[float]]],
    center_y: float,
    center_x: float,
    px_per_mm: float,
    sy: float,
    sx: float,
    canvas_shape: Tuple[int, int],
    is_voynich: bool,
) -> np.ndarray:
    strokes_px: List[List[Tuple[float, float, float]]] = []
    scale_y = px_per_mm * sy
    scale_x = px_per_mm * sx
    for sm in c_strokes_mm:
        if not sm:
            continue
        strokes_px.append(
            [
                (
                    center_y + float(p[0]) * scale_y,
                    center_x + float(p[1]) * scale_x,
                    max(1.2, float(p[2]) * px_per_mm),
                )
                for p in sm
            ]
        )
    return rasterize_strokes_px(strokes_px, canvas_shape, is_voynich=is_voynich)


def _best_shift_iou(
    tmpl: np.ndarray,
    target: np.ndarray,
    shifts: Tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3),
) -> Tuple[float, int, int]:
    """Finds integer pixel shift (dy, dx) maximizing IoU between `tmpl` and `target`."""
    H, W = target.shape
    t_bool = target > 0
    m_bool = tmpl > 0
    t_area = int(np.count_nonzero(t_bool))
    m_area = int(np.count_nonzero(m_bool))
    if t_area == 0 or m_area == 0:
        return 0.0, 0, 0

    best_iou = -1.0
    best_dy, best_dx = 0, 0
    for dy in shifts:
        y_t0 = max(0, dy)
        y_t1 = min(H, H + dy)
        y_m0 = max(0, -dy)
        y_m1 = min(H, H - dy)
        if y_t1 <= y_t0:
            continue
        for dx in shifts:
            x_t0 = max(0, dx)
            x_t1 = min(W, W + dx)
            x_m0 = max(0, -dx)
            x_m1 = min(W, W - dx)
            if x_t1 <= x_t0:
                continue
            inter = int(np.count_nonzero(t_bool[y_t0:y_t1, x_t0:x_t1] & m_bool[y_m0:y_m1, x_m0:x_m1]))
            if inter == 0:
                continue
            union = t_area + m_area - inter
            iou = float(inter) / float(max(1, union))
            if iou > best_iou:
                best_iou = iou
                best_dy = dy
                best_dx = dx
    return max(0.0, best_iou), best_dy, best_dx


class ClosedLoopStage3Refiner:
    """Level A (local registration/reassignment) + Level B (Viterbi DP word re-segmentation)."""

    def __init__(
        self,
        reassign_margin: float = 0.08,
        viterbi_margin: float = 0.03,
        max_candidates_level_a: int = 10,
        viterbi_stride_px: int = 2,
    ) -> None:
        self.reassign_margin = float(reassign_margin)
        self.viterbi_margin = float(viterbi_margin)
        self.max_candidates_level_a = int(max_candidates_level_a)
        self.viterbi_stride_px = max(1, int(viterbi_stride_px))

    def _build_arch_templates(
        self,
        alphabet: List[Dict[str, Any]],
        px_per_mm: float,
        is_voynich: bool,
    ) -> Dict[str, Dict[str, Any]]:
        """Pre-renders crisp physical-scale templates & 16x16 coarse fingerprints per archetype."""
        templates: Dict[str, Dict[str, Any]] = {}
        for entry in alphabet:
            tid = entry.get("type_id")
            c_stk = entry.get("canonical_strokes_mm") or []
            if not tid or not c_stk:
                continue
            # Tight pixel bounding box of canonical strokes at 1:1 physical scale
            ys = [float(p[0]) * px_per_mm for sm in c_stk for p in sm]
            xs = [float(p[1]) * px_per_mm for sm in c_stk for p in sm]
            if not ys:
                continue
            pad = 4
            h_px = max(4, int(math.ceil(max(ys) - min(ys))) + 2 * pad)
            w_px = max(4, int(math.ceil(max(xs) - min(xs))) + 2 * pad)
            cy = 0.5 * h_px
            cx = 0.5 * w_px
            mask = _render_arch_mask(c_stk, cy, cx, px_per_mm, 1.0, 1.0, (h_px, w_px), is_voynich)
            area = int(np.count_nonzero(mask))
            if area == 0:
                continue
            coarse16 = cv2.resize(mask.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA) > 0.15
            is_dot = bool(len(c_stk) == 1 and len(c_stk[0]) <= 1)
            templates[tid] = {
                "type_id": tid,
                "canonical_strokes_mm": c_stk,
                "mean_h_mm": max(0.6, float(entry.get("mean_height_mm", 2.0))),
                "mean_w_mm": max(0.6, float(entry.get("mean_width_mm", 1.8))),
                "mask": mask,
                "h_px": h_px,
                "w_px": w_px,
                "area": area,
                "coarse16": coarse16,
                "is_dot": is_dot,
                "frequency": int(entry.get("frequency", 1)),
            }
        return templates

    def _refine_glyph_level_a(
        self,
        g: Dict[str, Any],
        templates: Dict[str, Dict[str, Any]],
        px_per_mm: float,
        is_voynich: bool,
    ) -> Tuple[bool, float, float]:
        """Level A: optimizes (dx, dy, sx, sy) and conservatively reassigns canonical_type."""
        gb = g.get("bbox")
        tid0 = g.get("canonical_type")
        if not gb or len(gb) < 4 or not tid0 or tid0 not in templates:
            return False, 0.0, 0.0

        y0, x0, y1, x1 = [int(v) for v in gb[:4]]
        gh, gw = max(1, y1 - y0), max(1, x1 - x0)
        pad = 6
        H_loc, W_loc = gh + 2 * pad, gw + 2 * pad

        # Rasterize glyph's own Stage 2 strokes as ground-truth ink target
        st2_pts: List[List[Tuple[float, float, float]]] = []
        for s in g.get("strokes", []):
            pts = s.get("points", [])
            if pts:
                st2_pts.append([(float(p[0]) + pad, float(p[1]) + pad, float(p[2]) if len(p) > 2 else 3.0) for p in pts])
        if not st2_pts:
            return False, 0.0, 0.0
        target = rasterize_strokes_px(st2_pts, (H_loc, W_loc), is_voynich=is_voynich)
        if int(np.count_nonzero(target)) == 0:
            return False, 0.0, 0.0

        inst_h_mm = max(0.6, gh / px_per_mm)
        inst_w_mm = max(0.6, gw / px_per_mm)
        cy, cx = 0.5 * gh + pad, 0.5 * gw + pad

        # Baseline open-loop IoU at (dx=0, dy=0)
        t0 = templates[tid0]
        base_sy = float(np.clip(inst_h_mm / t0["mean_h_mm"], 0.62, 1.50))
        base_sx = float(np.clip(inst_w_mm / t0["mean_w_mm"], 0.62, 1.50))
        m0 = _render_arch_mask(t0["canonical_strokes_mm"], cy, cx, px_per_mm, base_sy, base_sx, (H_loc, W_loc), is_voynich)
        iou_open = _mask_iou(m0, target)

        # 1) Register current archetype tid0 over small (dy, dx) and scale tweak
        best_t0_iou, best_t0_dy, best_t0_dx = iou_open, 0, 0
        best_t0_sy, best_t0_sx = base_sy, base_sx
        for sm in (0.90, 1.0, 1.10):
            sy_c = float(np.clip(base_sy * sm, 0.62, 1.50))
            sx_c = float(np.clip(base_sx * sm, 0.62, 1.50))
            mc = m0 if sm == 1.0 else _render_arch_mask(
                t0["canonical_strokes_mm"], cy, cx, px_per_mm, sy_c, sx_c, (H_loc, W_loc), is_voynich
            )
            iou_c, dy_c, dx_c = _best_shift_iou(mc, target)
            if iou_c > best_t0_iou:
                best_t0_iou, best_t0_dy, best_t0_dx = iou_c, dy_c, dx_c
                best_t0_sy, best_t0_sx = sy_c, sx_c

        # 2) Pre-filter top-K scale-compatible competitor archetypes via 16x16 coarse IoU
        crop_t = target[pad : pad + gh, pad : pad + gw]
        t_coarse = cv2.resize(crop_t.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA) > 0.15
        scored_cands: List[Tuple[float, str]] = []
        for tid, tmpl in templates.items():
            if tid == tid0 or tmpl["is_dot"] != t0["is_dot"]:
                continue
            rh = tmpl["mean_h_mm"] / inst_h_mm
            rw = tmpl["mean_w_mm"] / inst_w_mm
            if not (0.52 <= rh <= 1.90 and 0.52 <= rw <= 1.90):
                continue
            inter16 = int(np.count_nonzero(t_coarse & tmpl["coarse16"]))
            if inter16 == 0:
                continue
            union16 = int(np.count_nonzero(t_coarse | tmpl["coarse16"]))
            scored_cands.append((float(inter16) / float(max(1, union16)), tid))

        scored_cands.sort(key=lambda x: -x[0])
        best_tid = tid0
        best_iou = best_t0_iou
        best_dy, best_dx = best_t0_dy, best_t0_dx
        best_sy, best_sx = best_t0_sy, best_t0_sx
        reassigned = False

        for _c_sc, tid in scored_cands[: self.max_candidates_level_a]:
            tc = templates[tid]
            sy_c = float(np.clip(inst_h_mm / tc["mean_h_mm"], 0.62, 1.50))
            sx_c = float(np.clip(inst_w_mm / tc["mean_w_mm"], 0.62, 1.50))
            mc = _render_arch_mask(tc["canonical_strokes_mm"], cy, cx, px_per_mm, sy_c, sx_c, (H_loc, W_loc), is_voynich)
            iou_c, dy_c, dx_c = _best_shift_iou(mc, target)
            if iou_c >= best_t0_iou + self.reassign_margin and iou_c > best_iou:
                best_tid = tid
                best_iou = iou_c
                best_dy, best_dx = dy_c, dx_c
                best_sy, best_sx = sy_c, sx_c
                reassigned = True

        if reassigned:
            g["canonical_type"] = best_tid
        g["stage3_dx_px"] = round(float(best_dx), 2)
        g["stage3_dy_px"] = round(float(best_dy), 2)
        g["stage3_sx"] = round(float(best_sx), 3)
        g["stage3_sy"] = round(float(best_sy), 3)
        g["stage3_iou"] = round(float(best_iou), 4)
        g["stage3_mode"] = "level_a_reassigned" if reassigned else "level_a_registered"
        return reassigned, iou_open, best_iou

    def _rasterize_word_level_a(
        self,
        w_glyphs: List[Dict[str, Any]],
        templates: Dict[str, Dict[str, Any]],
        cy0: int,
        cx0: int,
        H_loc: int,
        W_loc: int,
        px_per_mm: float,
        is_voynich: bool,
    ) -> np.ndarray:
        """Rasterizes a word's current Level-A Stage 3 glyphs onto the local word canvas."""
        mask = np.zeros((H_loc, W_loc), dtype=np.uint8)
        for g in w_glyphs:
            gb = g.get("bbox")
            tid = g.get("canonical_type")
            if not gb or tid not in templates:
                continue
            tc = templates[tid]
            gcy = 0.5 * (gb[0] + gb[2]) - cy0 + float(g.get("stage3_dy_px", 0.0))
            gcx = 0.5 * (gb[1] + gb[3]) - cx0 + float(g.get("stage3_dx_px", 0.0))
            sy = float(g.get("stage3_sy", np.clip(max(0.6, (gb[2] - gb[0]) / px_per_mm) / tc["mean_h_mm"], 0.62, 1.50)))
            sx = float(g.get("stage3_sx", np.clip(max(0.6, (gb[3] - gb[1]) / px_per_mm) / tc["mean_w_mm"], 0.62, 1.50)))
            gm = _render_arch_mask(tc["canonical_strokes_mm"], gcy, gcx, px_per_mm, sy, sx, (H_loc, W_loc), is_voynich)
            mask |= gm
        return mask

    def _refine_word_level_b_viterbi(
        self,
        word: Dict[str, Any],
        w_glyphs: List[Dict[str, Any]],
        templates: Dict[str, Dict[str, Any]],
        px_per_mm: float,
        is_voynich: bool,
    ) -> Optional[Tuple[List[Dict[str, Any]], float, float]]:
        """Level B: 1D horizontal Viterbi DP re-segmentation over the word's Stage 2 ink mask."""
        w_bbox = word.get("bbox")
        if not w_bbox or len(w_bbox) < 4 or len(w_glyphs) < 2 or len(w_glyphs) > 24:
            return None

        wy0, wx0, wy1, wx1 = [int(v) for v in w_bbox[:4]]
        pad = 6
        cy0, cx0 = max(0, wy0 - pad), max(0, wx0 - pad)
        cy1, cx1 = wy1 + pad, wx1 + pad
        H_loc, W_loc = cy1 - cy0, cx1 - cx0
        if H_loc < 6 or W_loc < 16 or W_loc > 420:
            return None

        # Collect all Stage 2 strokes in local word coordinates
        all_st2: List[Tuple[Dict[str, Any], List[Tuple[float, float, float]]]] = []
        for g in w_glyphs:
            gb = g.get("bbox", [0, 0, 0, 0])
            for s in g.get("strokes", []):
                pts = s.get("points", [])
                if pts:
                    loc = [(gb[0] + float(p[0]) - cy0, gb[1] + float(p[1]) - cx0, float(p[2]) if len(p) > 2 else 3.0) for p in pts]
                    all_st2.append((s, loc))
        if not all_st2:
            return None

        M_word = rasterize_strokes_px([loc for _, loc in all_st2], (H_loc, W_loc), is_voynich=is_voynich)
        if int(np.count_nonzero(M_word)) < 12:
            return None

        M_level_a = self._rasterize_word_level_a(w_glyphs, templates, cy0, cx0, H_loc, W_loc, px_per_mm, is_voynich)
        iou_a = _mask_iou(M_level_a, M_word)
        if iou_a >= 0.72:
            return None  # Already very high fidelity

        # Candidate templates sorted by frequency (top 36 non-dot archetypes for fast DP)
        cand_list = sorted(
            [t for t in templates.values() if not t["is_dot"] and t["w_px"] >= 5 and t["w_px"] <= W_loc],
            key=lambda t: -t["frequency"],
        )[:36]
        if not cand_list:
            return None

        stride = self.viterbi_stride_px
        n_steps = (W_loc + stride - 1) // stride + 1
        dp = np.full(n_steps, -1e12, dtype=np.float64)
        back: List[Optional[Tuple[int, Optional[str], int, int, int]]] = [None] * n_steps
        dp[0] = 0.0

        col_counts = np.sum(M_word > 0, axis=0)
        mean_area = float(np.median([t["area"] for t in cand_list]))
        mdl_cost = 0.16 * mean_area
        M_bool = M_word > 0

        for step in range(n_steps - 1):
            base_score = dp[step]
            if base_score <= -1e11:
                continue
            x_px = step * stride
            if x_px >= W_loc:
                continue

            # Transition 1: skip stride columns (free on whitespace, penalized on ink)
            x_next = min(W_loc, x_px + stride)
            ink_skip = int(np.sum(col_counts[x_px:x_next]))
            skip_score = base_score - 0.85 * float(ink_skip)
            if skip_score > dp[step + 1]:
                dp[step + 1] = skip_score
                back[step + 1] = (step, None, 0, x_px, x_next)

            # Transition 2: place a canonical archetype at [x_px .. x_px + w_t]
            if ink_skip == 0 and x_px + stride < W_loc and col_counts[x_px] == 0:
                continue  # Don't anchor an archetype on pure leading whitespace

            for tmpl in cand_list:
                wt = tmpl["w_px"]
                ht = tmpl["h_px"]
                x_end = x_px + wt
                if x_end > W_loc:
                    continue
                slice_ink = int(np.sum(col_counts[x_px:x_end]))
                if slice_ink < 5:
                    continue

                # Vertical ink center in [x_px : x_end]
                ys_ink = np.where(M_bool[:, x_px:x_end])[0]
                if len(ys_ink) == 0:
                    continue
                y_mid = int(round(float(np.mean(ys_ink))))
                best_sc = -1e12
                best_y0 = 0
                t_mask = tmpl["mask"] > 0

                for dy_try in (-2, 0, 2):
                    y_top = y_mid - ht // 2 + dy_try
                    y_bot = y_top + ht
                    # Clip against [0, H_loc]
                    yt0 = max(0, y_top)
                    yt1 = min(H_loc, y_bot)
                    tm0 = yt0 - y_top
                    tm1 = tm0 + (yt1 - yt0)
                    if yt1 <= yt0:
                        continue
                    sub_m = M_bool[yt0:yt1, x_px:x_end]
                    sub_t = t_mask[tm0:tm1, :]
                    tp = int(np.count_nonzero(sub_m & sub_t))
                    if tp == 0:
                        continue
                    fp = tmpl["area"] - tp
                    if float(tp) / float(max(1, tmpl["area"])) < 0.32:
                        continue
                    sc = 2.0 * float(tp) - 1.15 * float(fp) - mdl_cost
                    if sc > best_sc:
                        best_sc = sc
                        best_y0 = y_top

                if best_sc <= 0.0:
                    continue
                end_step = min(n_steps - 1, int(round(float(x_end) / float(stride))))
                if end_step <= step:
                    end_step = step + 1
                cand_score = base_score + best_sc
                if cand_score > dp[end_step]:
                    dp[end_step] = cand_score
                    back[end_step] = (step, tmpl["type_id"], best_y0, x_px, x_end)

        # Backtrack best sequence
        cur = n_steps - 1
        placements: List[Tuple[str, int, int, int, int]] = []
        while cur > 0 and back[cur] is not None:
            prev_step, tid, y_top, x_l, x_r = back[cur]  # type: ignore[misc]
            if tid is not None:
                placements.append((tid, y_top, x_l, y_top + templates[tid]["h_px"], x_r))
            cur = prev_step
        placements.reverse()

        if not placements or len(placements) > max(3, int(len(w_glyphs) * 1.4)):
            return None

        # Evaluate exact whole-word Stage 3 IoU of Level B placements
        M_level_b = np.zeros((H_loc, W_loc), dtype=np.uint8)
        for tid, y_t, x_l, y_b, x_r in placements:
            tc = templates[tid]
            gm = _render_arch_mask(
                tc["canonical_strokes_mm"],
                0.5 * (y_t + y_b),
                0.5 * (x_l + x_r),
                px_per_mm,
                1.0,
                1.0,
                (H_loc, W_loc),
                is_voynich,
            )
            M_level_b |= gm

        iou_b = _mask_iou(M_level_b, M_word)
        if iou_b < iou_a + self.viterbi_margin:
            return None

        # Build new glyphs while preserving 100% of original Stage 2 strokes!
        # Assign each original Stage 2 stroke to the nearest Level B placement center in X.
        assigned_strokes: List[List[Tuple[Dict[str, Any], List[Tuple[float, float, float]]]]] = [
            [] for _ in range(len(placements))
        ]
        centers_x = [0.5 * (p[2] + p[4]) for p in placements]
        for s_orig, loc_pts in all_st2:
            mx = float(np.mean([p[1] for p in loc_pts]))
            best_k = int(np.argmin([abs(mx - cx) for cx in centers_x]))
            assigned_strokes[best_k].append((s_orig, loc_pts))

        wid = word.get("word_id", "W00")
        pid = w_glyphs[0].get("page_id") or w_glyphs[0].get("folio") or ""
        new_glyphs: List[Dict[str, Any]] = []
        for idx, (tid, y_t, x_l, y_b, x_r) in enumerate(placements):
            gy0 = max(0, cy0 + int(y_t))
            gx0 = max(0, cx0 + int(x_l))
            gy1 = max(gy0 + 2, cy0 + int(y_b))
            gx1 = max(gx0 + 2, cx0 + int(x_r))

            g_strokes: List[Dict[str, Any]] = []
            for s_idx, (s_orig, loc_pts) in enumerate(assigned_strokes[idx]):
                sc = dict(s_orig)
                sc["order_index"] = s_idx
                sc["points"] = [
                    (round(p[0] + cy0 - gy0, 2), round(p[1] + cx0 - gx0, 2), round(p[2], 2))
                    for p in loc_pts
                ]
                g_strokes.append(sc)

            template_glyph = dict(w_glyphs[min(idx, len(w_glyphs) - 1)])
            template_glyph.update(
                {
                    "glyph_id": f"{pid}_{wid}_G{idx:02d}" if pid else f"{wid}_G{idx:02d}",
                    "word_id": wid,
                    "bbox": [gy0, gx0, gy1, gx1],
                    "height_mm": round((gy1 - gy0) / px_per_mm, 3),
                    "width_mm": round((gx1 - gx0) / px_per_mm, 3),
                    "canonical_type": tid,
                    "strokes": g_strokes,
                    "stroke_count": len(g_strokes),
                    "composition_rule": "closed_loop_viterbi",
                    "stage3_dx_px": 0.0,
                    "stage3_dy_px": 0.0,
                    "stage3_sx": 1.0,
                    "stage3_sy": 1.0,
                    "stage3_iou": round(float(iou_b), 4),
                    "stage3_mode": "level_b_viterbi",
                }
            )
            new_glyphs.append(template_glyph)

        return new_glyphs, iou_a, iou_b

    def refine_corpus(
        self,
        page_items: List[Tuple[Dict[str, Any], Any]],
        dual_cat: Dict[str, Any],
        manuscript_type: str = "voynich",
    ) -> Dict[str, Any]:
        """Runs Level A + Level B closed-loop refinement across all pages and syncs frequencies."""
        is_voynich = manuscript_type.lower() == "voynich"
        folio_h_mm = 225.0 if is_voynich else 350.0
        alphabet = dual_cat.get("alphabet", [])

        level_a_total = 0
        level_a_reassigned = 0
        level_a_iou_before: List[float] = []
        level_a_iou_after: List[float] = []

        level_b_tested = 0
        level_b_accepted = 0
        level_b_iou_gains: List[float] = []

        for pdata, _img in page_items:
            page_h = float(pdata.get("image_height", 3200))
            px_per_mm = page_h / folio_h_mm
            templates = self._build_arch_templates(alphabet, px_per_mm, is_voynich)
            if not templates:
                continue

            glyphs = pdata.get("glyphs", [])
            words = pdata.get("words", [])
            by_word: Dict[str, List[Dict[str, Any]]] = {}
            unassigned: List[Dict[str, Any]] = []
            for g in glyphs:
                wid = g.get("word_id")
                if wid:
                    by_word.setdefault(wid, []).append(g)
                else:
                    unassigned.append(g)

            # Pass 1: Level A on every glyph
            for g in glyphs:
                reassigned, iou_b4, iou_af = self._refine_glyph_level_a(g, templates, px_per_mm, is_voynich)
                if iou_af > 0.0 or iou_b4 > 0.0:
                    level_a_total += 1
                    level_a_iou_before.append(iou_b4)
                    level_a_iou_after.append(iou_af)
                    if reassigned:
                        level_a_reassigned += 1

            # Pass 2: Level B Viterbi DP per multi-glyph word (strict monotonic acceptance)
            new_page_glyphs: List[Dict[str, Any]] = list(unassigned)
            seen_wids = set()
            for w in words:
                wid = w.get("word_id")
                if not wid or wid in seen_wids:
                    continue
                seen_wids.add(wid)
                w_gs = sorted(by_word.get(wid, []), key=lambda x: x["bbox"][1] if x.get("bbox") else 0)
                if not w_gs:
                    continue
                level_b_tested += 1
                res_b = self._refine_word_level_b_viterbi(w, w_gs, templates, px_per_mm, is_voynich)
                if res_b is not None:
                    new_w_gs, iou_a, iou_b = res_b
                    new_page_glyphs.extend(new_w_gs)
                    level_b_accepted += 1
                    level_b_iou_gains.append(iou_b - iou_a)
                else:
                    new_page_glyphs.extend(w_gs)

            # Keep any glyphs whose word_id wasn't in `words`
            for wid, w_gs in by_word.items():
                if wid not in seen_wids:
                    new_page_glyphs.extend(w_gs)

            pdata["glyphs"] = new_page_glyphs
            pdata["glyph_count"] = len(new_page_glyphs)

        # Synchronize live archetype frequencies in dual_cat after Level A + Level B
        freq_map: Dict[str, int] = {}
        total_g = 0
        for pdata, _ in page_items:
            for g in pdata.get("glyphs", []):
                tid = g.get("canonical_type")
                if tid:
                    freq_map[tid] = freq_map.get(tid, 0) + 1
                    total_g += 1
        for entry in alphabet:
            tid = entry.get("type_id")
            if tid in freq_map:
                entry["frequency"] = freq_map[tid]
                entry["percentage"] = round(100.0 * freq_map[tid] / max(1, total_g), 2)

        stats = {
            "level_a_glyphs": level_a_total,
            "level_a_reassigned": level_a_reassigned,
            "level_a_mean_iou_before": round(float(np.mean(level_a_iou_before)) * 100.0, 2) if level_a_iou_before else 0.0,
            "level_a_mean_iou_after": round(float(np.mean(level_a_iou_after)) * 100.0, 2) if level_a_iou_after else 0.0,
            "level_b_words_tested": level_b_tested,
            "level_b_words_accepted": level_b_accepted,
            "level_b_mean_iou_gain_pct": round(float(np.mean(level_b_iou_gains)) * 100.0, 2) if level_b_iou_gains else 0.0,
        }
        dual_cat["closed_loop_stats"] = stats
        return stats
