"""
Clean-Room Gesteme Discovery & Glyph Composition (`forger_glyph_composer.py`).

Implements clean, deterministic glyph composition from word-level strokes:
  1. `induce_gesteme_catalogue`: Discovers elementary Gestemes (`M01..Mnn`) via
     Ward linkage + Kneedle elbow in physical millimeters (`mm`).
  2. `split_serafini_stroke_into_characters`: Deterministically slices continuous
     Seraphinianus cursive ribbons into single characters (`1.35-4.0 mm`) at baseline
     ligature valleys (identical words always slice at the exact same positions).
  3. `compose_corpus_glyphs_mdl`:
     - Seraphinianus: keeps detached diacritics/dots intact + slices cursive ribbons.
     - Voynich: disentangles benched gallows (`cth -> ch + t`), groups touching strokes
       (`<= 0.18 mm`) while keeping closed bowls separate, and binds high-PMI open bigrams.
  4. `partition_word_ink_to_composed_glyphs`: Partitions word ink pixels across glyphs
     strictly by minimum Euclidean distance to each glyph's strokes.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, ward
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from sklearn.preprocessing import StandardScaler

from voynich_ductus.vectorizer.export_format import VectorExporter


class ForgerGlyphComposer:
    """Clean-room elementary Gesteme inducer and word-to-glyph composer."""

    RESAMPLE_PTS = 16

    @classmethod
    def resample_stroke_mm(
        cls,
        pts: List[Tuple[float, float, float]],
        ppm: float,
        n_pts: int = 16,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        mm_per_px = 1.0 / max(1e-4, float(ppm))
        if not pts:
            return np.zeros((n_pts, 3), dtype=np.float32), {
                "arc_mm": 0.0, "span_h_mm": 0.0, "span_w_mm": 0.0, "mean_w_mm": 0.42,
                "signed_winding": 0.0, "abs_turning": 0.0, "close_soft": 0.0,
                "entry_cos": 1.0, "entry_sin": 0.0, "exit_cos": 1.0, "exit_sin": 0.0,
            }

        arr = np.asarray([[float(p[0]) * mm_per_px, float(p[1]) * mm_per_px, float(p[2]) * mm_per_px] for p in pts], dtype=np.float64)
        cy = 0.5 * (float(arr[:, 0].min()) + float(arr[:, 0].max()))
        cx = 0.5 * (float(arr[:, 1].min()) + float(arr[:, 1].max()))
        sh = max(0.05, float(arr[:, 0].max() - arr[:, 0].min()))
        sw = max(0.05, float(arr[:, 1].max() - arr[:, 1].min()))

        if len(arr) == 1:
            c = np.zeros((n_pts, 3), dtype=np.float32)
            c[:, 2] = float(arr[0, 2])
            return c, {
                "arc_mm": 0.0, "span_h_mm": 0.35, "span_w_mm": 0.35, "mean_w_mm": float(arr[0, 2]),
                "signed_winding": 0.0, "abs_turning": 0.0, "close_soft": 1.0,
                "entry_cos": 0.0, "entry_sin": 1.0, "exit_cos": 0.0, "exit_sin": 1.0,
            }

        ds = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(ds)])
        tot = float(cum[-1])
        if tot < 1e-4:
            c = np.zeros((n_pts, 3), dtype=np.float32)
            c[:, 2] = float(np.mean(arr[:, 2]))
            return c, {
                "arc_mm": 0.0, "span_h_mm": sh, "span_w_mm": sw, "mean_w_mm": float(np.mean(arr[:, 2])),
                "signed_winding": 0.0, "abs_turning": 0.0, "close_soft": 1.0,
                "entry_cos": 0.0, "entry_sin": 1.0, "exit_cos": 0.0, "exit_sin": 1.0,
            }

        t = np.linspace(0.0, tot, n_pts)
        ry = np.interp(t, cum, arr[:, 0]) - cy
        rx = np.interp(t, cum, arr[:, 1]) - cx
        rw = np.interp(t, cum, arr[:, 2])
        res = np.column_stack([ry, rx, rw]).astype(np.float32)

        dy, dx = np.diff(ry), np.diff(rx)
        valid = np.hypot(dy, dx) > 1e-5
        ang = np.arctan2(-dy[valid], dx[valid])
        if len(ang) >= 2:
            da = (np.diff(ang) + np.pi) % (2.0 * np.pi) - np.pi
            swind = float(np.sum(da) / (2.0 * np.pi))
            aturn = float(np.sum(np.abs(da)) / (2.0 * np.pi))
        else:
            swind, aturn = 0.0, 0.0
        end_d = math.hypot(float(arr[0, 0] - arr[-1, 0]), float(arr[0, 1] - arr[-1, 1]))
        close_soft = math.exp(-end_d / 0.42) if tot >= 1.1 else 0.0
        ec, es = (float(math.cos(ang[0])), float(math.sin(ang[0]))) if len(ang) >= 1 else (1.0, 0.0)
        xc, xs = (float(math.cos(ang[-1])), float(math.sin(ang[-1]))) if len(ang) >= 1 else (1.0, 0.0)

        return res, {
            "arc_mm": tot, "span_h_mm": sh, "span_w_mm": sw, "mean_w_mm": float(np.mean(rw)),
            "signed_winding": swind, "abs_turning": aturn, "close_soft": close_soft,
            "entry_cos": ec, "entry_sin": es, "exit_cos": xc, "exit_sin": xs,
        }

    @classmethod
    def induce_gesteme_catalogue(
        cls,
        word_results: List[Dict[str, Any]],
        manuscript_type: str = "voynich",
        k_min: int = 8,
        k_max: int = 18,
    ) -> Dict[str, Any]:
        is_serafini = (manuscript_type.lower() == "seraphinianus")
        flat_units, feats, res_list, kins = [], [], [], []
        for w_rec in word_results:
            ppm = float(w_rec.get("px_per_mm", 11.0))
            units = w_rec.get("serafini_gestemes", []) if is_serafini else w_rec.get("word_strokes", [])
            for u in units:
                r_mm, kn = cls.resample_stroke_mm(u.get("points", []), ppm=float(u.get("px_per_mm", ppm)), n_pts=cls.RESAMPLE_PTS)
                sc = max(0.75, max(kn["span_h_mm"], kn["span_w_mm"]))
                is_d = 1.0 if (u.get("is_diacritic") or u.get("is_dot") or u.get("is_impact")) else 0.0
                fv = np.concatenate([
                    (r_mm[:, :2] / sc).ravel(),
                    (r_mm[:, :2] * 0.45).ravel(),
                    np.array([
                        math.log1p(kn["arc_mm"]) * 1.6, math.log1p(kn["span_h_mm"]) * 2.0,
                        math.log1p(kn["span_w_mm"]) * 1.8, kn["signed_winding"] * 2.2,
                        kn["abs_turning"] * 1.8, kn["close_soft"] * 1.8,
                        kn["entry_cos"] * 0.8, kn["entry_sin"] * 0.8,
                        kn["exit_cos"] * 0.8, kn["exit_sin"] * 0.8, is_d * 3.0,
                    ], dtype=np.float32),
                ]).astype(np.float32)
                flat_units.append(u)
                feats.append(fv)
                res_list.append(r_mm)
                kins.append(kn)

        n_total = len(flat_units)
        if n_total == 0:
            return {"manuscript": manuscript_type, "gesteme_count": 0, "total_elementary_strokes": 0, "gestemes": []}

        X = StandardScaler().fit_transform(np.vstack(feats))
        if n_total <= k_min:
            labels = np.arange(n_total, dtype=int)
        else:
            rng = np.random.RandomState(42)
            X_tree = X[np.sort(rng.choice(n_total, size=2500, replace=False))] if n_total > 2500 else X
            Z = ward(X_tree)
            hi_k = min(k_max, max(k_min + 1, len(X_tree) // 6))
            lo_k = min(k_min, hi_k - 1)
            if hi_k <= lo_k:
                k_opt = max(1, lo_k)
            else:
                ks = list(range(lo_k, hi_k + 1))
                wcss = []
                for kc in ks:
                    lc = fcluster(Z, t=kc, criterion="maxclust") - 1
                    wcss.append(sum(float(np.sum((X_tree[lc == c] - np.mean(X_tree[lc == c], axis=0)) ** 2)) for c in range(kc) if np.sum(lc == c) > 1))
                y_n = (np.array(wcss) - wcss[-1]) / max(1e-6, wcss[0] - wcss[-1])
                k_opt = ks[int(np.argmax((1.0 - np.linspace(0.0, 1.0, len(ks))) - y_n))]
            l_sub = fcluster(Z, t=k_opt, criterion="maxclust") - 1
            centroids = np.vstack([np.mean(X_tree[l_sub == c], axis=0) if np.any(l_sub == c) else np.zeros(X.shape[1]) for c in range(k_opt)])
            labels = np.argmin(np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2), axis=1)

        counts = Counter(int(l) for l in labels)
        gesteme_entries = []
        render_ppm = 10.0
        for rank_idx, (cid, cnt) in enumerate(counts.most_common()):
            gid = f"M{rank_idx + 1:02d}"
            mems = [i for i in range(n_total) if int(labels[i]) == cid]
            mu = np.mean(X[mems], axis=0)
            med_i = mems[int(np.argmin(np.linalg.norm(X[mems] - mu, axis=1)))]
            med_res = res_list[med_i]
            med_kin = kins[med_i]
            for mi in mems:
                flat_units[mi]["gesteme_id"] = gid

            pts_px = [(round(float(p[0] * render_ppm + 20.0), 2), round(float(p[1] * render_ppm + 20.0), 2), round(max(1.2, float(p[2] * render_ppm)), 2)) for p in med_res]
            svg_s = VectorExporter.to_svg([{"stroke_id": gid, "order_index": 0, "points": pts_px, "is_impact": med_kin["arc_mm"] < 0.35}], 40, 40, px_per_mm=render_ppm, variable_width=True)
            gesteme_entries.append({
                "gesteme_id": gid,
                "frequency": cnt,
                "percentage": round(100.0 * cnt / max(1, n_total), 2),
                "mean_arc_mm": round(float(np.mean([kins[i]["arc_mm"] for i in mems])), 2),
                "mean_height_mm": round(float(np.mean([kins[i]["span_h_mm"] for i in mems])), 2),
                "mean_width_mm": round(float(np.mean([kins[i]["span_w_mm"] for i in mems])), 2),
                "signed_winding": round(float(med_kin["signed_winding"]), 2),
                "label": "Diacritic / Dot" if med_kin["arc_mm"] < 0.45 else ("Closed Loop" if med_kin["close_soft"] >= 0.52 else ("Tall Stem" if med_kin["span_h_mm"] >= 2.3 else "Cursive Arc")),
                "svg_content": svg_s,
            })

        return {"manuscript": manuscript_type, "gesteme_count": len(gesteme_entries), "total_elementary_strokes": n_total, "gestemes": gesteme_entries}

    @staticmethod
    def split_serafini_stroke_into_characters(
        st: Dict[str, Any],
        ppm: float = 11.0,
        min_char_w_mm: float = 1.35,
    ) -> List[Dict[str, Any]]:
        """Deterministic baseline-valley character slicer for continuous cursive ribbons."""
        pts = st.get("points", [])
        if not pts or len(pts) < 10 or st.get("is_diacritic") or st.get("is_impact"):
            return [st]
        mm_per_px = 1.0 / max(1e-4, ppm)
        arr = np.asarray(pts, dtype=np.float32)
        ys, xs = arr[:, 0], arr[:, 1]
        N = len(pts)
        span_x_mm = float(xs.max() - xs.min()) * mm_per_px
        span_y_mm = float(ys.max() - ys.min()) * mm_per_px
        if span_x_mm < 2.85:
            return [st]
        end_d_mm = math.hypot(float(ys[-1] - ys[0]), float(xs[-1] - xs[0])) * mm_per_px
        if span_x_mm <= 4.30 and (end_d_mm <= 1.20 or (span_x_mm / max(0.5, span_y_mm)) <= 1.15):
            return [st]

        ys_s = gaussian_filter1d(ys.astype(np.float64), sigma=1.1, mode="nearest")
        xs_s = gaussian_filter1d(xs.astype(np.float64), sigma=1.1, mode="nearest")
        base_y = float(np.percentile(ys_s, 72))
        cands = []
        for i in range(4, N - 4):
            if not (base_y - 0.65 * ppm <= ys_s[i] <= base_y + 1.05 * ppm):
                continue
            dx_loc = xs_s[i + 2] - xs_s[i - 2]
            if dx_loc > 0.15 * ppm and ys_s[i] >= ys_s[i - 1] and ys_s[i] >= ys_s[i + 1]:
                cands.append((float(dx_loc) - 0.35 * abs(ys_s[i] - base_y), i))

        min_gap_mm = max(1.35, min(1.55, float(min_char_w_mm)))
        x0_m, x1_m = float(xs[0]) * mm_per_px, float(xs.max()) * mm_per_px
        chosen: List[int] = []
        for _sc, i in sorted(cands, key=lambda t: -t[0]):
            xm = float(xs[i]) * mm_per_px
            if (xm - x0_m) < min_gap_mm * 0.80 or (x1_m - xm) < min_gap_mm * 0.80:
                continue
            if all(abs(i - c) >= 5 and abs(xm - float(xs[c]) * mm_per_px) >= min_gap_mm for c in chosen):
                chosen.append(i)
        splits = [0] + sorted(chosen) + [N]

        for _ in range(3):
            refined = [splits[0]]
            changed = False
            for k in range(len(splits) - 1):
                a, b = splits[k], splits[k + 1]
                if b > a and (float(xs[a:b].max() - xs[a:b].min()) * mm_per_px) > 4.0 and (b - a) >= 14:
                    lo, hi = a + max(4, int(0.30 * (b - a))), b - max(4, int(0.30 * (b - a)))
                    best_j, best_y = None, -1e9
                    for j in range(lo, hi):
                        if (xs_s[min(N - 1, j + 2)] - xs_s[max(0, j - 2)]) > 0.0 and ys_s[j] > best_y:
                            best_y, best_j = float(ys_s[j]), j
                    if best_j is not None:
                        refined.append(best_j)
                        changed = True
                refined.append(b)
            splits = sorted(set(refined))
            if not changed:
                break

        if len(splits) <= 2:
            return [st]

        subs = []
        for k in range(len(splits) - 1):
            sub_pts = pts[splits[k]:min(N, splits[k + 1] + 1)]
            if len(sub_pts) < 2:
                continue
            arc_mm = float(np.sum(np.hypot(np.diff([p[0] for p in sub_pts]), np.diff([p[1] for p in sub_pts])))) * mm_per_px
            c = dict(st)
            c.update({"stroke_id": f"{st.get('stroke_id', 's')}_c{k:02d}", "order_index": k, "points": sub_pts, "length": float(len(sub_pts)), "length_mm": round(arc_mm, 3), "start": (sub_pts[0][0], sub_pts[0][1]), "end": (sub_pts[-1][0], sub_pts[-1][1])})
            subs.append(c)
        return subs or [st]

    @staticmethod
    def _stroke_info(s: Dict[str, Any], mm_per_px: float) -> Dict[str, Any]:
        pts = s.get("points", [])
        if not pts:
            return {"y0": 0.0, "y1": 0.0, "x0": 0.0, "x1": 0.0, "cy": 0.0, "cx": 0.0, "h_mm": 0.0, "w_mm": 0.0, "is_tall_stem": False, "is_closed_bowl": False}
        ys = [float(p[0]) for p in pts]
        xs = [float(p[1]) for p in pts]
        y0, y1, x0, x1 = min(ys), max(ys), min(xs), max(xs)
        h_mm, w_mm = (y1 - y0) * mm_per_px, (x1 - x0) * mm_per_px
        end_d = math.hypot(ys[-1] - ys[0], xs[-1] - xs[0]) * mm_per_px
        arc = float(s.get("length_mm", 0.0)) or float(np.sum(np.hypot(np.diff(ys), np.diff(xs)))) * mm_per_px
        is_tall = (h_mm >= 2.35 and h_mm >= 1.45 * max(0.35, w_mm))
        is_bowl = (end_d <= 0.55 and arc >= 1.35 and h_mm >= 0.90 and w_mm >= 0.80)
        return {"y0": y0, "y1": y1, "x0": x0, "x1": x1, "cy": 0.5 * (y0 + y1), "cx": 0.5 * (x0 + x1), "h_mm": h_mm, "w_mm": w_mm, "is_tall_stem": is_tall, "is_closed_bowl": is_bowl}

    @staticmethod
    def _stroke_clearance_mm(sa: Dict[str, Any], sb: Dict[str, Any], mm_per_px: float) -> float:
        pa = np.asarray([[p[0], p[1]] for p in sa.get("points", [])], dtype=np.float32)
        pb = np.asarray([[p[0], p[1]] for p in sb.get("points", [])], dtype=np.float32)
        if len(pa) == 0 or len(pb) == 0:
            return 99.0
        d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
        return float(np.min(d)) * mm_per_px

    @classmethod
    def compose_corpus_glyphs_mdl(cls, word_results: List[Dict[str, Any]], is_serafini: bool = False) -> None:
        if is_serafini:
            for w_rec in word_results:
                ppm = float(w_rec.get("px_per_mm", 11.0))
                groups = []
                for ws in w_rec.get("word_strokes", []):
                    if ws.get("is_diacritic", False):
                        groups.append({"strokes": [ws], "gesteme_sequence": [ws.get("gesteme_id", "M01")], "composition_rule": "serafini_diacritic"})
                    else:
                        for sc in cls.split_serafini_stroke_into_characters(ws, ppm=ppm):
                            groups.append({"strokes": [sc], "gesteme_sequence": [sc.get("gesteme_id", "M01")], "composition_rule": "serafini_cursive_char"})
                groups.sort(key=lambda g: float(np.min([p[1] for s in g["strokes"] for p in s.get("points", [])])) if any(s.get("points") for s in g["strokes"]) else 0.0)
                w_rec["composed_glyph_groups"] = groups
            return

        # Voynich: clean gallows disentanglement (`cth -> ch + t`) + physical touch grouping (<= 0.22 mm)
        for w_rec in word_results:
            ppm = float(w_rec.get("px_per_mm", 11.0))
            mm_per_px = 1.0 / max(1e-4, ppm)
            strokes = list(w_rec.get("word_strokes", []))
            n_s = len(strokes)
            if n_s == 0:
                w_rec["composed_glyph_groups"] = []
                continue

            infos = [cls._stroke_info(s, mm_per_px) for s in strokes]
            assigned = [False] * n_s
            groups: List[Dict[str, Any]] = []

            # 1. Tall gallows (`t`, `k`, `p`, `f`) + Occam bench disentanglement
            stems = [i for i in range(n_s) if infos[i]["is_tall_stem"]]
            for idx_st in stems:
                if assigned[idx_st]:
                    continue
                g_set = [idx_st]
                for j_st in stems:
                    if j_st != idx_st and not assigned[j_st]:
                        if abs(infos[j_st]["cx"] - infos[idx_st]["cx"]) * mm_per_px <= 2.15 and abs(infos[j_st]["y0"] - infos[idx_st]["y0"]) * mm_per_px <= 1.25:
                            g_set.append(j_st)
                            break
                sy0 = min(infos[k]["y0"] for k in g_set)
                sy1 = max(infos[k]["y1"] for k in g_set)
                sh = max(1.0, sy1 - sy0)
                sx0, sx1 = min(infos[k]["x0"] for k in g_set), max(infos[k]["x1"] for k in g_set)
                for m_i in range(n_s):
                    if m_i in g_set or assigned[m_i] or infos[m_i]["is_tall_stem"]:
                        continue
                    rel_cy = (infos[m_i]["cy"] - sy0) / sh
                    rel_y0 = (infos[m_i]["y0"] - sy0) / sh
                    clr = min(cls._stroke_clearance_mm(strokes[k], strokes[m_i], mm_per_px) for k in g_set)
                    if rel_cy <= 0.48 and rel_y0 <= 0.36 and clr <= 0.38 and (max(sx1, infos[m_i]["x1"]) - min(sx0, infos[m_i]["x0"])) * mm_per_px <= 3.75:
                        g_set.append(m_i)
                for k in g_set:
                    assigned[k] = True

                scx = 0.5 * (sx0 + sx1)
                lb = [b for b in range(n_s) if not assigned[b] and infos[b]["cx"] < scx and infos[b]["h_mm"] < 2.25 and (infos[b]["y0"] - sy0) * mm_per_px >= 0.40 and -0.25 <= (sx0 - infos[b]["x0"]) * mm_per_px <= 1.65 and not infos[b]["is_closed_bowl"]]
                rb = [b for b in range(n_s) if not assigned[b] and infos[b]["cx"] >= scx and b not in lb and infos[b]["h_mm"] < 2.25 and (infos[b]["y0"] - sy0) * mm_per_px >= 0.40 and -0.25 <= (infos[b]["x1"] - sx1) * mm_per_px <= 1.65 and not infos[b]["is_closed_bowl"]]
                if lb and rb:
                    bench = [lb[0], rb[0]]
                    for b in bench:
                        assigned[b] = True
                    groups.append({"strokes": [strokes[b] for b in sorted(bench)], "gesteme_sequence": [strokes[b].get("gesteme_id", "M01") for b in sorted(bench)], "composition_rule": "occam_disentangled_bench"})
                    groups.append({"strokes": [strokes[k] for k in sorted(g_set)], "gesteme_sequence": [strokes[k].get("gesteme_id", "M01") for k in sorted(g_set)], "composition_rule": "gallows_disentangled"})
                else:
                    groups.append({"strokes": [strokes[k] for k in sorted(g_set)], "gesteme_sequence": [strokes[k].get("gesteme_id", "M01") for k in sorted(g_set)], "composition_rule": "gallows_unit"})

            # 2. Group remaining touching/overlapping strokes (<= 0.22 mm, max 4 strokes, bowl exclusivity)
            rem = [i for i in range(n_s) if not assigned[i]]
            parent = {i: i for i in rem}

            def _f(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for a_idx in range(len(rem)):
                for b_idx in range(a_idx + 1, len(rem)):
                    i, j = rem[a_idx], rem[b_idx]
                    ri, rj = _f(i), _f(j)
                    if ri == rj:
                        continue
                    if infos[i]["is_closed_bowl"] and infos[j]["is_closed_bowl"]:
                        continue
                    clr = cls._stroke_clearance_mm(strokes[i], strokes[j], mm_per_px)
                    # Also reunite vertically-stacked / X-overlapping half-letters (e.g. split 'o'/'8'/'d' across dry ink!)
                    ov_x = min(infos[i]["x1"], infos[j]["x1"]) - max(infos[i]["x0"], infos[j]["x0"])
                    min_w = max(1.0, min(infos[i]["x1"] - infos[i]["x0"], infos[j]["x1"] - infos[j]["x0"]))
                    v_gap_mm = max(infos[i]["y0"] - infos[j]["y1"], infos[j]["y0"] - infos[i]["y1"], 0.0) * mm_per_px
                    same_letter_x = (ov_x / min_w) >= 0.45 and v_gap_mm <= 0.55
                    if clr <= 0.36 or same_letter_x:
                        mem_ij = [k for k in rem if _f(k) in (ri, rj)]
                        w_u = (max(infos[k]["x1"] for k in mem_ij) - min(infos[k]["x0"] for k in mem_ij)) * mm_per_px
                        if len(mem_ij) <= 4 and w_u <= 3.10:
                            parent[rj] = ri

            buckets: Dict[int, List[int]] = {}
            for i in rem:
                buckets.setdefault(_f(i), []).append(i)
            for idxs in buckets.values():
                idxs.sort()
                rule = "single_stroke" if len(idxs) == 1 else "physical_touch"
                groups.append({"strokes": [strokes[k] for k in idxs], "gesteme_sequence": [strokes[k].get("gesteme_id", "M01") for k in idxs], "composition_rule": rule})

            groups.sort(key=lambda g: float(np.min([p[1] for s in g["strokes"] for p in s.get("points", [])])) if any(s.get("points") for s in g["strokes"]) else 0.0)
            w_rec["composed_glyph_groups"] = groups

    @staticmethod
    def partition_word_ink_to_composed_glyphs(
        support_mask: np.ndarray,
        composed_groups: List[Dict[str, Any]],
        ppm: float,
    ) -> List[np.ndarray]:
        H, W = support_mask.shape[:2]
        n_g = len(composed_groups)
        if n_g == 0:
            return []
        if n_g == 1:
            return [support_mask.copy()]
        dist_stack = np.full((n_g, H, W), 1e6, dtype=np.float32)
        for g_idx, grp in enumerate(composed_groups):
            canv = np.zeros((H, W), dtype=np.uint8)
            for s in grp.get("strokes", []):
                pts = s.get("points", [])
                if len(pts) == 1:
                    cv2.circle(canv, (int(round(pts[0][1])), int(round(pts[0][0]))), max(1, int(round(0.5 * pts[0][2]))), 1, -1)
                elif len(pts) >= 2:
                    for k in range(len(pts) - 1):
                        th = max(1, int(round(0.45 * (pts[k][2] + pts[k + 1][2]))))
                        cv2.line(canv, (int(round(pts[k][1])), int(round(pts[k][0]))), (int(round(pts[k + 1][1])), int(round(pts[k + 1][0]))), 1, th)
            if np.any(canv):
                dist_stack[g_idx] = distance_transform_edt(canv == 0).astype(np.float32)
        owner = np.argmin(dist_stack, axis=0)
        max_d = max(4.0, 0.95 * ppm)
        min_d = np.min(dist_stack, axis=0)
        out = []
        for g_idx in range(n_g):
            gm = support_mask & (owner == g_idx) & (min_d <= max_d)
            if not np.any(gm):
                gm = (dist_stack[g_idx] <= max(1.0, 0.18 * ppm))
            out.append(gm)
        return out
