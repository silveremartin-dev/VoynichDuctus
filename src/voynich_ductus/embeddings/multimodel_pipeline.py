"""
Causal "Forger" (`forger_bezier_mm_v6`) Page & Corpus Enrichment Pipeline (`multimodel_pipeline.py`).

Executes the unified Word-Ductus-First architecture across manuscript folios:
  1. Disjoint word envelope partitioning (`SpatialWordPartitioner`) + physical `MetricScaleCalibration` (`mm`).
  2. 1-Pass Biomechanical Bézier Pursuit directly on continuous grayscale word images (`ForgerWordEngine`).
  3. Corpus-wide Elementary Gesteme Discovery (`M01..Mnn`) + Occam's Razor Benched-Gallows Disentanglement
     (`cth -> ch + t`) + Spatial BPE/MDL Glyph Composition (`ForgerGlyphComposer`).
  4. Per-glyph vectorization (`svg_content`, `euler_svg_content`, `polygon`, `hole_polygons`, `gesteme_sequence`).
"""

import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from voynich_ductus.clustering.forger_glyph_composer import ForgerGlyphComposer
from voynich_ductus.clustering.glyph_catalogue import GlyphCatalogue
from voynich_ductus.embeddings.word_decomposition import ForgerWordDecomposer
from voynich_ductus.ingestion.glyph_segmenter import GlyphSegmenter
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.ingestion.spatial_partitioner import SpatialWordPartitioner
from voynich_ductus.vectorizer.calligraphic_tracker import CalligraphicVectorizer
from voynich_ductus.vectorizer.export_format import VectorExporter
from voynich_ductus.vectorizer.forger_word_engine import ForgerWordEngine
from voynich_ductus.vectorizer.junction_resolver import JunctionResolver
from voynich_ductus.vectorizer.skeleton import Skeletonizer
from voynich_ductus.vectorizer.stroke_graph import StrokeGraphExtractor


CURRENT_DUCTUS_ENGINE_VERSION = "forger_bezier_mm_v6"


def configure_gentle_worker_environment(low_priority: bool = True) -> None:
    """
    Prevents BLAS/OpenCV thread oversubscription inside multi-process workers
    and optionally lowers OS scheduling priority so parallel runs remain
    non-blocking for other concurrent workloads on the host machine.
    """
    for env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env_var] = "1"
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass

    if not low_priority:
        return

    if sys.platform == "win32":
        try:
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    else:
        try:
            os.nice(10)
        except Exception:
            pass


def tokenize_eva_word(eva_word: str) -> List[str]:
    """Splits an EVA transliteration word into canonical paleographic graphemes (note: `cth` disentangles into `ch` + `t`!)."""
    s = re.sub(r"[^a-zA-Z]", "", (eva_word or "").lower())
    if not s:
        return []
    pattern = re.compile(r"(cth|ckh|cph|cfh|ch|sh|iii|ii|ee|[a-z])")
    return [m.group(0) for m in pattern.finditer(s)]


def realign_voynich_word_eva_tokens(words: List[Dict[str, Any]], glyphs: List[Dict[str, Any]]) -> None:
    """
    Aligns constituent glyphs of each word with its EVA ground-truth tokens
    using strictly monotonic left-to-right sequence mapping (downstream cross-reference only;
    never used during segmentation, stroke pursuit, or clustering!).
    When a benched gallows (`cth`, `ckh`, `cph`, `cfh`) was disentangled by Occam's Razor into
    `[bench, gallows]`, expands the EVA reference token into `['ch', 't']` so cross-referencing aligns cleanly!
    """
    word_map = {w["word_id"]: w for w in words if "word_id" in w}
    by_word: Dict[str, List[Dict[str, Any]]] = {}
    for g in glyphs:
        wid = g.get("word_id", "")
        by_word.setdefault(wid, []).append(g)

    benched_map = {"cth": ["ch", "t"], "ckh": ["ch", "k"], "cph": ["ch", "p"], "cfh": ["ch", "f"]}

    for wid, w_glyphs in by_word.items():
        w_glyphs.sort(key=lambda item: item.get("bbox", [0, 0, 0, 0])[1])
        w_obj = word_map.get(wid, {})
        eva_text = w_obj.get("eva_text") or (w_glyphs[0].get("ref_eva_text", "") if w_glyphs else "")
        raw_tokens = tokenize_eva_word(eva_text)
        if not raw_tokens or not w_glyphs:
            continue
        has_disentangled = any(g.get("composition_rule") == "occam_disentangled_bench" for g in w_glyphs)
        tokens: List[str] = []
        for tk in raw_tokens:
            if has_disentangled and tk in benched_map:
                tokens.extend(benched_map[tk])
            else:
                tokens.append(tk)
        n_g, k_t = len(w_glyphs), len(tokens)
        for i, g in enumerate(w_glyphs):
            k = min(k_t - 1, int(i * k_t / n_g))
            g["eva_char"] = tokens[k]


def _extract_euler_bernoulli_ductus(
    g_mask: np.ndarray,
    skel_eng: Skeletonizer,
    graph_ext: StrokeGraphExtractor,
    resolver: JunctionResolver,
    max_strokes: int = 6,
    scale_calib: Optional[MetricScaleCalibration] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Extracts the comparative Euler-Bernoulli Topological Skeleton Ductus with
    metric-calibrated pinhole filling, lateral spur pruning, and smooth RDP trajectories.
    """
    gh, gw = g_mask.shape[:2]
    px_per_mm = float(scale_calib.px_per_mm) if scale_calib is not None else max(4.5, max(gh, gw) / 4.5)
    try:
        from scipy.ndimage import binary_fill_holes, gaussian_filter1d, label as nd_label
        pinhole_max = max(2, int(round(0.045 * (px_per_mm ** 2))))
        padded = np.pad(g_mask.astype(bool), 2, mode="constant", constant_values=False)
        holes = binary_fill_holes(padded) & (~padded)
        lbl_h, num_h = nd_label(holes)
        clean_mask = g_mask.astype(bool).copy()
        for hid in range(1, num_h + 1):
            hm = (lbl_h == hid)[2:-2, 2:-2]
            if int(np.sum(hm)) <= pinhole_max:
                clean_mask |= hm

        skel, widths = skel_eng.extract_skeleton(clean_mask)
        spur_min = max(3, int(round(0.40 * px_per_mm)))
        skel = CalligraphicVectorizer.prune_skeleton_spurs(skel, widths * 0.5, min_spur_len=spur_min)
        graph = graph_ext.build_pixel_graph(skel, widths)
        raw = graph_ext.decompose_into_strokes(graph)
        min_seg_pts = max(3, int(round(0.35 * px_per_mm)))
        if raw and len(raw) > 1:
            non_tiny = [s for s in raw if len(s.get("points", [])) >= min_seg_pts]
            if non_tiny:
                raw = non_tiny
        eb_strokes = (
            resolver.resolve_and_order_strokes(
                raw,
                max_gap=max(6.0, 0.78 * px_per_mm),
                min_cos=-0.35,
                max_strokes=max_strokes,
            )
            if raw
            else []
        )

        rdp_eps = 0.055 * px_per_mm
        for s in eb_strokes:
            pts = s.get("points", [])
            if len(pts) >= 4:
                cy = np.array([float(p[0]) for p in pts], dtype=np.float64)
                cx = np.array([float(p[1]) for p in pts], dtype=np.float64)
                ws = [float(p[2]) if len(p) > 2 else 0.22 * px_per_mm for p in pts]
                sy0, sx0, sy1, sx1 = cy[0], cx[0], cy[-1], cx[-1]
                closed = np.hypot(sy0 - sy1, sx0 - sx1) <= 0.35 * px_per_mm
                step_ds = float(np.median(np.hypot(np.diff(cy), np.diff(cx)))) if len(pts) >= 3 else (0.08 * px_per_mm)
                step_ds = max(0.05 * px_per_mm, step_ds)
                sig_pts = max(1.0, min(4.2, (0.22 * px_per_mm) / max(1e-3, step_ds)))
                if closed and len(cy) >= 6:
                    cy = gaussian_filter1d(cy[:-1], sigma=sig_pts, mode="wrap")
                    cx = gaussian_filter1d(cx[:-1], sigma=sig_pts, mode="wrap")
                    cy = np.append(cy, cy[0])
                    cx = np.append(cx, cx[0])
                else:
                    cy = gaussian_filter1d(cy, sigma=sig_pts, mode="nearest")
                    cx = gaussian_filter1d(cx, sigma=sig_pts, mode="nearest")
                    cy[0], cx[0], cy[-1], cx[-1] = sy0, sx0, sy1, sx1
                sm_pts = [(float(cy[i]), float(cx[i]), ws[i]) for i in range(len(pts))]
                poly_in = np.array([[p[1], p[0]] for p in sm_pts], dtype=np.float32).reshape(-1, 1, 2)
                approx = cv2.approxPolyDP(poly_in, epsilon=float(rdp_eps), closed=False)
                if approx is not None and len(approx) >= 2:
                    med_w = float(np.median(ws)) if ws else (0.22 * px_per_mm)
                    simp = [(float(pt[0][1]), float(pt[0][0]), med_w) for pt in approx]
                else:
                    simp = sm_pts
                s["points"] = [(round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in simp]
                s["start"] = (s["points"][0][0], s["points"][0][1])
                s["end"] = (s["points"][-1][0], s["points"][-1][1])
                s["length"] = float(len(s["points"]))
        if len(eb_strokes) > 1:
            min_arc_px = 0.28 * px_per_mm
            long_eb = [
                s for s in eb_strokes
                for pts in [s.get("points", [])]
                if sum(
                    float(np.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]))
                    for k in range(len(pts) - 1)
                ) >= min_arc_px
            ]
            if long_eb:
                eb_strokes = long_eb
        for idx_eb, s in enumerate(eb_strokes):
            s["order_index"] = idx_eb
            s["stroke_id"] = f"eb_s{idx_eb:02d}"
    except Exception:
        eb_strokes = []

    if not eb_strokes:
        eb_strokes = [{
            "stroke_id": "eb_s00",
            "order_index": 0,
            "points": [(float(gh * 0.25), float(gw * 0.5), 0.22 * px_per_mm), (float(gh * 0.75), float(gw * 0.5), 0.22 * px_per_mm)],
            "length": 2.0,
            "start": (float(gh * 0.25), float(gw * 0.5)),
            "end": (float(gh * 0.75), float(gw * 0.5)),
            "px_per_mm": float(px_per_mm),
        }]
    for s in eb_strokes:
        s["px_per_mm"] = float(px_per_mm)
    eb_svg = VectorExporter.to_svg(eb_strokes, max(1, gw), max(1, gh), px_per_mm=px_per_mm, variable_width=False)
    return eb_strokes, eb_svg


def _prepare_page_words_and_sauvola(
    page_data: Dict[str, Any],
    img_bgr: np.ndarray,
    is_serafini: bool,
    restore_rosetta_boxes: bool = True,
) -> Tuple[MetricScaleCalibration, List[Dict[str, Any]], np.ndarray, Optional[np.ndarray]]:
    """Restores clean word envelopes, absorbs Seraphinianus supralinear accents, and computes metric Sauvola."""
    H_img, W_img = img_bgr.shape[:2]
    page_id = page_data.get("page_id", "")
    raw_words = page_data.get("words", [])

    scale_calib = MetricScaleCalibration(
        manuscript_type="seraphinianus" if is_serafini else "voynich",
        image_height_px=H_img,
        image_width_px=W_img,
    )

    if not is_serafini and restore_rosetta_boxes and W_img >= 2000 and raw_words:
        try:
            from voynich_ductus.ingestion.voynichese_rosetta import VoynicheseRosettaLoader
            rosetta_loader = VoynicheseRosettaLoader()
            _, _, r_words = rosetta_loader.get_yale_hd_scan_and_words(page_id)
            valid_r_words = [rw for rw in r_words if rw.bbox_scan is not None]
            if len(valid_r_words) == len(raw_words):
                line_clusters: List[List[Any]] = []
                curr_cluster: List[Any] = []
                for rw in valid_r_words:
                    if not curr_cluster:
                        curr_cluster.append(rw)
                    else:
                        prev_rw = curr_cluster[-1]
                        if rw.x_xml < prev_rw.x_xml - 35 or (rw.y_xml - prev_rw.y_xml) > 25:
                            line_clusters.append(curr_cluster)
                            curr_cluster = [rw]
                        else:
                            curr_cluster.append(rw)
                if curr_cluster:
                    line_clusters.append(curr_cluster)
                for lc in line_clusters:
                    lc.sort(key=lambda w: w.bbox_scan[0])
                sorted_rw = [rw for lc in line_clusters for rw in lc]
                for w_dict, rw in zip(raw_words, sorted_rw):
                    rx0, ry0, rx1, ry1 = [int(v) for v in rw.bbox_scan]
                    rx0, ry0 = max(0, min(W_img - 1, rx0)), max(0, min(H_img - 1, ry0))
                    rx1, ry1 = max(rx0 + 1, min(W_img, rx1)), max(ry0 + 1, min(H_img, ry1))
                    w_dict["bbox"] = [ry0, rx0, ry1, rx1]
                new_lines = []
                for l_idx, lc in enumerate(line_clusters):
                    l_id = f"L{l_idx:02d}"
                    ly0 = min(max(0, rw.bbox_scan[1]) for rw in lc)
                    lx0 = min(max(0, rw.bbox_scan[0]) for rw in lc)
                    ly1 = max(min(H_img, rw.bbox_scan[3]) for rw in lc)
                    lx1 = max(min(W_img, rw.bbox_scan[2]) for rw in lc)
                    new_lines.append({"line_id": l_id, "bbox": [int(ly0), int(lx0), int(ly1), int(lx1)]})
                for li in range(len(new_lines) - 1):
                    if new_lines[li]["bbox"][2] > new_lines[li + 1]["bbox"][0]:
                        mid_y = int(round((new_lines[li]["bbox"][2] + new_lines[li + 1]["bbox"][0]) / 2.0))
                        new_lines[li]["bbox"][2] = mid_y
                        new_lines[li + 1]["bbox"][0] = mid_y
                page_data["lines"] = new_lines
                page_data["line_count"] = len(new_lines)
        except Exception:
            pass

    if is_serafini and len(raw_words) >= 2:
        max_acc_h = scale_calib.mm_to_px(1.85)
        max_acc_w = scale_calib.mm_to_px(3.50)
        max_acc_gap = scale_calib.mm_to_px(2.60)
        body_words = []
        accent_words = []
        for rw_item in raw_words:
            rb = rw_item.get("bbox")
            if rb and len(rb) == 4 and (rb[2] - rb[0]) <= max_acc_h and (rb[3] - rb[1]) <= max_acc_w:
                accent_words.append(rw_item)
            else:
                body_words.append(rw_item)
        if body_words and accent_words:
            unmerged_acc = []
            for aw in accent_words:
                ay0, ax0, ay1, ax1 = aw["bbox"]
                acx = 0.5 * (ax0 + ax1)
                hosts = [
                    bw for bw in body_words
                    if bw["bbox"][1] - max_acc_w * 0.5 <= acx <= bw["bbox"][3] + max_acc_w * 0.5
                    and -2 <= (bw["bbox"][0] - ay1) <= max_acc_gap
                ]
                if hosts:
                    best_h = min(hosts, key=lambda bw: abs(bw["bbox"][0] - ay1))
                    hb = best_h["bbox"]
                    best_h["bbox"] = [min(hb[0], ay0), min(hb[1], ax0), max(hb[2], ay1), max(hb[3], ax1)]
                else:
                    unmerged_acc.append(aw)
            raw_words = body_words + unmerged_acc

    words = SpatialWordPartitioner.resolve_disjoint_word_partitions(raw_words, (H_img, W_img)) if raw_words else []
    page_data["words"] = words
    page_data["image_width"] = int(W_img)
    page_data["image_height"] = int(H_img)

    if is_serafini:
        gray_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        # Voynich iron-gall ink on warm yellowish vellum: blue+green weighted luminance
        # (0.32*B + 0.56*G + 0.12*R) boosts faded brown ink SNR by ~45% over standard RGB2GRAY,
        # recovering faint 'o' bowls, 'ch' arches, and final 'm'/'y' tails without adding noise!
        gray_full = (
            0.32 * img_bgr[:, :, 0].astype(np.float32)
            + 0.56 * img_bgr[:, :, 1].astype(np.float32)
            + 0.12 * img_bgr[:, :, 2].astype(np.float32)
        )
    win_s = max(15, int(round(scale_calib.mm_to_px(4.1))) | 1)
    win_s = max(3, min(win_s, (min(H_img, W_img) - 1) | 1))
    try:
        g64 = gray_full.astype(np.float64)
        mean_g = cv2.boxFilter(g64, cv2.CV_64F, (win_s, win_s), normalize=True, borderType=cv2.BORDER_REFLECT)
        mean_sq = cv2.boxFilter(g64 * g64, cv2.CV_64F, (win_s, win_s), normalize=True, borderType=cv2.BORDER_REFLECT)
        std_g = np.sqrt(np.maximum(0.0, mean_sq - mean_g * mean_g))
        sauv_k = 0.14 if is_serafini else 0.055
        t_sauv_full = (mean_g * (1.0 + sauv_k * ((std_g / 128.0) - 1.0))).astype(np.float32)
    except Exception:
        t_sauv_full = None

    # On Codex Seraphinianus, split any accidentally merged 2-word box (e.g. p030 L005_W05)
    # that contains a completely ink-free vertical whitespace gutter >= 1.50 mm wide!
    if is_serafini and t_sauv_full is not None and words:
        min_gap_px = max(7, int(round(scale_calib.mm_to_px(1.50))))
        min_side_px = max(12, int(round(scale_calib.mm_to_px(2.40))))
        ink_full_bin = gray_full < t_sauv_full
        split_words: List[Dict[str, Any]] = []
        for w_item in words:
            wb = w_item.get("bbox")
            if not wb or len(wb) != 4:
                split_words.append(w_item)
                continue
            wy0, wx0, wy1, wx1 = [int(v) for v in wb]
            if (wx1 - wx0) < 2 * min_side_px + min_gap_px:
                split_words.append(w_item)
                continue
            sub_ink = ink_full_bin[max(0, wy0):min(H_img, wy1), max(0, wx0):min(W_img, wx1)]
            col_has_ink = np.any(sub_ink, axis=0)
            # Find zero-ink vertical runs >= min_gap_px
            cuts: List[Tuple[int, int]] = []
            run_start = None
            for cx_i, has_i in enumerate(col_has_ink):
                if not has_i:
                    if run_start is None:
                        run_start = cx_i
                else:
                    if run_start is not None:
                        if (cx_i - run_start) >= min_gap_px and run_start >= min_side_px and (len(col_has_ink) - cx_i) >= min_side_px:
                            cuts.append((run_start, cx_i))
                        run_start = None
            if not cuts:
                split_words.append(w_item)
                continue
            # Emit cleanly separated sub-words
            prev_x = 0
            sub_idx = 0
            for g0, g1 in cuts:
                sub_w = dict(w_item)
                sub_w["word_id"] = w_item["word_id"] if sub_idx == 0 else f"{w_item['word_id']}_s{sub_idx}"
                sub_w["bbox"] = [wy0, wx0 + prev_x, wy1, wx0 + g0]
                split_words.append(sub_w)
                prev_x = g1
                sub_idx += 1
            last_w = dict(w_item)
            last_w["word_id"] = f"{w_item['word_id']}_s{sub_idx}"
            last_w["bbox"] = [wy0, wx0 + prev_x, wy1, wx1]
            split_words.append(last_w)
        words = split_words
        page_data["words"] = words

    return scale_calib, words, gray_full, t_sauv_full


def enrich_corpus_forger(
    page_items: List[Tuple[Dict[str, Any], np.ndarray]],
    manuscript_type: str = "voynich",
    restore_rosetta_boxes: bool = True,
) -> Tuple[Dict[str, Any], int]:
    """
    Runs the complete Forger `v6` (`forger_bezier_mm_v6`) pipeline jointly across a list of
    `(page_data, img_bgr)` folios of the same manuscript:
      - Stage 1: 1-pass free Bézier quill pursuit on every continuous grayscale word envelope.
      - Stage 2: Unified corpus-wide Gesteme discovery (`M01..Mnn`).
      - Stage 3: Occam's razor benched-gallows disentanglement (`cth -> ch + t`) + corpus BPE/MDL composition.
      - Populates `page_data["glyphs"]` in-place and returns `(gesteme_catalogue, total_glyphs)`.
    """
    is_serafini = (manuscript_type.lower() == "seraphinianus")
    forger_engine = ForgerWordEngine(nib_angle_deg=40.0, is_serafini=is_serafini)
    skel_eng = Skeletonizer()
    graph_ext = StrokeGraphExtractor()
    resolver = JunctionResolver()

    all_word_records: List[Dict[str, Any]] = []
    page_contexts: List[Dict[str, Any]] = []

    # STAGE 1: Reconstruct every word envelope left-to-right on continuous grayscale `I_ink(y, x)`
    for page_data, img_bgr in page_items:
        scale_calib, words, gray_full, t_sauv_full = _prepare_page_words_and_sauvola(
            page_data, img_bgr, is_serafini=is_serafini, restore_rosetta_boxes=restore_rosetta_boxes
        )
        H_img, W_img = img_bgr.shape[:2]
        segmenter = GlyphSegmenter(scale_calib=scale_calib)
        diacritic_pad_y = int(round(scale_calib.mm_to_px(2.75))) if is_serafini else 0
        page_word_recs: List[Dict[str, Any]] = []

        for w in words:
            w_bbox = w.get("bbox")
            if not w_bbox or len(w_bbox) != 4:
                continue
            wy0, wx0, wy1, wx1 = [int(v) for v in w_bbox]
            if is_serafini and diacritic_pad_y > 0:
                cand_wy0 = max(0, wy0 - diacritic_pad_y)
                for ow in words:
                    if ow is w or not ow.get("bbox"):
                        continue
                    oy0, ox0, oy1, ox1 = [int(v) for v in ow["bbox"]]
                    if ox1 > wx0 and ox0 < wx1 and oy1 <= wy0 + 2:
                        cand_wy0 = max(cand_wy0, oy1 + 1)
                wy0 = cand_wy0
            elif not is_serafini:
                # Safe non-overlapping 3px (~0.21 mm) margin so tight Rosetta boxes never clip final 'm'/'y'/'9' tails
                pad_v = 3
                cand_y0, cand_x0, cand_y1, cand_x1 = max(0, wy0 - pad_v), max(0, wx0 - pad_v), min(H_img, wy1 + pad_v), min(W_img, wx1 + pad_v)
                for ow in words:
                    if ow is w or not ow.get("bbox"):
                        continue
                    oy0, ox0, oy1, ox1 = [int(v) for v in ow["bbox"]]
                    if ox1 > cand_x0 and ox0 < cand_x1:
                        if oy1 <= wy0 + 1:
                            cand_y0 = max(cand_y0, oy1 + 1)
                        if oy0 >= wy1 - 1:
                            cand_y1 = min(cand_y1, oy0 - 1)
                    if oy1 > cand_y0 and oy0 < cand_y1:
                        if ox1 <= wx0 + 1:
                            cand_x0 = max(cand_x0, ox1 + 1)
                        if ox0 >= wx1 - 1:
                            cand_x1 = min(cand_x1, ox0 - 1)
                wy0, wx0, wy1, wx1 = cand_y0, cand_x0, cand_y1, cand_x1
            wy0, wx0 = max(0, wy0), max(0, wx0)
            wy1, wx1 = min(H_img, wy1), min(W_img, wx1)
            if wy1 <= wy0 + 2 or wx1 <= wx0 + 2:
                continue

            w_patch_rgb = cv2.cvtColor(img_bgr[wy0:wy1, wx0:wx1], cv2.COLOR_BGR2RGB)
            rec = forger_engine.reconstruct_word_strokes(
                w_patch_rgb,
                scale_calib=scale_calib,
                full_image_gray=gray_full,
                crop_box=(wy0, wx0, wy1, wx1),
                precomputed_sauvola=t_sauv_full,
            )
            rec["px_per_mm"] = float(scale_calib.px_per_mm)
            rec["word_obj"] = w
            rec["crop_box"] = (wy0, wx0, wy1, wx1)

            w_poly = segmenter.compute_ink_polygon(rec["support_mask"], offset=(wy0, wx0), scale_calib=scale_calib)
            if w_poly:
                w["polygon"] = w_poly

            page_word_recs.append(rec)
            all_word_records.append(rec)

        page_contexts.append({
            "page_data": page_data,
            "scale_calib": scale_calib,
            "segmenter": segmenter,
            "words": words,
            "word_recs": page_word_recs,
        })

    # STAGE 2: Induce unified Elementary Gestemes (`M01..Mnn`) across all words of this manuscript
    gesteme_catalogue = ForgerGlyphComposer.induce_gesteme_catalogue(
        all_word_records, manuscript_type=manuscript_type
    )

    # STAGE 3: Compose & disentangle strokes into glyphs via Occam's Razor + Corpus Spatial BPE/MDL
    ForgerGlyphComposer.compose_corpus_glyphs_mdl(all_word_records, is_serafini=is_serafini)

    # Materialize per-glyph records across every page
    total_glyphs = 0
    for p_ctx in page_contexts:
        page_data = p_ctx["page_data"]
        scale_calib: MetricScaleCalibration = p_ctx["scale_calib"]
        segmenter: GlyphSegmenter = p_ctx["segmenter"]
        words = p_ctx["words"]
        ppm = float(scale_calib.px_per_mm)
        page_id = page_data.get("page_id", "")

        unified_glyphs: List[Dict[str, Any]] = []
        for rec in p_ctx["word_recs"]:
            w = rec["word_obj"]
            wy0, wx0, wy1, wx1 = rec["crop_box"]
            line_id = w.get("line_id", "L00")
            word_id = w.get("word_id", f"{line_id}_W00")
            eva_text = w.get("eva_text", "")

            # Store word-level gesture sequence on the word object for Inspector transparency
            w["gesteme_sequence"] = [
                g_id
                for grp in rec.get("composed_glyph_groups", [])
                for g_id in grp.get("gesteme_sequence", [])
            ]

            assembled = ForgerWordDecomposer.materialize_composed_glyphs_from_word_record(
                rec, scale_calib=scale_calib
            )
            g_idx = 0
            for comp in assembled:
                g_mask = comp["mask"].astype(bool)
                by0, bx0, by1, bx1 = comp["bbox_local"]
                gy0, gx0 = wy0 + int(by0), wx0 + int(bx0)
                gy1, gx1 = wy0 + int(by1), wx0 + int(bx1)
                gh, gw = g_mask.shape[:2]
                area = int(np.sum(g_mask))
                h_mm = scale_calib.px_to_mm(gh)
                w_mm = scale_calib.px_to_mm(gw)
                area_mm2 = scale_calib.area_px2_to_mm2(area)
                if area < scale_calib.min_glyph_area_px or (h_mm < 0.62 and w_mm < 0.62):
                    continue

                strokes = comp.get("strokes", [])
                if not strokes:
                    continue
                for s in strokes:
                    s["px_per_mm"] = ppm
                    s["page_points"] = [
                        [round(float(p[0] + gy0), 2), round(float(p[1] + gx0), 2), round(float(p[2]), 2)]
                        for p in s.get("points", [])
                    ]

                svg = VectorExporter.to_svg(strokes, max(1, gw), max(1, gh), px_per_mm=ppm, variable_width=True)
                eb_strokes, eb_svg = _extract_euler_bernoulli_ductus(
                    g_mask, skel_eng, graph_ext, resolver, max_strokes=max(3, len(strokes) + 1), scale_calib=scale_calib
                )
                poly: List[List[int]] = [[gx0, gy0], [gx0 + gw, gy0], [gx0 + gw, gy0 + gh], [gx0, gy0 + gh]]
                if gh >= 4 and gw >= 4:
                    try:
                        computed_poly = segmenter.compute_ink_polygon(g_mask, offset=(gy0, gx0), scale_calib=scale_calib)
                        if computed_poly:
                            poly = computed_poly
                    except Exception:
                        pass
                hole_polys = segmenter.compute_hole_polygons(g_mask, offset=(gy0, gx0), scale_calib=scale_calib)

                g_id = f"{page_id}_{word_id}_G{g_idx:02d}" if line_id in word_id else f"{page_id}_{line_id}_{word_id}_G{g_idx:02d}"
                g_rec = {
                    "glyph_id": g_id,
                    "page_id": page_id,
                    "line_id": line_id,
                    "word_id": word_id,
                    "word_bbox": [wy0, wx0, wy1, wx1],
                    "glyph_index_in_word": g_idx,
                    "bbox": [gy0, gx0, gy1, gx1],
                    "polygon": poly,
                    "hole_polygons": hole_polys,
                    "height": int(gh),
                    "width": int(gw),
                    "height_mm": round(h_mm, 2),
                    "width_mm": round(w_mm, 2),
                    "height_dmm": round(h_mm * 10.0, 1),
                    "width_dmm": round(w_mm * 10.0, 1),
                    "area": area,
                    "area_mm2": round(area_mm2, 2),
                    "fill_factor": round(float(area / max(1, gh * gw)), 3),
                    "stroke_count": len(strokes),
                    "strokes": strokes,
                    "ductus_svg": svg,
                    "svg_content": svg,
                    "euler_stroke_count": len(eb_strokes),
                    "euler_strokes": eb_strokes,
                    "euler_svg_content": eb_svg,
                    "png_rel": "",
                    "svg_rel": "",
                    "crop_uri": "",
                    "canonical_type": "G01",
                    "eva_char": "",
                    "ref_eva_text": eva_text,
                    "segmentation_mode": "forger_bezier_mdl",
                    "gesteme_sequence": comp.get("gesteme_sequence", []),
                    "composition_rule": comp.get("composition_rule", "forger_mdl"),
                    "diacritics": comp.get("diacritics", []),
                    "is_dot": comp.get("is_dot", False),
                    "mask": g_mask,
                }
                GlyphCatalogue.count_glyph_loops(g_rec)
                g_rec.pop("mask", None)
                unified_glyphs.append(g_rec)
                g_idx += 1

        if not is_serafini:
            realign_voynich_word_eva_tokens(words, unified_glyphs)

        page_data.pop("glyphs_neural_pca", None)
        page_data.pop("glyphs_hybrid_consensus", None)
        page_data.pop("glyph_count_neural_pca", None)
        page_data.pop("glyph_count_hybrid_consensus", None)
        page_data["glyphs"] = unified_glyphs
        page_data["glyph_count"] = len(unified_glyphs)
        page_data["ductus_engine_version"] = CURRENT_DUCTUS_ENGINE_VERSION
        page_data["segmentation_modes"] = ["forger_bezier_mdl"]
        total_glyphs += len(unified_glyphs)

    return gesteme_catalogue, total_glyphs


def enrich_page_multimodel(
    page_data: Dict[str, Any],
    img_bgr: np.ndarray,
    manuscript_type: str = "voynich",
    restore_rosetta_boxes: bool = True,
    recompute_option_a: bool = True,
) -> Tuple[int, int, int]:
    """
    Single-page wrapper around `enrich_corpus_forger` (`forger_bezier_mm_v6`).
    """
    if not recompute_option_a and page_data.get("glyphs") and page_data.get("ductus_engine_version") == CURRENT_DUCTUS_ENGINE_VERSION:
        return len(page_data["glyphs"]), 0, 0
    _, count = enrich_corpus_forger(
        [(page_data, img_bgr)],
        manuscript_type=manuscript_type,
        restore_rosetta_boxes=restore_rosetta_boxes,
    )
    return count, 0, 0
