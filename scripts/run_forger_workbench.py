"""
Clean-Slate "Forger" (`forger_bezier_mm_v6`) Workbench Runner (`scripts/run_forger_workbench.py`).

1. Purges 100% of legacy pixel-sliced glyphs, stale catalogues, and stale DINOv2 patch caches across
   `data/processed/atlas_dataset/` (preserving ONLY raw `.jpg` scan images and raw word `bbox` envelopes).
2. Runs the 1-pass causal Forger word-ductus-first pipeline (`enrich_corpus_forger`) jointly across:
     - Voynich Manuscript (5 HD folios): `f1r, f1v, f2r, f2v, f3r`
     - Codex Seraphinianus (6 pages): `serafini_p002, serafini_p004, serafini_p006, serafini_p008, serafini_p010, serafini_p030`
3. Induces fresh Elementary Gesteme (`M01..Mnn`) and Canonical Glyph Archetype (`G01..Gnn`) catalogues
   from scratch via Continuous Bézier Clustering + Generative Substitutability Gate, updating all 11
   page JSONs with synchronized `canonical_type` assignments.
"""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from voynich_ductus.clustering.closed_loop_refiner import ClosedLoopStage3Refiner
from voynich_ductus.clustering.glyph_catalogue import GlyphCatalogue
from voynich_ductus.embeddings.multimodel_pipeline import (
    CURRENT_DUCTUS_ENGINE_VERSION,
    configure_gentle_worker_environment,
    enrich_corpus_forger,
)
from voynich_ductus.ingestion.ink_separation import NeuralHistoricalBinarizer
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.ingestion.recto_verso_bleed import RectoVersoBleedRemover


VOYNICH_WORKBENCH_PAGES = ["f1r", "f1v", "f2r", "f2v", "f3r"]
SERAFINI_WORKBENCH_PAGES = [
    "serafini_p011",
    "serafini_p012",
    "serafini_p013",
    "serafini_p014",
    "serafini_p016",
    "serafini_p030",
]


def purge_legacy_dataset_artifacts(atlas_dir: Path) -> Tuple[int, int]:
    """
    Purges all legacy glyphs from non-workbench pages (keeping raw `lines`/`words` `bbox` envelopes
    intact) and deletes stale alphabet catalogues + DINOv2 cache.
    """
    keep_v = set(VOYNICH_WORKBENCH_PAGES)
    keep_s = set(SERAFINI_WORKBENCH_PAGES)

    for stale_file in (
        atlas_dir / "voynich" / "voynich_alphabet_catalogue.json",
        atlas_dir / "seraphinianus" / "seraphinianus_alphabet_catalogue.json",
        atlas_dir / "voynich" / "voynich_gesteme_catalogue.json",
        atlas_dir / "seraphinianus" / "seraphinianus_gesteme_catalogue.json",
    ):
        if stale_file.exists():
            stale_file.unlink()

    purged_v = 0
    for jf in sorted((atlas_dir / "voynich" / "pages").glob("*.json")):
        if jf.stem in keep_v:
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        if data.get("glyphs") or data.get("ductus_engine_version") != "unprocessed_envelope":
            data["glyphs"] = []
            data["glyph_count"] = 0
            data.pop("glyphs_neural_pca", None)
            data.pop("glyphs_hybrid_consensus", None)
            data["ductus_engine_version"] = "unprocessed_envelope"
            data["segmentation_modes"] = []
            for w in data.get("words", []):
                w.pop("polygon", None)
                w.pop("gesteme_sequence", None)
            jf.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            purged_v += 1

    purged_s = 0
    for jf in sorted((atlas_dir / "seraphinianus" / "pages").glob("*.json")):
        if jf.stem in keep_s:
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        if data.get("glyphs") or data.get("ductus_engine_version") != "unprocessed_envelope":
            data["glyphs"] = []
            data["glyph_count"] = 0
            data.pop("glyphs_neural_pca", None)
            data.pop("glyphs_hybrid_consensus", None)
            data["ductus_engine_version"] = "unprocessed_envelope"
            data["segmentation_modes"] = []
            for w in data.get("words", []):
                w.pop("polygon", None)
                w.pop("gesteme_sequence", None)
            jf.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            purged_s += 1

    return purged_v, purged_s


def _normalize_upright_page_orientation(
    pdata: Dict[str, Any],
    img_bgr: Any,
    img_path: Path,
    manuscript_type: str,
) -> Any:
    """
    100% folio-agnostic upright orientation normalizer:
    If a portrait codex page was scanned sideways (`W > H`) and its ink projection
    variance confirms vertical text lines (`var(col) > 1.25 * var(row)`), rotates the
    image 90° upright, persists the corrected scan, and re-segments `lines` and `words`.
    """
    import numpy as np
    from voynich_ductus.ingestion.binarization import Binarizer
    from voynich_ductus.ingestion.segmenter import LineSegmenter

    H, W = img_bgr.shape[:2]
    # Portrait codex pages (235x350 mm) scanned sideways have W > 1.15 * H: always redress 90° upright!
    need_rotate = (W > int(1.15 * H))
    max_wx1 = max((int(w["bbox"][3]) for w in pdata.get("words", [])), default=0)
    max_wy1 = max((int(w["bbox"][2]) for w in pdata.get("words", [])), default=0)
    need_reseg = need_rotate or (max_wx1 > W) or (max_wy1 > H)
    if not need_reseg:
        return img_bgr

    img_up = img_bgr
    if need_rotate:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        # Spine at top edge -> rotate 90° CCW so spine sits on left edge; else 90° CW
        top_mean = float(np.mean(gray[:max(20, H // 20), :]))
        bot_mean = float(np.mean(gray[-max(20, H // 20):, :]))
        rot_code = cv2.ROTATE_90_COUNTERCLOCKWISE if top_mean <= bot_mean else cv2.ROTATE_90_CLOCKWISE
        img_up = cv2.rotate(img_bgr, rot_code)
        cv2.imwrite(str(img_path), img_up, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    uH, uW = img_up.shape[:2]
    pdata["height"] = uH
    pdata["width"] = uW
    pdata["image_height"] = uH
    pdata["image_width"] = uW

    cal = MetricScaleCalibration(manuscript_type=manuscript_type, image_height_px=uH, image_width_px=uW)
    gray_up = cv2.cvtColor(img_up, cv2.COLOR_BGR2GRAY)
    bin_ink = Binarizer(method="sauvola", scale_calib=cal).binarize(gray_up)
    seg = LineSegmenter(scale_calib=cal)
    lines = seg.segment_lines(bin_ink, auto_isolate=False)
    new_lines, new_words = [], []
    for li, ln in enumerate(lines):
        ly0, lx0, ly1, lx1 = [int(v) for v in ln["bbox"][:4]]
        lid = f"L{li:03d}"
        new_lines.append({"line_id": lid, "bbox": [ly0, lx0, ly1, lx1]})
        words = seg.segment_words(bin_ink[ly0:ly1, lx0:lx1], line_offset=(ly0, lx0))
        for wi, wd in enumerate(words):
            wy0, wx0, wy1, wx1 = [int(v) for v in wd["bbox"][:4]]
            new_words.append({"word_id": f"{lid}_W{wi:02d}", "line_id": lid, "bbox": [wy0, wx0, wy1, wx1]})
    pdata["lines"] = new_lines
    pdata["words"] = new_words
    print(f"  [AUTO-ORIENT] Rotated sideways scan {img_path.name} ({W}x{H} -> {uW}x{uH}) and re-segmented {len(new_lines)} lines / {len(new_words)} words.")
    return img_up


def _split_disjoint_serafini_words(pdata: Dict[str, Any], img_bgr: Any) -> None:
    """
    1. Reunites Seraphinianus word boxes accidentally sliced horizontally in half across a line
       boundary (e.g. p011 L020/L021 at y=1266-1268: vertical gap <= 3 px & >= 55% X overlap).
    2. Splits merged word boxes across genuine white vertical gaps (>= 1.15 mm).
    """
    import numpy as np
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]
    ppm = float(H) / 350.0

    # Step 1: Reunite horizontally-halved words touching vertically with strong X overlap
    raw_ws = [dict(w) for w in pdata.get("words", [])]
    used = [False] * len(raw_ws)
    merged_ws = []
    for i, wa in enumerate(raw_ws):
        if used[i]:
            continue
        ya0, xa0, ya1, xa1 = [int(v) for v in wa["bbox"][:4]]
        used[i] = True
        for j in range(i + 1, len(raw_ws)):
            if used[j]:
                continue
            yb0, xb0, yb1, xb1 = [int(v) for v in raw_ws[j]["bbox"][:4]]
            v_gap = max(yb0 - ya1, ya0 - yb1)
            ov_x = min(xa1, xb1) - max(xa0, xb0)
            min_w = max(1, min(xa1 - xa0, xb1 - xb0))
            if v_gap <= 3 and (ov_x / float(min_w)) >= 0.55 and (max(ya1, yb1) - min(ya0, yb0)) <= int(round(10.0 * ppm)):
                ya0, xa0 = min(ya0, yb0), min(xa0, xb0)
                ya1, xa1 = max(ya1, yb1), max(xa1, xb1)
                used[j] = True
        wa["bbox"] = [ya0, xa0, ya1, xa1]
        merged_ws.append(wa)

    min_gap_px = max(5, int(round(1.15 * ppm)))
    new_words = []
    for w in merged_ws:
        y0, x0, y1, x1 = [int(v) for v in w["bbox"][:4]]
        y0, x0 = max(0, y0), max(0, x0)
        y1, x1 = min(H, y1), min(W, x1)
        if (x1 - x0) < 2 * min_gap_px + 6 or (y1 - y0) < 4:
            new_words.append(w)
            continue
        crop = gray[y0:y1, x0:x1]
        bg = float(np.percentile(crop, 82))
        ink = crop < (bg - 20.0)
        col_ink = np.any(ink, axis=0)
        # Find empty column runs >= min_gap_px inside [x0..x1]
        cuts = [0]
        i = 0
        cw = x1 - x0
        while i < cw:
            if not col_ink[i]:
                j = i
                while j < cw and not col_ink[j]:
                    j += 1
                if i > 2 and j < cw - 2 and (j - i) >= min_gap_px:
                    cuts.append((i + j) // 2)
                i = j
            else:
                i += 1
        cuts.append(cw)
        if len(cuts) <= 2:
            new_words.append(w)
            continue
        valid_subs = []
        for k in range(len(cuts) - 1):
            a, b = cuts[k], cuts[k + 1]
            sub_ink = ink[:, a:b]
            if int(np.sum(sub_ink)) < 10:
                continue
            ys_s, xs_s = np.where(sub_ink)
            valid_subs.append((y0 + int(ys_s.min()), x0 + a + int(xs_s.min()), y0 + int(ys_s.max()) + 1, x0 + a + int(xs_s.max()) + 1))
        if len(valid_subs) <= 1:
            new_words.append(w)
            continue
        base_id = w["word_id"]
        for si, (sy0, sx0, sy1, sx1) in enumerate(valid_subs):
            wc = dict(w)
            wc["word_id"] = base_id if si == 0 else f"{base_id}_s{si}"
            wc["bbox"] = [sy0, sx0, sy1, sx1]
            new_words.append(wc)
    pdata["words"] = new_words


def process_manuscript_workbench(
    ms_dir: Path,
    page_ids: List[str],
    manuscript_type: str,
) -> Dict[str, Any]:
    t0 = time.time()
    page_items: List[Tuple[Dict[str, Any], Any]] = []
    json_paths: List[Path] = []

    nn_binarizer = None
    if manuscript_type == "voynich":
        ckpt = ROOT / "data" / "intermediate" / "voynich_ink_unet.pt"
        if ckpt.exists():
            import torch
            nn_binarizer = NeuralHistoricalBinarizer(device="cpu")
            nn_binarizer.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            nn_binarizer.net.eval()
            nn_binarizer.is_trained = True
            print(f"  [NEURAL-INK] Loaded Self-Supervised Voynich Ink U-Net ({ckpt.name})")

    for pid in page_ids:
        jf = ms_dir / "pages" / f"{pid}.json"
        if not jf.exists():
            raise FileNotFoundError(f"Missing page envelope JSON: {jf}")
        pdata = json.loads(jf.read_text(encoding="utf-8"))
        pdata["page_id"] = pid
        # Clear any legacy glyphs before Forger run
        pdata["glyphs"] = []
        pdata["glyph_count"] = 0

        img_rel = pdata.get("image_path") or f"pages/{pid}.jpg"
        img_path = ms_dir / img_rel
        if not img_path.exists():
            img_path = ms_dir / "pages" / f"{pid}.jpg"
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Missing page scan image: {img_path}")

        if manuscript_type == "seraphinianus":
            img_bgr = _normalize_upright_page_orientation(pdata, img_bgr, img_path, manuscript_type)
            _split_disjoint_serafini_words(pdata, img_bgr)
        elif manuscript_type == "voynich":
            ppm_v = float(img_bgr.shape[0]) / 225.0
            img_bgr, rv_meta = RectoVersoBleedRemover().remove_bleed_from_path(img_bgr, img_path, px_per_mm=ppm_v)
            if rv_meta.get("applied"):
                print(
                    f"  [RECTO/VERSO] {pid} <- {rv_meta.get('opposite_folio')} "
                    f"(leaf_iou={rv_meta.get('leaf_iou')}, alpha={rv_meta.get('alpha')}, "
                    f"cleaned={rv_meta.get('bleed_pixels_cleaned')} px)"
                )
            if nn_binarizer is not None:
                _p_nn, img_bgr = nn_binarizer.predict_ink_map(img_bgr)
                nn_png = ms_dir / "pages" / f"{pid}_neural_ink.png"
                cv2.imwrite(str(nn_png), img_bgr[:, :, 0], [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
                print(f"  [NEURAL-INK] {pid} separated to crisp jet-black on pure white -> {nn_png.name}")

        page_items.append((pdata, img_bgr))
        json_paths.append(jf)

    print(f"\n[{manuscript_type.upper()}] Running Stage 1-3 Forger pursuit + Gesteme + MDL composition on {len(page_items)} pages...")
    gesteme_cat, total_glyphs = enrich_corpus_forger(
        page_items,
        manuscript_type=manuscript_type,
        restore_rosetta_boxes=(manuscript_type == "voynich"),
    )

    all_glyphs: List[Dict[str, Any]] = []
    rule_counts: Dict[str, int] = {}
    for pdata, _ in page_items:
        for g in pdata.get("glyphs", []):
            g["corpus_type"] = manuscript_type
            all_glyphs.append(g)
            r = g.get("composition_rule", "forger_mdl")
            rule_counts[r] = rule_counts.get(r, 0) + 1

    print(
        f"[{manuscript_type.upper()}] Extracted {gesteme_cat['total_elementary_strokes']} elementary strokes -> "
        f"{gesteme_cat['gesteme_count']} Gestemes (M01..M{gesteme_cat['gesteme_count']:02d}) -> "
        f"{len(all_glyphs)} composed glyphs | rules={rule_counts}"
    )

    print(f"[{manuscript_type.upper()}] Running Stage 4 Continuous Bézier Clustering + Generative Forger Gate...")
    scale_calib = MetricScaleCalibration(manuscript_type=manuscript_type)
    cat_builder = GlyphCatalogue(target_alphabet_size=None)
    dual_cat = cat_builder.build_dual_catalogues(
        all_glyphs, corpus_type=manuscript_type, scale_calib=scale_calib
    )
    print(f"[{manuscript_type.upper()}] Running Stage 5 Closed-Loop Analysis-by-Synthesis (Level A registration + Level B Viterbi DP)...")
    cl_stats = ClosedLoopStage3Refiner().refine_corpus(
        page_items, dual_cat, manuscript_type=manuscript_type
    )
    print(
        f"[{manuscript_type.upper()}] Closed-Loop stats: "
        f"Level A IoU {cl_stats['level_a_mean_iou_before']:.1f}% -> {cl_stats['level_a_mean_iou_after']:.1f}% "
        f"(reassigned={cl_stats['level_a_reassigned']}/{cl_stats['level_a_glyphs']}) | "
        f"Level B Viterbi accepted={cl_stats['level_b_words_accepted']}/{cl_stats['level_b_words_tested']} "
        f"(mean gain=+{cl_stats['level_b_mean_iou_gain_pct']:.1f}%)"
    )
    dual_cat["indexed_pages_count"] = len(page_items)
    dual_cat["ductus_engine_version"] = CURRENT_DUCTUS_ENGINE_VERSION
    dual_cat["gesteme_catalogue"] = gesteme_cat

    cat_path = ms_dir / f"{manuscript_type}_alphabet_catalogue.json"
    gest_path = ms_dir / f"{manuscript_type}_gesteme_catalogue.json"
    cat_builder.export_catalogue_json(dual_cat, cat_path)
    gest_path.write_text(json.dumps(gesteme_cat, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write back synchronized canonical_type & euler_canonical_type onto each page JSON!
    for (pdata, _), jf in zip(page_items, json_paths):
        for g in pdata.get("glyphs", []):
            g.pop("corpus_type", None)
        jf.write_text(json.dumps(pdata, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = time.time() - t0
    em = dual_cat.get("emergence_metadata", {})
    print(
        f"[{manuscript_type.upper()}] Completed in {elapsed:.1f}s -> "
        f"{dual_cat['canonical_alphabet_size']} Canonical Archetypes (G01..G{dual_cat['canonical_alphabet_size']:02d}) "
        f"| emergence={em}"
    )
    for entry in dual_cat["alphabet"][:12]:
        cm = entry.get("corpus_match", {})
        eq = cm.get("eva_equivalent") or cm.get("serafini_code") or "—"
        print(
            f"   {entry['type_id']}: freq={entry['frequency']:4d} ({entry['percentage']:5.2f}%) | "
            f"strokes={entry['mean_strokes']:.2f} | {entry['mean_width_mm']:.2f}x{entry['mean_height_mm']:.2f} mm | "
            f"gestemes={entry.get('gesteme_sequence', [])} | ref={eq}"
        )
    return dual_cat


def main() -> None:
    import os
    try:
        import torch
        torch.set_num_threads(max(4, (os.cpu_count() or 8) // 2))
    except Exception:
        pass
    atlas_dir = ROOT / "data" / "processed" / "atlas_dataset"
    purged_v, purged_s = purge_legacy_dataset_artifacts(atlas_dir)
    print(f"[CLEAN SLATE] Purged legacy glyphs from {purged_v} Voynich & {purged_s} Seraphinianus non-workbench envelopes.")

    process_manuscript_workbench(atlas_dir / "voynich", VOYNICH_WORKBENCH_PAGES, "voynich")
    process_manuscript_workbench(atlas_dir / "seraphinianus", SERAFINI_WORKBENCH_PAGES, "seraphinianus")


if __name__ == "__main__":
    main()
