"""Full-Codex Resumable Forger Regeneration Pipeline (225 Voynich + 352 Seraphinianus).

Executes our converged clean-room pipeline across EVERY page of both codices
with atomic per-page checkpointing, streaming memory management, and gentle
multi-worker parallelism:

  Phase 1 (Parallel per-page Stage 1–3):
    - Voynich (225 folios): Folio-agnostic Recto/Verso bleed subtraction (Piste 2)
      + Black Top-Hat + 40° beveled quill Forger Bézier + fixed Euler-Bernoulli.
    - Seraphinianus (352 text pages): Automatic 90° upright redressment + word-gap
      splitting + 2× low-DPI upscaling + Piste 3 plugged-loop recovery + Euler-Bernoulli.
  Phase 2 (Stratified Full-Codex Canonical Alphabet Induction):
    - Draws a balanced stratified sample (up to 12,000 glyphs evenly across ALL
      processed folios/pages) to induce the full-codex Kneedle-Fisher Canonical
      Alphabet (`G01..Gnn`) with 16-D PCA DINOv2 + 48×48 consensus medoids.
  Phase 3 (Parallel Full-Codex Assignment & Closed-Loop Stage 3 Level A + Level B):
    - Assigns every single glyph across all 225 / 352 pages to its best-fitting
      canonical archetype, optimizes `(dx, dy, sx, sy)` + Viterbi DP monotonically,
      and synchronizes exact full-codex frequencies & top-36 cross-folio samples.
  Phase 4 (Explorer & Live Stats Sync):
    - Runs `scripts/build_dynamic_grand_explorer.py --skip-catalogue`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

FULL_CODEX_STAMP = "forger_bezier_mm_v7_neural_ink_v4"
_WORKER_NN_BINARIZER = None


def _get_worker_nn_binarizer():
    global _WORKER_NN_BINARIZER
    if _WORKER_NN_BINARIZER is not None:
        return _WORKER_NN_BINARIZER
    ckpt = ROOT / "data" / "intermediate" / "voynich_ink_unet.pt"
    if ckpt.exists():
        import torch
        from voynich_ductus.ingestion.ink_separation import NeuralHistoricalBinarizer

        torch.set_num_threads(1)
        nn_bin = NeuralHistoricalBinarizer(device="cpu")
        nn_bin.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        nn_bin.net.eval()
        nn_bin.is_trained = True
        _WORKER_NN_BINARIZER = nn_bin
    return _WORKER_NN_BINARIZER


def _phase1_worker(args: Tuple[str, str, bool]) -> Tuple[str, str, int, float, str]:
    """Processes one page through Stage 1–3 (Recto/Verso or 90°/Piste 3 + Forger + Euler-Bernoulli)."""
    jf_str, ms_type, force = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))

    from voynich_ductus.embeddings.multimodel_pipeline import (
        configure_gentle_worker_environment,
        enrich_corpus_forger,
    )
    from voynich_ductus.ingestion.recto_verso_bleed import RectoVersoBleedRemover
    import run_forger_workbench as rfw

    configure_gentle_worker_environment(low_priority=True)
    jf = Path(jf_str)
    pid = jf.stem
    t0 = time.perf_counter()

    try:
        raw_head = jf.read_text(encoding="utf-8")[:1500]
        if not force and f'"ductus_engine_version": "{FULL_CODEX_STAMP}"' in raw_head:
            return (ms_type, pid, -1, 0.0, "skipped")
        pdata = json.loads(jf.read_text(encoding="utf-8"))
    except Exception as exc:
        return (ms_type, pid, 0, 0.0, f"read_err:{exc}")

    words = pdata.get("words", [])
    if not words:
        pdata["ductus_engine_version"] = FULL_CODEX_STAMP
        pdata["glyphs"] = []
        pdata["glyph_count"] = 0
        tmp = jf.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(pdata, ensure_ascii=False), encoding="utf-8")
        tmp.replace(jf)
        return (ms_type, pid, 0, round(time.perf_counter() - t0, 2), "empty")

    img_path = jf.parent / f"{pid}.jpg"
    if not img_path.exists():
        return (ms_type, pid, 0, 0.0, "missing_jpg")
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return (ms_type, pid, 0, 0.0, "unreadable_jpg")

    pdata["page_id"] = pid
    pdata["glyphs"] = []
    pdata["glyph_count"] = 0

    if ms_type == "seraphinianus":
        img_bgr = rfw._normalize_upright_page_orientation(pdata, img_bgr, img_path, ms_type)
        rfw._split_disjoint_serafini_words(pdata, img_bgr)
    elif ms_type == "voynich":
        ppm_v = float(img_bgr.shape[0]) / 225.0
        img_bgr, _rv = RectoVersoBleedRemover().remove_bleed_from_path(img_bgr, img_path, px_per_mm=ppm_v)
        nn_bin = _get_worker_nn_binarizer()
        if nn_bin is not None:
            _p_nn, img_bgr = nn_bin.predict_ink_map(img_bgr)
            nn_png = jf.parent / f"{pid}_neural_ink.png"
            cv2.imwrite(str(nn_png), img_bgr[:, :, 0], [int(cv2.IMWRITE_PNG_COMPRESSION), 9])

    try:
        _gest, n_g = enrich_corpus_forger(
            [(pdata, img_bgr)],
            manuscript_type=ms_type,
            restore_rosetta_boxes=(ms_type == "voynich" and img_bgr.shape[1] >= 2000),
        )
    except Exception as exc:
        return (ms_type, pid, 0, round(time.perf_counter() - t0, 2), f"forger_err:{exc}")

    # Place ductus_engine_version right at top of JSON for fast resume header check
    ordered = {"page_id": pid, "ductus_engine_version": FULL_CODEX_STAMP}
    for k, v in pdata.items():
        if k not in ordered:
            ordered[k] = v
    ordered["glyph_count"] = len(ordered.get("glyphs", []))

    tmp = jf.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ordered, ensure_ascii=False), encoding="utf-8")
    tmp.replace(jf)
    return (ms_type, pid, ordered["glyph_count"], round(time.perf_counter() - t0, 2), "ok")


def _phase3_worker(args: Tuple[str, str, str]) -> Tuple[str, int, Dict[str, int], Dict[str, List[Dict[str, Any]]], Dict[str, float]]:
    """Assigns & runs Closed-Loop Stage 3 Level A + Level B on one page against the full-codex catalogue."""
    jf_str, cat_str, ms_type = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass

    sys.path.insert(0, str(ROOT / "src"))
    from voynich_ductus.clustering.closed_loop_refiner import ClosedLoopStage3Refiner
    from voynich_ductus.embeddings.multimodel_pipeline import configure_gentle_worker_environment

    configure_gentle_worker_environment(low_priority=True)
    jf = Path(jf_str)
    pdata = json.loads(jf.read_text(encoding="utf-8"))
    gs = pdata.get("glyphs", [])
    if not gs:
        return (jf.stem, 0, {}, {}, {"iou_after": 0.0, "viterbi_acc": 0})

    dual_cat = json.loads(Path(cat_str).read_text(encoding="utf-8"))
    alphabet = dual_cat.get("alphabet", [])
    if not alphabet:
        return (jf.stem, len(gs), {}, {}, {"iou_after": 0.0, "viterbi_acc": 0})

    # Seed any unassigned glyph with its closest physical-scale archetype before Level A searches top-10!
    arch_dims = [
        (a["type_id"], max(0.5, float(a.get("mean_height_mm", 2.0))), max(0.5, float(a.get("mean_width_mm", 1.8))), bool(len(a.get("canonical_strokes_mm", [])) == 1 and len(a["canonical_strokes_mm"][0]) <= 1))
        for a in alphabet
        if a.get("canonical_strokes_mm")
    ]
    valid_tids = {t[0] for t in arch_dims}
    for g in gs:
        if g.get("canonical_type") not in valid_tids:
            gh = max(0.5, float(g.get("height_mm", 2.0)))
            gw = max(0.5, float(g.get("width_mm", 1.8)))
            is_dot = bool(g.get("is_dot") or g.get("is_diacritic"))
            best_t = min(
                arch_dims,
                key=lambda ad: (abs(math.log(ad[1] / gh)) + abs(math.log(ad[2] / gw)) + (2.0 if ad[3] != is_dot else 0.0)),
            )[0]
            g["canonical_type"] = best_t

    refiner = ClosedLoopStage3Refiner(reassign_margin=0.04, max_candidates_level_a=12)
    stats = refiner.refine_corpus([(pdata, None)], dual_cat, manuscript_type=ms_type)

    # Save updated page JSON with Stage 3 canonical_type + offsets
    tmp = jf.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(pdata, ensure_ascii=False), encoding="utf-8")
    tmp.replace(jf)

    freqs: Dict[str, int] = {}
    best_samples: Dict[str, List[Dict[str, Any]]] = {}
    for g in pdata.get("glyphs", []):
        tid = g.get("canonical_type")
        if not tid:
            continue
        freqs[tid] = freqs.get(tid, 0) + 1
        # Keep up to 2 highest-IoU sample candidates per archetype per page
        bucket = best_samples.setdefault(tid, [])
        if len(bucket) < 2:
            bucket.append(
                {
                    "glyph_id": g.get("glyph_id", ""),
                    "page_id": jf.stem,
                    "line_id": g.get("line_id", ""),
                    "word_id": g.get("word_id", ""),
                    "bbox": g.get("bbox", [0, 0, 0, 0]),
                    "polygon": g.get("polygon", []),
                    "hole_polygons": g.get("hole_polygons", []),
                    "svg_content": g.get("svg_content", ""),
                    "euler_svg_content": g.get("euler_svg_content", ""),
                    "stage3_iou": float(g.get("stage3_iou", 0.0)),
                }
            )
    return (
        jf.stem,
        len(pdata.get("glyphs", [])),
        freqs,
        best_samples,
        {"iou_after": stats["level_a_mean_iou_after"], "viterbi_acc": stats["level_b_words_accepted"]},
    )


import math


def process_full_manuscript(ms_type: str, workers: int = 2, force: bool = False, sample_cap: int = 10000) -> None:
    from voynich_ductus.clustering.glyph_catalogue import GlyphCatalogue
    from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration

    ms_dir = ROOT / "data" / "processed" / "atlas_dataset" / ms_type
    pages_dir = ms_dir / "pages"
    json_files = sorted(pages_dir.glob("*.json"))
    print(f"\n================ [{ms_type.upper()}] FULL-CODEX REGENERATION ({len(json_files)} pages) ================")

    # --- PHASE 1: Parallel Per-Page Stage 1-3 ---
    t1 = time.time()
    tasks = [(str(jf), ms_type, force) for jf in json_files]
    done = 0
    skipped = 0
    total_g_p1 = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_phase1_worker, t) for t in tasks]
        for fut in as_completed(futs):
            _ms, pid, ng, dt, st = fut.result()
            done += 1
            if st == "skipped":
                skipped += 1
            elif ng > 0:
                total_g_p1 += ng
            if done % 25 == 0 or done == len(tasks):
                print(f"  [Phase 1 {ms_type}] {done}/{len(tasks)} pages (skipped={skipped}, new_glyphs={total_g_p1}, last={pid}:{st} {dt}s)")
    print(f"  [Phase 1 {ms_type}] Completed in {time.time() - t1:.1f}s.")

    # --- PHASE 2: Stratified Full-Codex Canonical Alphabet Induction ---
    t2 = time.time()
    print(f"  [Phase 2 {ms_type}] Sampling up to {sample_cap} glyphs evenly across ALL {len(json_files)} pages for DINOv2 + Kneedle-Fisher induction...")
    per_page_quota = max(25, sample_cap // max(1, len(json_files)))
    sampled_glyphs: List[Dict[str, Any]] = []
    active_pages: List[Path] = []
    rng = np.random.RandomState(42)

    for jf in json_files:
        pd = json.loads(jf.read_text(encoding="utf-8"))
        gs = pd.get("glyphs", [])
        if not gs:
            continue
        active_pages.append(jf)
        if len(gs) <= per_page_quota:
            pick = gs
        else:
            idxs = np.sort(rng.choice(len(gs), size=per_page_quota, replace=False))
            pick = [gs[int(i)] for i in idxs]
        for g in pick:
            g["corpus_type"] = ms_type
            sampled_glyphs.append(g)

    print(f"  [Phase 2 {ms_type}] Collected {len(sampled_glyphs)} stratified glyphs across {len(active_pages)} active pages.")
    scale_calib = MetricScaleCalibration(manuscript_type=ms_type)
    cat_builder = GlyphCatalogue(target_alphabet_size=None)
    dual_cat = cat_builder.build_dual_catalogues(sampled_glyphs, corpus_type=ms_type, scale_calib=scale_calib)
    dual_cat["indexed_pages_count"] = len(active_pages)
    dual_cat["ductus_engine_version"] = FULL_CODEX_STAMP
    cat_path = ms_dir / f"{ms_type}_alphabet_catalogue.json"
    cat_builder.export_catalogue_json(dual_cat, cat_path)
    print(f"  [Phase 2 {ms_type}] Induced {dual_cat['canonical_alphabet_size']} Canonical Archetypes in {time.time() - t2:.1f}s.")

    # --- PHASE 3: Parallel Full-Codex Closed-Loop Assignment & Registration ---
    t3 = time.time()
    print(f"  [Phase 3 {ms_type}] Running Closed-Loop Stage 3 (Level A + Level B) across all {len(active_pages)} active pages...")
    global_freqs: Dict[str, int] = {}
    global_samples: Dict[str, List[Dict[str, Any]]] = {}
    total_final_glyphs = 0
    total_viterbi = 0
    iou_vals: List[float] = []

    p3_tasks = [(str(jf), str(cat_path), ms_type) for jf in active_pages]
    done3 = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_phase3_worker, t) for t in p3_tasks]
        for fut in as_completed(futs):
            pid, ng, freqs, b_samps, st3 = fut.result()
            done3 += 1
            total_final_glyphs += ng
            total_viterbi += int(st3["viterbi_acc"])
            if st3["iou_after"] > 0:
                iou_vals.append(float(st3["iou_after"]))
            for tid, c in freqs.items():
                global_freqs[tid] = global_freqs.get(tid, 0) + c
            for tid, lst in b_samps.items():
                global_samples.setdefault(tid, []).extend(lst)
            if done3 % 40 == 0 or done3 == len(p3_tasks):
                print(f"  [Phase 3 {ms_type}] {done3}/{len(p3_tasks)} pages assigned (total_glyphs={total_final_glyphs:,}, viterbi={total_viterbi})")

    # Synchronize exact full-codex frequencies & top-36 cross-folio samples into catalogue
    dual_cat["total_glyphs"] = total_final_glyphs
    dual_cat["indexed_pages_count"] = len(active_pages)
    for entry in dual_cat.get("alphabet", []):
        tid = entry["type_id"]
        cnt = global_freqs.get(tid, 0)
        entry["frequency"] = cnt
        entry["percentage"] = round(100.0 * cnt / max(1, total_final_glyphs), 2)
        cands = sorted(global_samples.get(tid, []), key=lambda x: -x.get("stage3_iou", 0.0))
        if cands:
            entry["sample_instances"] = cands[:36]
    dual_cat["alphabet"].sort(key=lambda e: -e.get("frequency", 0))
    for rk, e in enumerate(dual_cat["alphabet"], 1):
        e["rank"] = rk
    dual_cat["closed_loop_stats"] = {
        "full_codex_pages": len(active_pages),
        "full_codex_glyphs": total_final_glyphs,
        "mean_level_a_iou_pct": round(float(np.mean(iou_vals)), 2) if iou_vals else 0.0,
        "level_b_words_accepted": total_viterbi,
    }
    cat_builder.export_catalogue_json(dual_cat, cat_path)
    print(
        f"  [Phase 3 {ms_type}] Completed in {time.time() - t3:.1f}s -> "
        f"{total_final_glyphs:,} total glyphs, {len(dual_cat['alphabet'])} archetypes, "
        f"mean Level A IoU={dual_cat['closed_loop_stats']['mean_level_a_iou_pct']:.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-Codex Resumable Forger Pipeline")
    parser.add_argument("--workers", type=int, default=2, help="Number of gentle parallel workers (default: 2)")
    parser.add_argument("--force", action="store_true", help="Reprocess even pages already stamped with FULL_CODEX_STAMP")
    parser.add_argument("--manuscript", choices=["voynich", "seraphinianus", "both"], default="both")
    args = parser.parse_args()

    if args.manuscript in ("voynich", "both"):
        process_full_manuscript("voynich", workers=args.workers, force=args.force)
    if args.manuscript in ("seraphinianus", "both"):
        process_full_manuscript("seraphinianus", workers=args.workers, force=args.force)

    print("\n[*] Rebuilding Grand Glyph Explorer HTML & Live README statistics...")
    import subprocess
    subprocess.run(
        [sys.executable, "-u", str(ROOT / "scripts" / "build_dynamic_grand_explorer.py"), "--skip-catalogue"],
        check=True,
    )
    print("[✓] Full-Codex Regeneration & Explorer Sync COMPLETE!")


if __name__ == "__main__":
    main()
