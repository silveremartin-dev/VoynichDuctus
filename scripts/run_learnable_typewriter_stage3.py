"""Direct `ysig/learnable-typewriter` Stage 3 Inference Engine for VoynichDuctus Explorer.

Runs trained `model_best.pth` checkpoints directly on segmented manuscript lines,
predicts whole-glyph sprite IDs and exact `(cx, cy)` placements, vectorizes every
learned sprite into physical millimeters (`LearnableTypewriterAlphabetBuilder`),
and writes `lt_stage3_placements` into each page JSON + exports `<ms>_lt_catalogue.json`
for seamless rendering inside `grand_glyph_explorer.html` Mode 3 (`Canonical Gxx`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data/intermediate/external_learnable_typewriter"))

OmegaConf.register_new_resolver("eval", eval, replace=True)

from export_learnable_typewriter_datasets import (
    _clean_seraphinianus_strip,
    _group_words_into_strict_lines,
    _resize_to_target_height,
)
from learnable_typewriter.typewriter.model import LearnableTypewriter
from voynich_ductus.clustering.learnable_typewriter_alphabet import LearnableTypewriterAlphabetBuilder

ATLAS_DIR = ROOT / "data/processed/atlas_dataset"
MODELS_DIR = ROOT / "data/intermediate/learnable_typewriter_models"

DEFAULT_VOYNICH_PAGES = ["f1r", "f1v", "f2r", "f2v", "f3r", "f3v", "f4r", "f4v", "f5r", "f5v"]
DEFAULT_SERAFINI_PAGES = [
    "serafini_p011",
    "serafini_p012",
    "serafini_p013",
    "serafini_p014",
    "serafini_p015",
    "serafini_p016",
]


_WORKER_CTX: Dict[str, Any] = {}


def _init_lt_worker(manuscript: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
    ext_dir = MODELS_DIR / f"{manuscript}_extracted"
    pth = ext_dir / "model_best.pth"
    png_masks = ext_dir / "best_masks.png"
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    model = LearnableTypewriter(ckpt["model_cfg"], ckpt.get("transcribe"))
    model.load_state_dict(ckpt["model_state"])
    model.to("cpu")
    model.eval()
    n_sprites = int(ckpt["model_cfg"]["sprites"]["n"])
    builder = LearnableTypewriterAlphabetBuilder()
    lt_cat = builder.build_catalogue_from_sprite_sheet(png_masks, manuscript_type=manuscript)
    by_grid_idx = {a["sprite_grid_index"]: a for a in lt_cat["alphabet"]}
    raw_tiles = builder.slice_sprite_grid(png_masks)
    tile_centroids: Dict[int, tuple] = {}
    for g_idx, tile in enumerate(raw_tiles):
        ys_t, xs_t = np.where(tile > 80)
        tile_centroids[g_idx] = (float(np.mean(xs_t)), float(np.mean(ys_t))) if len(ys_t) >= 8 else (22.0, 28.0)
    _WORKER_CTX.update({
        "ms": manuscript,
        "model": model,
        "n_sprites": n_sprites,
        "by_grid_idx": by_grid_idx,
        "tile_centroids": tile_centroids,
    })


@torch.no_grad()
def _process_one_page_worker(pid: str) -> Tuple[str, Dict[str, int]]:
    ctx = _WORKER_CTX
    manuscript = ctx["ms"]
    model = ctx["model"]
    n_sprites = ctx["n_sprites"]
    by_grid_idx = ctx["by_grid_idx"]
    tile_centroids = ctx["tile_centroids"]
    is_voynich = manuscript == "voynich"
    folio_h_mm = 225.0 if is_voynich else 350.0
    line_h_mm = 4.6 if is_voynich else 5.6
    pages_dir = ATLAS_DIR / manuscript / "pages"
    jf = pages_dir / f"{pid}.json"
    if not jf.exists():
        return pid, {}
    pdata = json.loads(jf.read_text(encoding="utf-8"))
    if is_voynich:
        nn_png = pages_dir / f"{pid}_neural_ink.png"
        img_bgr = cv2.cvtColor(cv2.imread(str(nn_png), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR) if nn_png.exists() else cv2.imread(str(pages_dir / f"{pid}.jpg"))
    else:
        img_bgr = cv2.imread(str(pages_dir / f"{pid}.jpg"))
    if img_bgr is None:
        return pid, {}

    H, W = img_bgr.shape[:2]
    ppm = H / folio_h_mm
    max_lh_px = int((9.5 if is_voynich else 11.0) * ppm)
    raw_boxes = []
    for ln in pdata.get("lines", []):
        bb = ln.get("bbox")
        if not bb or len(bb) < 4:
            continue
        ly0, lx0, ly1, lx1 = [int(v) for v in bb[:4]]
        if not (int(1.5 * ppm) <= (ly1 - ly0) <= max_lh_px) or (lx1 - lx0) < int(4.0 * ppm):
            continue
        raw_boxes.append((max(0, ly0 - 4), max(0, lx0 - 6), min(H, ly1 + 4), min(W, lx1 + 6)))
    raw_boxes.sort(key=lambda b: -(b[3] - b[1]))
    boxes = []
    for b in raw_boxes:
        by0, bx0, by1, bx1 = b
        b_area = max(1, (by1 - by0) * (bx1 - bx0))
        if not any((max(0, min(by1, kb[2]) - max(by0, kb[0])) * max(0, min(bx1, kb[3]) - max(bx0, kb[1]))) / float(b_area) >= 0.70 for kb in boxes):
            boxes.append(b)
    boxes.sort(key=lambda b: (b[0], b[1]))
    if not boxes:
        boxes = _group_words_into_strict_lines(pdata.get("words", []), ppm=ppm, img_h=H, img_w=W)

    placements: List[Dict[str, Any]] = []
    p_freqs: Dict[str, int] = {}
    for l_idx, (y0, x0, y1, x1) in enumerate(boxes):
        crop = img_bgr[y0:y1, x0:x1]
        if not is_voynich:
            crop = _clean_seraphinianus_strip(crop)
            if crop is None:
                continue
        res = _resize_to_target_height(crop, target_h=64)
        rh, rw = res.shape[:2]
        pad_w = (16 - (rw % 16)) % 16
        res_p = cv2.copyMakeBorder(res, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(255, 255, 255)) if pad_w > 0 else res
        x_t = torch.from_numpy(res_p[:, :, ::-1].copy()).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        out = model.predict_cell_per_cell({"x": x_t}, return_params=False)

        logits_t = out["logits"].detach().cpu()
        sp_dim = next((d for d, sz in enumerate(logits_t.shape) if sz in (n_sprites, n_sprites + 1)), -1)
        sel = np.atleast_1d(logits_t.argmax(dim=sp_dim).reshape(-1).numpy())
        raw_masks = out["tsf_masks"]
        if isinstance(raw_masks, list):
            m_list = [t.squeeze().cpu().numpy() for t in raw_masks]
            masks = m_list[0] if (len(m_list) == 1 and m_list[0].ndim == 3) else np.stack(m_list, axis=0)
        else:
            masks = raw_masks.squeeze().cpu().numpy()
        if masks.ndim == 2:
            masks = masks[None, :, :]

        n_cells = min(len(sel), masks.shape[0])
        cell_stride = res_p.shape[1] / float(max(1, n_cells))
        scale_x = (x1 - x0) / float(max(1, rw))
        scale_y = (y1 - y0) / 64.0
        win_w = masks.shape[-1]
        s_px_per_mm = (y1 - y0) / line_h_mm

        for ci in range(n_cells):
            sid = int(sel[ci])
            if sid < 0 or sid >= n_sprites:
                continue
            arch = by_grid_idx.get(sid)
            if not arch:
                continue
            m = masks[ci, 0] if masks.ndim == 4 else masks[ci]
            ys_m, xs_m = np.where(m > 0.35)
            if len(ys_m) < 12:
                continue
            tcx, tcy = tile_centroids.get(sid, (22.0, 28.0))
            cell_cx_64 = (ci + 0.5) * cell_stride + (float(np.mean(xs_m)) - 0.5 * win_w) - (tcx - 22.0)
            cell_cy_64 = float(np.mean(ys_m)) - (tcy - 28.0)
            if cell_cx_64 < -12 or cell_cx_64 > rw + 12:
                continue
            px_cx = round(x0 + cell_cx_64 * scale_x, 1)
            px_cy = round(y0 + cell_cy_64 * scale_y, 1)
            matched_wid = None
            for w_obj in pdata.get("words", []):
                wb = w_obj.get("bbox")
                if wb and len(wb) >= 4 and (wb[0] - 6) <= px_cy <= (wb[2] + 6) and (wb[1] - 6) <= px_cx <= (wb[3] + 6):
                    matched_wid = w_obj.get("word_id")
                    break
            tid = arch["type_id"]
            placements.append({
                "type_id": tid,
                "cx_px": px_cx,
                "cy_px": px_cy,
                "s_px_per_mm": round(s_px_per_mm, 3),
                "line_idx": l_idx,
                "word_id": matched_wid,
            })
            p_freqs[tid] = p_freqs.get(tid, 0) + 1

    by_word: Dict[str, List[Dict[str, Any]]] = {}
    for pl in placements:
        wid = pl.get("word_id")
        if wid:
            by_word.setdefault(wid, []).append(pl)
    for w_obj in pdata.get("words", []):
        w_pls = sorted(by_word.get(w_obj.get("word_id"), []), key=lambda p: p["cx_px"])
        w_obj["lt_sequence"] = [p["type_id"] for p in w_pls]

    pdata["lt_stage3_placements"] = placements
    pdata["lt_stage3_count"] = len(placements)
    tmp = jf.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(pdata, ensure_ascii=False), encoding="utf-8")
    tmp.replace(jf)
    return pid, p_freqs


@torch.no_grad()
def run_manuscript_lt_stage3(manuscript: str, page_ids: List[str], workers: int = 1) -> Dict[str, Any]:
    t0 = time.time()
    ext_dir = MODELS_DIR / f"{manuscript}_extracted"
    png_masks = ext_dir / "best_masks.png"
    builder = LearnableTypewriterAlphabetBuilder()
    lt_cat = builder.build_catalogue_from_sprite_sheet(png_masks, manuscript_type=manuscript)

    freq_counts: Dict[str, int] = {}
    total_placed = 0
    processed_pids: List[str] = []

    if workers > 1 and len(page_ids) > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_lt_worker, initargs=(manuscript,)) as ex:
            futs = [ex.submit(_process_one_page_worker, pid) for pid in page_ids]
            for idx, fut in enumerate(as_completed(futs), 1):
                pid, p_freqs = fut.result()
                processed_pids.append(pid)
                for tid, c in p_freqs.items():
                    freq_counts[tid] = freq_counts.get(tid, 0) + c
                    total_placed += c
                if idx % 25 == 0 or idx == len(page_ids):
                    print(f"  [{manuscript.upper()}] {idx}/{len(page_ids)} pages done (total_placed={total_placed:,})", flush=True)
    else:
        _init_lt_worker(manuscript)
        for idx, pid in enumerate(page_ids, 1):
            pid, p_freqs = _process_one_page_worker(pid)
            processed_pids.append(pid)
            for tid, c in p_freqs.items():
                freq_counts[tid] = freq_counts.get(tid, 0) + c
                total_placed += c
            if idx % 10 == 0 or idx == len(page_ids):
                print(f"  [{manuscript.upper()}] {idx}/{len(page_ids)} pages done (total_placed={total_placed:,})", flush=True)

    processed_pids.sort()
    lt_cat["total_glyphs"] = total_placed
    lt_cat["indexed_pages_count"] = len(processed_pids)
    for entry in lt_cat["alphabet"]:
        cnt = freq_counts.get(entry["type_id"], 0)
        entry["frequency"] = cnt
        entry["percentage"] = round(100.0 * cnt / max(1, total_placed), 2)
        entry["indexed_pages"] = processed_pids
        entry["page_count"] = len(processed_pids)
    lt_cat["alphabet"].sort(key=lambda a: (-a.get("frequency", 0), a["rank"]))
    old_to_new: Dict[str, str] = {}
    for rk, a in enumerate(lt_cat["alphabet"], 1):
        new_tid = f"G{rk:02d}"
        old_to_new[a["type_id"]] = new_tid
        a["type_id"] = new_tid
        a["rank"] = rk
        a["cluster_index"] = rk
        if isinstance(a.get("corpus_match"), dict):
            a["corpus_match"]["archetype_id"] = new_tid
    if rk <= len(lt_cat.get("euler_alphabet", [])):
        pass
    if "euler_alphabet" in lt_cat:
        e_by_idx = {e.get("sprite_grid_index"): e for e in lt_cat["euler_alphabet"]}
        new_euler = []
        for a in lt_cat["alphabet"]:
            e = dict(e_by_idx.get(a.get("sprite_grid_index"), a))
            e["type_id"] = a["type_id"]
            e["rank"] = a["rank"]
            e["frequency"] = a["frequency"]
            e["percentage"] = a["percentage"]
            new_euler.append(e)
        lt_cat["euler_alphabet"] = new_euler

    # Remap page JSONs so G01..Gnn on every page match strict descending frequency order!
    if any(k != v for k, v in old_to_new.items()):
        pages_dir = ATLAS_DIR / manuscript / "pages"
        for pid in processed_pids:
            jf = pages_dir / f"{pid}.json"
            if not jf.exists():
                continue
            pdata = json.loads(jf.read_text(encoding="utf-8"))
            for pl in pdata.get("lt_stage3_placements", []):
                pl["type_id"] = old_to_new.get(pl.get("type_id", ""), pl.get("type_id", ""))
            for w_obj in pdata.get("words", []):
                if "lt_sequence" in w_obj:
                    w_obj["lt_sequence"] = [old_to_new.get(t, t) for t in w_obj["lt_sequence"]]
            tmp = jf.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(pdata, ensure_ascii=False), encoding="utf-8")
            tmp.replace(jf)

    out_cat = ATLAS_DIR / manuscript / f"{manuscript}_lt_catalogue.json"
    out_cat.write_text(json.dumps(lt_cat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{manuscript.upper()}] Completed LT Stage 3 on {len(processed_pids)} pages "
        f"({total_placed:,} placements, {len(lt_cat['alphabet'])} sprites) in {time.time() - t0:.1f}s -> {out_cat.name}"
    )
    return lt_cat


def main() -> None:
    parser = argparse.ArgumentParser(description="Run direct Learnable Typewriter Stage 3 inference")
    parser.add_argument("--manuscript", choices=["voynich", "seraphinianus", "both"], default="both")
    parser.add_argument("--all", action="store_true", help="Run on ALL pages of the manuscript")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU workers (default: 4)")
    args = parser.parse_args()

    if args.manuscript in ("voynich", "both"):
        pids = (
            sorted(p.stem for p in (ATLAS_DIR / "voynich" / "pages").glob("*.json"))
            if args.all
            else DEFAULT_VOYNICH_PAGES
        )
        run_manuscript_lt_stage3("voynich", pids, workers=args.workers)

    if args.manuscript in ("seraphinianus", "both"):
        pids = (
            sorted(p.stem for p in (ATLAS_DIR / "seraphinianus" / "pages").glob("*.json"))
            if args.all
            else DEFAULT_SERAFINI_PAGES
        )
        run_manuscript_lt_stage3("seraphinianus", pids, workers=args.workers)


if __name__ == "__main__":
    main()
