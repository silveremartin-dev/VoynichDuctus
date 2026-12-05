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
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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


@torch.no_grad()
def run_manuscript_lt_stage3(manuscript: str, page_ids: List[str]) -> Dict[str, Any]:
    t0 = time.time()
    is_voynich = manuscript == "voynich"
    folio_h_mm = 225.0 if is_voynich else 350.0
    line_h_mm = 4.6 if is_voynich else 5.6

    ext_dir = MODELS_DIR / f"{manuscript}_extracted"
    pth = ext_dir / "model_best.pth"
    png_masks = ext_dir / "best_masks.png"
    if not pth.exists() or not png_masks.exists():
        raise FileNotFoundError(f"Missing extracted LT checkpoint/masks in {ext_dir}")

    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    model = LearnableTypewriter(ckpt["model_cfg"], ckpt.get("transcribe"))
    model.load_state_dict(ckpt["model_state"])
    model.to("cpu")
    model.eval()
    n_sprites = int(ckpt["model_cfg"]["sprites"]["n"])

    # Vectorize all learned sprites into physical-mm canonical_strokes_mm + SVGs
    builder = LearnableTypewriterAlphabetBuilder()
    lt_cat = builder.build_catalogue_from_sprite_sheet(png_masks, manuscript_type=manuscript)
    by_grid_idx = {a["sprite_grid_index"]: a for a in lt_cat["alphabet"]}

    # Precompute intrinsic ink centroid (cx_44, cy_56) of each 56x44 sprite tile so
    # asymmetric letters (e.g. final curl, tall gallows) land at their EXACT sub-pixel STN coordinates!
    raw_tiles = builder.slice_sprite_grid(png_masks)
    tile_centroids: Dict[int, tuple] = {}
    for g_idx, tile in enumerate(raw_tiles):
        ys_t, xs_t = np.where(tile > 80)
        if len(ys_t) >= 8:
            tile_centroids[g_idx] = (float(np.mean(xs_t)), float(np.mean(ys_t)))
        else:
            tile_centroids[g_idx] = (22.0, 28.0)

    pages_dir = ATLAS_DIR / manuscript / "pages"
    freq_counts: Dict[str, int] = {}
    total_placed = 0
    processed_pids: List[str] = []

    for pid in page_ids:
        jf = pages_dir / f"{pid}.json"
        if not jf.exists():
            continue
        pdata = json.loads(jf.read_text(encoding="utf-8"))

        if is_voynich:
            nn_png = pages_dir / f"{pid}_neural_ink.png"
            if nn_png.exists():
                img_bgr = cv2.cvtColor(cv2.imread(str(nn_png), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
            else:
                img_bgr = cv2.imread(str(pages_dir / f"{pid}.jpg"))
        else:
            img_bgr = cv2.imread(str(pages_dir / f"{pid}.jpg"))
        if img_bgr is None:
            continue

        H, W = img_bgr.shape[:2]
        ppm = H / folio_h_mm
        max_lh_px = int((9.5 if is_voynich else 11.0) * ppm)
        raw_boxes = []
        for ln in pdata.get("lines", []):
            bb = ln.get("bbox")
            if not bb or len(bb) < 4:
                continue
            ly0, lx0, ly1, lx1 = [int(v) for v in bb[:4]]
            lh_raw = ly1 - ly0
            # Strict single-line height gate: reject full-page illustration boxes (e.g. h=2206 px on p012!)
            if not (int(1.5 * ppm) <= lh_raw <= max_lh_px):
                continue
            if (lx1 - lx0) < int(4.0 * ppm):
                continue
            ly0, lx0 = max(0, ly0 - 4), max(0, lx0 - 6)
            ly1, lx1 = min(H, ly1 + 4), min(W, lx1 + 6)
            raw_boxes.append((ly0, lx0, ly1, lx1))
        # Deduplicate nested sub-lines (> 70% contained inside a wider valid line box)
        raw_boxes.sort(key=lambda b: -(b[3] - b[1]))
        boxes = []
        for b in raw_boxes:
            by0, bx0, by1, bx1 = b
            b_area = max(1, (by1 - by0) * (bx1 - bx0))
            nested = False
            for kb in boxes:
                iy = max(0, min(by1, kb[2]) - max(by0, kb[0]))
                ix = max(0, min(bx1, kb[3]) - max(bx0, kb[1]))
                if (iy * ix) / float(b_area) >= 0.70:
                    nested = True
                    break
            if not nested:
                boxes.append(b)
        boxes.sort(key=lambda b: (b[0], b[1]))
        if not boxes:
            boxes = _group_words_into_strict_lines(pdata.get("words", []), ppm=ppm, img_h=H, img_w=W)

        placements: List[Dict[str, Any]] = []
        for l_idx, (y0, x0, y1, x1) in enumerate(boxes):
            crop = img_bgr[y0:y1, x0:x1]
            if not is_voynich:
                crop = _clean_seraphinianus_strip(crop)
                if crop is None:
                    continue
            res = _resize_to_target_height(crop, target_h=64)
            rh, rw = res.shape[:2]
            pad_w = (16 - (rw % 16)) % 16
            res_p = (
                cv2.copyMakeBorder(res, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                if pad_w > 0
                else res
            )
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
                # Compensate for intrinsic sprite asymmetry so tile center lands at EXACT STN position!
                tcx, tcy = tile_centroids.get(sid, (22.0, 28.0))
                cell_cx_64 = (ci + 0.5) * cell_stride + (float(np.mean(xs_m)) - 0.5 * win_w) - (tcx - 22.0)
                cell_cy_64 = float(np.mean(ys_m)) - (tcy - 28.0)
                if cell_cx_64 < -12 or cell_cx_64 > rw + 12:
                    continue
                px_cx = round(x0 + cell_cx_64 * scale_x, 1)
                px_cy = round(y0 + cell_cy_64 * scale_y, 1)
                # Map to enclosing segmented word envelope (preserves exact word boundaries!)
                matched_wid = None
                for w_obj in pdata.get("words", []):
                    wb = w_obj.get("bbox")
                    if wb and len(wb) >= 4:
                        wy0, wx0, wy1, wx1 = wb[:4]
                        if (wy0 - 6) <= px_cy <= (wy1 + 6) and (wx0 - 6) <= px_cx <= (wx1 + 6):
                            matched_wid = w_obj.get("word_id")
                            break
                tid = arch["type_id"]
                placements.append(
                    {
                        "type_id": tid,
                        "cx_px": px_cx,
                        "cy_px": px_cy,
                        "s_px_per_mm": round(s_px_per_mm, 3),
                        "line_idx": l_idx,
                        "word_id": matched_wid,
                    }
                )
                freq_counts[tid] = freq_counts.get(tid, 0) + 1
                total_placed += 1

        # Attach reconstructed LT token sequence onto each word object (left-to-right!)
        by_word: Dict[str, List[Dict[str, Any]]] = {}
        for pl in placements:
            wid = pl.get("word_id")
            if wid:
                by_word.setdefault(wid, []).append(pl)
        for w_obj in pdata.get("words", []):
            wid = w_obj.get("word_id")
            w_pls = sorted(by_word.get(wid, []), key=lambda p: p["cx_px"])
            w_obj["lt_sequence"] = [p["type_id"] for p in w_pls]

        pdata["lt_stage3_placements"] = placements
        pdata["lt_stage3_count"] = len(placements)
        tmp = jf.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(pdata, ensure_ascii=False), encoding="utf-8")
        tmp.replace(jf)
        processed_pids.append(pid)
        print(f"  [{manuscript.upper()} {pid}] {len(boxes)} lines -> {len(placements)} LT Stage 3 placements", flush=True)

    # Update live observed frequencies on lt_cat
    lt_cat["total_glyphs"] = total_placed
    lt_cat["indexed_pages_count"] = len(processed_pids)
    for entry in lt_cat["alphabet"]:
        cnt = freq_counts.get(entry["type_id"], 0)
        entry["frequency"] = cnt
        entry["percentage"] = round(100.0 * cnt / max(1, total_placed), 2)
        entry["indexed_pages"] = processed_pids
        entry["page_count"] = len(processed_pids)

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
    args = parser.parse_args()

    if args.manuscript in ("voynich", "both"):
        pids = (
            sorted(p.stem for p in (ATLAS_DIR / "voynich" / "pages").glob("*.json"))
            if args.all
            else DEFAULT_VOYNICH_PAGES
        )
        run_manuscript_lt_stage3("voynich", pids)

    if args.manuscript in ("seraphinianus", "both"):
        pids = (
            sorted(p.stem for p in (ATLAS_DIR / "seraphinianus" / "pages").glob("*.json"))
            if args.all
            else DEFAULT_SERAFINI_PAGES
        )
        run_manuscript_lt_stage3("seraphinianus", pids)


if __name__ == "__main__":
    main()
