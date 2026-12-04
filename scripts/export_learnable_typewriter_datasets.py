"""Export Full-Codex Learnable Typewriter Line Datasets from Local VoynichDuctus Scans.

Builds ready-to-train `ysig/learnable-typewriter` archives directly from our own
local pre-processed scans (zero external Yale IIIF calls, zero copyright leaks):

  1. `data/intermediate/lt_dataset_voynich_225.zip`:
     All 225 Voynich folios using our local `v4 Neural Ink U-Net` maps
     (`<fid>_neural_ink.png`, jet-black on pure `#FFFFFF`, verso bleed removed).
  2. `data/intermediate/lt_dataset_seraphinianus_352.zip`:
     All 352 upright Codex Seraphinianus text pages normalized to crisp
     jet-black cursive ink on pure `#FFFFFF` (local-only, gitignored).

Each archive contains `images/<pid>_L<nn>.png` (resized to `H = 64 px` so every
archive stays compact ~15-35 MB for fast Google Colab upload) + `annotation.json`.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ATLAS_DIR = ROOT / "data" / "processed" / "atlas_dataset"
OUT_DIR = ROOT / "data" / "intermediate"


def _group_words_into_strict_lines(
    words: List[Dict],
    ppm: float,
    img_h: int,
    img_w: int,
    max_gap_mm: float = 10.5,
    min_h_mm: float = 2.0,
    max_h_mm: float = 9.0,
) -> List[Tuple[int, int, int, int]]:
    """Groups word bounding boxes into strict single horizontal text lines (never bridging drawings)."""
    w_boxes: List[Tuple[int, int, int, int]] = []
    for w in words:
        bb = w.get("bbox")
        if not bb or len(bb) < 4:
            continue
        y0, x0, y1, x1 = [int(v) for v in bb[:4]]
        wh, ww = y1 - y0, x1 - x0
        if ww >= max(8, int(0.8 * ppm)) and (1.1 * ppm <= wh <= max_h_mm * ppm):
            w_boxes.append((y0, x0, y1, x1))

    if not w_boxes:
        return []

    w_boxes.sort(key=lambda b: 0.5 * (b[0] + b[2]))
    raw_lines: List[List[Tuple[int, int, int, int]]] = []
    for b in w_boxes:
        yc = 0.5 * (b[0] + b[2])
        placed = False
        for ln in raw_lines:
            ly_med = float(np.median([0.5 * (x[0] + x[2]) for x in ln]))
            if abs(yc - ly_med) <= 1.35 * ppm:
                ln.append(b)
                placed = True
                break
        if not placed:
            raw_lines.append([b])

    clean_boxes: List[Tuple[int, int, int, int]] = []
    for ln in raw_lines:
        ln.sort(key=lambda b: b[1])
        segs: List[List[Tuple[int, int, int, int]]] = [[ln[0]]]
        for b in ln[1:]:
            if (b[1] - segs[-1][-1][3]) > max_gap_mm * ppm:
                segs.append([b])
            else:
                segs[-1].append(b)
        for seg in segs:
            if len(seg) < 3:
                continue
            y0 = max(0, min(b[0] for b in seg) - 4)
            y1 = min(img_h, max(b[2] for b in seg) + 4)
            x0 = max(0, min(b[1] for b in seg) - 6)
            x1 = min(img_w, max(b[3] for b in seg) + 6)
            lh, lw = y1 - y0, x1 - x0
            if (min_h_mm * ppm <= lh <= max_h_mm * ppm) and (lw >= 10.0 * ppm):
                clean_boxes.append((y0, x0, y1, x1))

    return clean_boxes


def _clean_seraphinianus_strip(crop_bgr: np.ndarray) -> np.ndarray | None:
    """Rejects colored botanical/illustration strips and normalizes pure cursive text to jet-black on #FFFFFF."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Reject strips with colored artwork (high saturation pixels > 6%)
    colored_ratio = float(np.mean((hsv[:, :, 1] > 48) & (hsv[:, :, 2] > 50)))
    if colored_ratio > 0.06:
        return None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (0, 0), 19.0)
    dark = np.clip((bg - gray) / 55.0, 0.0, 1.0)
    # Crisp calligraphic sigmoid keeping thin cursive ligatures intact on pure #FFFFFF
    crisp = 1.0 / (1.0 + np.exp(-16.0 * (dark - 0.24)))
    crisp = np.where(dark < 0.08, 0.0, crisp)
    ink_ratio = float(np.mean(crisp > 0.5))
    if not (0.015 <= ink_ratio <= 0.42):
        return None
    val_u8 = np.clip(255.0 - 252.0 * crisp, 0, 255).astype(np.uint8)
    return cv2.cvtColor(val_u8, cv2.COLOR_GRAY2BGR)


def _resize_to_target_height(img_bgr: np.ndarray, target_h: int = 64) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if h == target_h:
        return img_bgr
    new_w = max(32, int(round(w * (target_h / float(h)))))
    interp = cv2.INTER_AREA if h > target_h else cv2.INTER_CUBIC
    return cv2.resize(img_bgr, (new_w, target_h), interpolation=interp)


def export_codex_dataset(manuscript: str, target_h: int = 64, max_pages: int = 0) -> Path:
    pages_dir = ATLAS_DIR / manuscript / "pages"
    json_files = sorted(pages_dir.glob("*.json"))
    if max_pages > 0:
        json_files = json_files[:max_pages]

    is_voynich = manuscript == "voynich"
    if not is_voynich:
        # Exclude front cover / Latin title / publisher preface (p000..p010) and back colophon (p365..p370)
        def _is_pure_serafini_body(p: Path) -> bool:
            stem = p.stem
            if stem.startswith("serafini_p") and stem[10:].isdigit():
                num = int(stem[10:])
                return 11 <= num <= 364
            return True
        json_files = [p for p in json_files if _is_pure_serafini_body(p)]
    folio_h_mm = 225.0 if is_voynich else 350.0
    zip_name = f"lt_dataset_{manuscript}_{len(json_files)}.zip"
    zip_path = OUT_DIR / zip_name
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    annotations: Dict[str, Dict[str, str]] = {}
    line_count = 0
    pages_used = 0
    preview_strips: List[np.ndarray] = []

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for jf in json_files:
            pid = jf.stem
            pdata = json.loads(jf.read_text(encoding="utf-8"))
            words = pdata.get("words", [])
            if len(words) < 3:
                continue

            if is_voynich:
                img_path = pages_dir / f"{pid}_neural_ink.png"
                if not img_path.exists():
                    continue
                gray_nn = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if gray_nn is None:
                    continue
                img_bgr = cv2.cvtColor(gray_nn, cv2.COLOR_GRAY2BGR)
            else:
                img_path = pages_dir / f"{pid}.jpg"
                if not img_path.exists():
                    continue
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue

            H, W = img_bgr.shape[:2]
            ppm = float(H) / folio_h_mm
            boxes = _group_words_into_strict_lines(
                words,
                ppm=ppm,
                img_h=H,
                img_w=W,
                max_gap_mm=10.5 if is_voynich else 12.5,
                min_h_mm=2.0 if is_voynich else 2.2,
                max_h_mm=8.5 if is_voynich else 10.0,
            )
            if not boxes:
                continue

            page_added = 0
            for l_idx, (y0, x0, y1, x1) in enumerate(boxes):
                crop = img_bgr[y0:y1, x0:x1]
                if is_voynich:
                    ink_ratio = float(np.mean(crop[:, :, 0] < 140))
                    if not (0.015 <= ink_ratio <= 0.45):
                        continue
                    clean_bgr = crop
                else:
                    clean_bgr = _clean_seraphinianus_strip(crop)
                    if clean_bgr is None:
                        continue

                resized = _resize_to_target_height(clean_bgr, target_h=target_h)
                ok, buf = cv2.imencode(".png", resized, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
                if not ok:
                    continue

                fname = f"{pid}_L{l_idx:02d}.png"
                zf.writestr(f"images/{fname}", buf.tobytes())
                split = "val" if (line_count % 10 == 0) else ("test" if (line_count % 10 == 1) else "train")
                annotations[fname] = {"split": split, "label": ""}
                if len(preview_strips) < 8 and resized.shape[1] >= 300:
                    preview_strips.append(resized[:, :min(900, resized.shape[1])])
                line_count += 1
                page_added += 1

            if page_added > 0:
                pages_used += 1

        zf.writestr("annotation.json", json.dumps(annotations, indent=2))

    # Save visual preview strip for inspection
    if preview_strips:
        max_w = max(s.shape[1] for s in preview_strips)
        padded = []
        for s in preview_strips:
            pad_w = max_w - s.shape[1]
            row = cv2.copyMakeBorder(s, 3, 3, 4, 4 + pad_w, cv2.BORDER_CONSTANT, value=(240, 240, 240))
            padded.append(row)
        prev_path = OUT_DIR / f"lt_preview_{manuscript}.png"
        cv2.imwrite(str(prev_path), cv2.vconcat(padded))

    size_mb = zip_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[{manuscript.upper()}] Exported {line_count:,} strict clean lines from {pages_used}/{len(json_files)} pages "
        f"-> {zip_path} ({size_mb:.1f} MB)"
    )
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export full-codex Learnable Typewriter line datasets")
    parser.add_argument("--manuscript", choices=["voynich", "seraphinianus", "both"], default="both")
    parser.add_argument("--height", type=int, default=64)
    args = parser.parse_args()

    if args.manuscript in ("voynich", "both"):
        export_codex_dataset("voynich", target_h=args.height)
    if args.manuscript in ("seraphinianus", "both"):
        export_codex_dataset("seraphinianus", target_h=args.height)


if __name__ == "__main__":
    main()
