"""Side-by-Side Benchmark: Optical Density Deconvolution vs. Neural Historical U-Net on Voynich.

Compares on challenging Voynich HD regions (`f1r` lines 1–6, `f2r`, `f3r L10_W00`):
  1. Raw Scan
  2. Current Baseline (Recto/Verso Bleed Removal)
  3. Optical Density Deconvolution (Beer-Lambert 3-Pigment Unmixing)
  4. Neural Historical Binarizer (Self-Supervised Residual U-Net)
and compares resulting Forger Stage 2 stroke counts & visual clarity.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from voynich_ductus.ingestion.ink_separation import (
    NeuralHistoricalBinarizer,
    OpticalDensityDeconvolver,
)
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.ingestion.recto_verso_bleed import RectoVersoBleedRemover
from voynich_ductus.vectorizer.forger_word_engine import ForgerWordEngine


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    pages_dir = ROOT / "data" / "processed" / "atlas_dataset" / "voynich" / "pages"
    remover = RectoVersoBleedRemover()
    deconv = OpticalDensityDeconvolver()

    folios = {}
    cleaned_folios = {}
    for fid in ("f1r", "f2r", "f3r"):
        p = pages_dir / f"{fid}.jpg"
        img = cv2.imread(str(p))
        ppm = float(img.shape[0]) / 225.0
        cln, _meta = remover.remove_bleed_from_path(img, p, px_per_mm=ppm)
        folios[fid] = img
        cleaned_folios[fid] = cln

    t0 = time.time()
    print("[1/3] Training Self-Supervised Residual U-Net on real Voynich parchment + synthetic iron-gall strokes...")
    unet = NeuralHistoricalBinarizer()
    train_meta = unet.train_self_supervised(
        list(cleaned_folios.values()),
        num_patches=160,
        patch_size=96,
        epochs=14,
        batch_size=16,
        lr=3.5e-3,
        seed=42,
    )
    print(f"  -> Trained in {time.time() - t0:.1f}s | {train_meta}")

    # Save weights for optional reuse
    ckpt_path = ROOT / "data" / "intermediate" / "voynich_ink_unet.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(unet.net.state_dict(), ckpt_path)

    # Evaluate on 3 representative regions
    f1r_h, f1r_w = folios["f1r"].shape[:2]
    f2r_h, f2r_w = folios["f2r"].shape[:2]
    f3r_json = json.loads((pages_dir / "f3r.json").read_text(encoding="utf-8"))
    w_f3r = [w for w in f3r_json["words"] if w["word_id"] == "L10_W00"][0]
    wy0, wx0, wy1, wx1 = w_f3r["bbox"]

    regions = [
        ("f1r (Lines 1-4: stains + verso)", "f1r", (int(f1r_h * 0.04), int(f1r_w * 0.14), int(f1r_h * 0.23), int(f1r_w * 0.88))),
        ("f2r (Upper botanical text)", "f2r", (int(f2r_h * 0.05), int(f2r_w * 0.12), int(f2r_h * 0.24), int(f2r_w * 0.85))),
        ("f3r L10_W00 (Green verso leaf)", "f3r", (max(0, wy0 - 30), max(0, wx0 - 30), wy1 + 30, wx1 + 30)),
    ]

    print("[2/3] Generating 4-way visual comparison plate...")
    fig, axes = plt.subplots(3, 4, figsize=(18, 10.5), facecolor="#0b1120")
    col_titles = [
        "1. Raw HD Scan",
        "2. Recto/Verso Cleaned (Current)",
        "3. Beer-Lambert Optical Deconvolution",
        "4. Self-Supervised Neural Ink U-Net",
    ]
    for r_i, (label, fid, (y0, x0, y1, x1)) in enumerate(regions):
        raw_c = folios[fid][y0:y1, x0:x1]
        cln_c = cleaned_folios[fid][y0:y1, x0:x1]
        t_od = time.time()
        _od_p, od_bgr = deconv.extract_ink_map(cln_c)
        dt_od = (time.time() - t_od) * 1000.0
        t_nn = time.time()
        _nn_p, nn_bgr = unet.predict_ink_map(cln_c)
        dt_nn = (time.time() - t_nn) * 1000.0
        print(f"  [{fid}] OD: {dt_od:.0f} ms | Neural U-Net: {dt_nn:.0f} ms")

        imgs_row = [raw_c, cln_c, od_bgr, nn_bgr]
        for c_i, im in enumerate(imgs_row):
            ax = axes[r_i, c_i]
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            if r_i == 0:
                ax.set_title(col_titles[c_i], color="#38bdf8" if c_i >= 2 else "#f8fafc", fontsize=11, fontweight="bold", pad=6)
            if c_i == 0:
                ax.set_ylabel(label, color="#e2e8f0", fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Voynich Ink Separation Benchmark: Raw vs. Recto/Verso vs. Beer-Lambert Optical Deconvolution vs. Self-Supervised Neural U-Net",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_plate = ROOT / "docs" / "images" / "14_voynich_ink_separation_benchmark.png"
    plt.savefig(out_plate, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_plate}")

    # Quantitative Forger Stage 2 stroke count comparison on first 30 words of f1r
    print("[3/3] Comparing Forger Stage 2 strokes on first 30 words of f1r...")
    f1r_json = json.loads((pages_dir / "f1r.json").read_text(encoding="utf-8"))
    sc = MetricScaleCalibration(image_height_px=f1r_h, image_width_px=f1r_w, manuscript_type="voynich")
    eng = ForgerWordEngine()

    _od_f1r, od_f1r_bgr = deconv.extract_ink_map(cleaned_folios["f1r"])
    _nn_f1r, nn_f1r_bgr = unet.predict_ink_map(cleaned_folios["f1r"])

    totals = {"baseline": 0, "optical_deconv": 0, "neural_unet": 0}
    for w in f1r_json["words"][:30]:
        y0, x0, y1, x1 = [int(v) for v in w["bbox"][:4]]
        for name, src in [("baseline", cleaned_folios["f1r"]), ("optical_deconv", od_f1r_bgr), ("neural_unet", nn_f1r_bgr)]:
            res = eng.reconstruct_word_strokes(src[y0:y1, x0:x1], scale_calib=sc)
            sts = res.get("word_strokes", res.get("strokes", []))
            totals[name] += len(sts)

    print("  Total Stage 2 strokes across first 30 words of f1r:", totals)


if __name__ == "__main__":
    main()
