"""Piste 1 Benchmark: End-to-End Differentiable Learnable Typewriter on Voynich f1r..f3r.

Trains `DifferentiableTypewriter` directly on recto/verso-cleaned continuous
grayscale word crops (ZERO binarization, ZERO skeletonization, ZERO EVA labels),
evaluates whole-word grayscale reconstruction & binarized IoU/Recall/Precision,
and exports visual plates of the learned canonical sprites and word reconstructions.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from voynich_ductus.ingestion.recto_verso_bleed import RectoVersoBleedRemover
from voynich_ductus.models.learnable_typewriter import (
    decode_word_strips,
    prepare_word_ink_strip,
    train_differentiable_typewriter,
)

VOYNICH_PAGES = ["f1r", "f1v", "f2r", "f2v", "f3r"]


def main() -> None:
    t0 = time.time()
    ms_dir = ROOT / "data" / "processed" / "atlas_dataset" / "voynich"
    remover = RectoVersoBleedRemover()

    strips: List[np.ndarray] = []
    meta_words: List[Dict[str, Any]] = []

    print("[PISTE 1] Loading and recto/verso-cleaning Voynich word strips (continuous grayscale)...")
    for pid in VOYNICH_PAGES:
        jf = ms_dir / "pages" / f"{pid}.json"
        img_p = ms_dir / "pages" / f"{pid}.jpg"
        pdata = json.loads(jf.read_text(encoding="utf-8"))
        img = cv2.imread(str(img_p))
        ppm = float(img.shape[0]) / 225.0
        cleaned, rv_meta = remover.remove_bleed_from_path(img, img_p, px_per_mm=ppm)
        H, W = cleaned.shape[:2]

        for w in pdata.get("words", []):
            wb = w.get("bbox")
            if not wb or len(wb) < 4:
                continue
            y0, x0, y1, x1 = max(0, int(wb[0])), max(0, int(wb[1])), min(H, int(wb[2])), min(W, int(wb[3]))
            if (y1 - y0) < 10 or (x1 - x0) < 10:
                continue
            strip = prepare_word_ink_strip(cleaned[y0:y1, x0:x1], target_h=32, max_w=200, px_per_mm=ppm, target_ppm=4.5)
            if float(strip.mean()) < 0.010:
                continue
            strips.append(strip)
            meta_words.append({"page_id": pid, "word_id": w.get("word_id", ""), "eva": w.get("eva_word") or w.get("text") or ""})

    print(f"[PISTE 1] Prepared {len(strips)} physical-mm grayscale word strips across {len(VOYNICH_PAGES)} folios.")

    model, history = train_differentiable_typewriter(
        strips,
        num_sprites=32,
        sprite_h=32,
        sprite_w=16,
        stride_x=4,
        epochs=40,
        batch_size=32,
        lr=4.5e-3,
        seed=42,
        verbose=True,
    )

    decoded = decode_word_strips(model, strips)
    token_counts = Counter(tok for d in decoded for tok in d["tokens"])
    active_sprites = [(tok, cnt) for tok, cnt in token_counts.most_common() if cnt >= 5]

    all_ious = [d["iou"] for d in decoded]
    all_recalls = [d["recall"] for d in decoded]
    all_precs = [d["precision"] for d in decoded]
    all_mses = [d["mse"] for d in decoded]
    all_tok_lens = [len(d["tokens"]) for d in decoded]

    f1r_idx = [i for i, m in enumerate(meta_words) if m["page_id"] == "f1r"]
    f1r_ious = [decoded[i]["iou"] for i in f1r_idx]
    f1r_recalls = [decoded[i]["recall"] for i in f1r_idx]
    f1r_precs = [decoded[i]["precision"] for i in f1r_idx]
    f1r_toks = [len(decoded[i]["tokens"]) for i in f1r_idx]

    psnr_all = 10.0 * math.log10(1.0 / max(1e-6, float(np.mean(all_mses))))
    elapsed = time.time() - t0

    summary = {
        "corpus": "voynich_f1r_f3r",
        "num_words": len(strips),
        "elapsed_s": round(elapsed, 1),
        "num_slots_sprites": 36,
        "active_sprites_ge5": len(active_sprites),
        "total_tokens": sum(token_counts.values()),
        "mean_tokens_per_word": round(float(np.mean(all_tok_lens)), 2),
        "all_mean_iou_pct": round(float(np.mean(all_ious)) * 100.0, 2),
        "all_mean_recall_pct": round(float(np.mean(all_recalls)) * 100.0, 2),
        "all_mean_precision_pct": round(float(np.mean(all_precs)) * 100.0, 2),
        "all_psnr_db": round(psnr_all, 2),
        "f1r_mean_iou_pct": round(float(np.mean(f1r_ious)) * 100.0, 2),
        "f1r_mean_recall_pct": round(float(np.mean(f1r_recalls)) * 100.0, 2),
        "f1r_mean_precision_pct": round(float(np.mean(f1r_precs)) * 100.0, 2),
        "f1r_mean_tokens_per_word": round(float(np.mean(f1r_toks)), 2),
        "top_sprites": active_sprites[:16],
    }

    print("\n=== PISTE 1: DIFFERENTIABLE LEARNABLE TYPEWRITER RESULTS (VOYNICH) ===")
    for k, v in summary.items():
        if k != "top_sprites":
            print(f"  {k}: {v}")

    # Save JSON summary
    out_json = ROOT / "data" / "intermediate" / "learnable_typewriter_voynich.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Visual Plate 1: Learned Emergent Sprites sorted by frequency
    sprites_np = model.get_sprites().detach().cpu().numpy()[:, 0]  # (K, H, W)
    top_show = active_sprites[:24]
    n_show = len(top_show)
    cols = 6
    rows = max(1, int(math.ceil(n_show / float(cols))))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 2.3 * rows + 0.8), facecolor="#0b1120")
    axes_flat = np.atleast_1d(axes).ravel()
    total_toks = max(1, sum(token_counts.values()))
    for idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#111827")
        if idx < n_show:
            tok_name, cnt = top_show[idx]
            sid = int(tok_name[1:]) - 1
            # Render dark iron-gall ink on warm parchment
            sp = sprites_np[sid]
            parch = np.stack([247 - 205 * sp, 242 - 210 * sp, 230 - 205 * sp], axis=-1).clip(0, 255).astype(np.uint8)
            ax.imshow(parch)
            ax.set_title(f"{tok_name} · n={cnt} ({100.0 * cnt / total_toks:.1f}%)", color="#f8fafc", fontsize=9, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_b in ax.spines.values():
            sp_b.set_edgecolor("#1e293b")
    fig.suptitle(
        f"Piste 1 — Differentiable Learnable Typewriter: Top {n_show} Emergent Voynich Sprites (Zero Binarization, Zero EVA)",
        color="#38bdf8",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p_spr = ROOT / "docs" / "images" / "12_learnable_typewriter_sprites.png"
    plt.savefig(p_spr, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {p_spr}")

    # Visual Plate 2: 12 real f1r word reconstructions (Raw vs Reconstructed)
    sample_f1r = [i for i in f1r_idx if 35 <= strips[i].shape[1] <= 180][:12]
    fig, axes = plt.subplots(len(sample_f1r), 2, figsize=(13, 1.15 * len(sample_f1r) + 0.8), facecolor="#0b1120")
    for r_i, idx in enumerate(sample_f1r):
        gt = strips[idx]
        pr = decoded[idx]["recon"]
        tok_str = "·".join(decoded[idx]["tokens"][:12])
        wid = meta_words[idx]["word_id"]
        iou_pct = decoded[idx]["iou"] * 100.0

        gt_rgb = np.stack([247 - 205 * gt, 242 - 210 * gt, 230 - 205 * gt], axis=-1).clip(0, 255).astype(np.uint8)
        pr_rgb = np.stack([247 - 180 * pr, 242 - 212 * pr, 230 - 218 * pr], axis=-1).clip(0, 255).astype(np.uint8)

        axes[r_i, 0].imshow(gt_rgb)
        axes[r_i, 0].set_title(f"f1r {wid} — Cleaned Grayscale Input", color="#f8fafc", fontsize=8.5, loc="left", pad=2)
        axes[r_i, 1].imshow(pr_rgb)
        axes[r_i, 1].set_title(f"Typewriter Recon (IoU {iou_pct:.1f}%) — [{tok_str}]", color="#c084fc", fontsize=8.5, loc="left", pad=2)
        axes[r_i, 0].axis("off")
        axes[r_i, 1].axis("off")

    fig.suptitle(
        f"Piste 1 — Voynich f1r Grayscale Reconstructions (Mean IoU={summary['f1r_mean_iou_pct']:.1f}%, PSNR={psnr_all:.1f} dB, {summary['f1r_mean_tokens_per_word']:.1f} tok/word)",
        color="#10b981",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p_rec = ROOT / "docs" / "images" / "13_learnable_typewriter_reconstructions.png"
    plt.savefig(p_rec, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {p_rec}")


if __name__ == "__main__":
    main()
