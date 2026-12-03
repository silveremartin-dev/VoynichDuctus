"""Unit tests for Piste 1: DifferentiableTypewriter (PyTorch)."""

import numpy as np

from voynich_ductus.models.learnable_typewriter import (
    decode_word_strips,
    prepare_word_ink_strip,
    train_differentiable_typewriter,
)


def test_prepare_word_ink_strip_physical_scale():
    # White parchment crop with a dark vertical ink bar
    crop = np.full((60, 80, 3), 220, dtype=np.uint8)
    crop[15:50, 30:45] = (60, 65, 70)
    strip = prepare_word_ink_strip(crop, target_h=32, max_w=160, px_per_mm=14.0, target_ppm=4.5)
    assert strip.shape[0] == 32
    assert 0.0 <= float(strip.min()) <= float(strip.max()) <= 1.0
    assert float(strip.max()) > 0.5


def test_differentiable_typewriter_trains_and_reduces_loss():
    rng = np.random.RandomState(42)
    strips = []
    for _ in range(12):
        s = np.zeros((32, 48), dtype=np.float32)
        # Two synthetic vertical ink bars
        x1 = rng.randint(6, 14)
        x2 = rng.randint(24, 34)
        s[8:28, x1 : x1 + 4] = 0.9
        s[12:28, x2 : x2 + 5] = 0.85
        strips.append(s)

    model, history = train_differentiable_typewriter(
        strips,
        num_sprites=8,
        sprite_h=32,
        sprite_w=16,
        stride_x=4,
        epochs=6,
        batch_size=6,
        lr=1e-2,
        seed=42,
        verbose=False,
    )
    assert len(history) == 6
    assert history[-1]["rec"] < history[0]["rec"]

    decoded = decode_word_strips(model, strips[:3])
    assert len(decoded) == 3
    assert all(d["recon"].shape == (32, 48) for d in decoded)
    assert any(len(d["tokens"]) > 0 for d in decoded)
