"""Unit tests for LearnableTypewriterAlphabetBuilder."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from voynich_ductus.clustering.learnable_typewriter_alphabet import LearnableTypewriterAlphabetBuilder


def _make_synthetic_sprite_grid(path: Path) -> None:
    """Builds a 1-row, 3-sprite synthetic torchvision make_grid(nrow=5, padding=2) PNG."""
    H, W = 56 + 4, 5 * 44 + 6 * 2  # (60, 232)
    grid = np.zeros((H, W), dtype=np.uint8)

    # Sprite 0: hollow 'o'
    s0 = np.zeros((56, 44), dtype=np.uint8)
    cv2.circle(s0, (22, 28), 12, 255, 4)
    grid[2:58, 2:46] = s0

    # Sprite 1: plugged solid oval 'o' (tests plugged-loop reopening!)
    s1 = np.zeros((56, 44), dtype=np.uint8)
    cv2.ellipse(s1, (22, 28), (11, 13), 0, 0, 360, 255, -1)
    grid[2:58, 48:92] = s1

    # Sprite 2: tall vertical column divider rule (should be filtered out!)
    s2 = np.zeros((56, 44), dtype=np.uint8)
    cv2.rectangle(s2, (20, 1), (22, 54), 255, -1)
    grid[2:58, 94:138] = s2

    cv2.imwrite(str(path), grid)


def test_learnable_typewriter_alphabet_builder_slices_reopens_and_filters(tmp_path: Path) -> None:
    grid_path = tmp_path / "best_masks.png"
    _make_synthetic_sprite_grid(grid_path)

    builder = LearnableTypewriterAlphabetBuilder()
    cat = builder.build_catalogue_from_sprite_sheet(grid_path, manuscript_type="voynich")

    # Sprite 2 (column rule) must be filtered out -> 2 valid lexical archetypes
    assert cat["canonical_alphabet_size"] == 2
    assert len(cat["alphabet"]) == 2
    for entry in cat["alphabet"]:
        assert entry["canonical_strokes_mm"], f"Empty canonical_strokes_mm on {entry['type_id']}"
        assert "<svg" in entry["exemplar_svg_content"]
        assert entry["mean_height_mm"] > 0.5
        assert entry["mean_width_mm"] > 0.5
