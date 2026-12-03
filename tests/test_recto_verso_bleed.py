"""Unit tests for folio-agnostic Recto/Verso Show-Through Subtraction."""

from pathlib import Path

import cv2
import numpy as np

from voynich_ductus.ingestion.recto_verso_bleed import (
    RectoVersoBleedRemover,
    find_opposite_folio_path,
)


def test_find_opposite_folio_path(tmp_path: Path):
    r_path = tmp_path / "f12r.jpg"
    v_path = tmp_path / "f12v.jpg"
    r_path.write_bytes(b"r")
    v_path.write_bytes(b"v")
    assert find_opposite_folio_path(r_path) == v_path
    assert find_opposite_folio_path(v_path) == r_path
    assert find_opposite_folio_path(tmp_path / "serafini_p011.jpg") is None


def test_bleed_removal_cleans_ghost_ink_without_damaging_recto():
    H, W = 240, 240
    # Warm parchment background with dark outer scanner border
    recto = np.full((H, W, 3), 210, dtype=np.uint8)
    verso = np.full((H, W, 3), 210, dtype=np.uint8)
    recto[:10, :] = 15; recto[-10:, :] = 15; recto[:, :10] = 15; recto[:, -10:] = 15
    verso[:10, :] = 15; verso[-10:, :] = 15; verso[:, :10] = 15; verso[:, -10:] = 15

    # Strong recto strokes on the left (10 px thick handwritten bars)
    cv2.rectangle(recto, (40, 80), (95, 92), (70, 75, 85), -1)

    # Strong verso strokes on the left of verso -> maps to right of recto when flipped!
    for y_row in (70, 100, 130, 160):
        cv2.rectangle(verso, (40, y_row), (105, y_row + 10), (50, 55, 65), -1)
        # Simulate 35% bleed-through on the corresponding right side of recto
        recto[y_row : y_row + 10, W - 105 : W - 40] = (155, 160, 165)

    cleaned, meta = RectoVersoBleedRemover().remove_bleed(recto, verso, px_per_mm=10.0)
    assert meta["applied"] is True
    assert meta["leaf_iou"] >= 0.95

    # Bleed region should be lifted noticeably toward parchment (210)
    bleed_before = float(recto[102:108, W - 95 : W - 50].mean())
    bleed_after = float(cleaned[102:108, W - 95 : W - 50].mean())
    assert bleed_after > bleed_before + 20.0

    # Strong recto ink should be completely preserved
    recto_before = float(recto[82:90, 50:85].mean())
    recto_after = float(cleaned[82:90, 50:85].mean())
    assert abs(recto_after - recto_before) < 2.0
