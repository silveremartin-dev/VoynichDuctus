"""Unit tests for ClosedLoopStage3Refiner (Level A registration + Level B Viterbi DP)."""

import numpy as np

from voynich_ductus.clustering.closed_loop_refiner import ClosedLoopStage3Refiner


def _make_vertical_stroke_mm(h_mm: float = 2.0, n: int = 9):
    ys = np.linspace(-0.5 * h_mm, 0.5 * h_mm, n)
    return [[float(y), 0.0, 0.45] for y in ys]


def _make_horizontal_stroke_mm(w_mm: float = 2.0, n: int = 9):
    xs = np.linspace(-0.5 * w_mm, 0.5 * w_mm, n)
    return [[0.0, float(x), 0.45] for x in xs]


def test_level_a_registers_offset_and_reassigns_better_archetype():
    ppm = 10.0  # 10 px/mm
    # G01 = vertical stem, G02 = horizontal bar
    dual_cat = {
        "alphabet": [
            {
                "type_id": "G01",
                "canonical_strokes_mm": [_make_vertical_stroke_mm(2.0)],
                "mean_height_mm": 2.0,
                "mean_width_mm": 1.4,
                "frequency": 10,
            },
            {
                "type_id": "G02",
                "canonical_strokes_mm": [_make_horizontal_stroke_mm(2.0)],
                "mean_height_mm": 1.4,
                "mean_width_mm": 2.0,
                "frequency": 10,
            },
        ]
    }
    # A glyph whose Stage 2 stroke is a shifted horizontal bar, initially mislabeled as G01
    glyph = {
        "glyph_id": "p1_W01_G00",
        "word_id": "W01",
        "bbox": [10, 10, 30, 30],  # 20x20 px -> 2x2 mm
        "canonical_type": "G01",
        "strokes": [
            {
                "stroke_id": "s0",
                "order_index": 0,
                "points": [(12.0, float(x), 4.5) for x in np.linspace(2.0, 18.0, 9)],
            }
        ],
    }
    pdata = {
        "page_id": "p1",
        "image_height": 2250,
        "image_width": 1600,
        "words": [{"word_id": "W01", "bbox": [10, 10, 30, 30]}],
        "glyphs": [glyph],
    }

    stats = ClosedLoopStage3Refiner().refine_corpus([(pdata, None)], dual_cat, manuscript_type="voynich")
    assert glyph["canonical_type"] == "G02"
    assert stats["level_a_reassigned"] == 1
    assert stats["level_a_mean_iou_after"] > stats["level_a_mean_iou_before"]
    assert abs(glyph["stage3_dy_px"] - 2.0) <= 1.0


def test_level_b_monotonic_and_preserves_stage2_strokes():
    ppm = 10.0
    dual_cat = {
        "alphabet": [
            {
                "type_id": "G01",
                "canonical_strokes_mm": [_make_vertical_stroke_mm(2.0)],
                "mean_height_mm": 2.0,
                "mean_width_mm": 1.0,
                "frequency": 20,
            },
        ]
    }
    # Word with two vertical stems side-by-side
    g0 = {
        "glyph_id": "p1_W01_G00",
        "word_id": "W01",
        "page_id": "p1",
        "bbox": [10, 10, 30, 22],
        "canonical_type": "G01",
        "strokes": [{"stroke_id": "s0", "order_index": 0, "points": [(float(y), 6.0, 4.5) for y in np.linspace(2.0, 18.0, 9)]}],
    }
    g1 = {
        "glyph_id": "p1_W01_G01",
        "word_id": "W01",
        "page_id": "p1",
        "bbox": [10, 26, 30, 38],
        "canonical_type": "G01",
        "strokes": [{"stroke_id": "s1", "order_index": 0, "points": [(float(y), 6.0, 4.5) for y in np.linspace(2.0, 18.0, 9)]}],
    }
    pdata = {
        "page_id": "p1",
        "image_height": 2250,
        "image_width": 1600,
        "words": [{"word_id": "W01", "bbox": [10, 10, 30, 38]}],
        "glyphs": [g0, g1],
    }

    stats = ClosedLoopStage3Refiner().refine_corpus([(pdata, None)], dual_cat, manuscript_type="voynich")
    total_strokes = sum(len(g.get("strokes", [])) for g in pdata["glyphs"])
    assert total_strokes == 2
    assert stats["level_a_mean_iou_after"] >= stats["level_a_mean_iou_before"]
