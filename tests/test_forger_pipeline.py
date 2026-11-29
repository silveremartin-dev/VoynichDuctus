"""
Unit tests for the "Forger" (`forger_bezier_mm_v6`) Word-Ductus-First Architecture:
  1. `ForgerGlyphComposer`: Gesteme induction (`M01..Mnn`) & Occam's Razor benched-gallows disentanglement (`cth -> ch + t`).
  2. `GlyphCatalogue`: Continuous Bézier clustering + Generative Substitutability Merge (eliminating 345° vs 360° 'o' duplicate archetypes).
"""

import math
import numpy as np

from voynich_ductus.clustering.forger_glyph_composer import ForgerGlyphComposer
from voynich_ductus.clustering.glyph_catalogue import GlyphCatalogue


def test_occam_benched_gallows_disentanglement():
    """Verifies that a 4-stroke superposed benched gallows ('cth') disentangles cleanly into [bench 'ch', gallows 't']."""
    ppm = 10.0
    # Stroke 0: low left crescent 'c' (h = 1.6 mm, x = 8..16)
    s_c = {"stroke_id": "s0", "points": [(18.0, 16.0, 4.0), (26.0, 9.0, 4.5), (34.0, 17.0, 4.0)], "length_mm": 2.2, "px_per_mm": ppm}
    # Stroke 1: tall vertical gallows leg 1 (h = 3.1 mm, x = 20)
    s_leg = {"stroke_id": "s1", "points": [(4.0, 20.0, 4.5), (19.0, 20.0, 4.5), (35.0, 20.0, 4.2)], "length_mm": 3.1, "px_per_mm": ppm}
    # Stroke 2: upper gallows crossbar/loop (y = 5..8, x = 14..30)
    s_top = {"stroke_id": "s2", "points": [(6.0, 14.0, 4.0), (5.0, 22.0, 4.2), (7.0, 30.0, 3.8)], "length_mm": 1.7, "px_per_mm": ppm}
    # Stroke 3: low right bench arch 'h' (h = 1.7 mm, x = 24..34)
    s_h = {"stroke_id": "s3", "points": [(20.0, 24.0, 4.0), (18.0, 30.0, 4.2), (35.0, 33.0, 4.0)], "length_mm": 2.3, "px_per_mm": ppm}

    word_rec = {
        "px_per_mm": ppm,
        "word_strokes": [s_c, s_leg, s_top, s_h],
        "serafini_gestemes": [],
    }
    g_cat = ForgerGlyphComposer.induce_gesteme_catalogue([word_rec], manuscript_type="voynich")
    assert g_cat["gesteme_count"] >= 2

    ForgerGlyphComposer.compose_corpus_glyphs_mdl([word_rec], is_serafini=False)
    groups = word_rec["composed_glyph_groups"]
    assert len(groups) == 2
    rules = {g["composition_rule"] for g in groups}
    assert "occam_disentangled_bench" in rules
    assert "gallows_disentangled" in rules


def test_generative_forger_gate_merges_open_and_closed_o_bowls():
    """Verifies that 345° slightly-open 'o' (0 pixel holes) and 360° closed 'o' (1 pixel hole) merge into ONE archetype, distinct from tall stems."""
    glyphs = []
    ppm = 10.0
    # 8 closed 360° 'o' glyphs + 8 slightly-open 340° 'o' glyphs + 10 tall stems
    for k in range(16):
        is_open = (k >= 8)
        end_ang = -2.0 * math.pi * (0.93 if is_open else 1.0)
        angs = np.linspace(0.0, end_ang, 18)
        pts = [(12.0 + 7.5 * math.sin(a), 11.0 + 6.5 * math.cos(a), 4.2) for a in angs]
        glyphs.append({
            "glyph_id": f"GO_{k}",
            "page_id": "f1r",
            "bbox": [0, 0, 24, 22],
            "height": 24,
            "width": 22,
            "height_mm": 2.4,
            "width_mm": 2.2,
            "area": 190,
            "area_mm2": 1.9,
            "stroke_count": 1,
            "loop_count": 0 if is_open else 1,
            "strokes": [{"points": pts, "px_per_mm": ppm}],
        })

    for k in range(10):
        glyphs.append({
            "glyph_id": f"GT_{k}",
            "page_id": "f1r",
            "bbox": [0, 0, 36, 10],
            "height": 36,
            "width": 10,
            "height_mm": 3.6,
            "width_mm": 1.0,
            "area": 150,
            "area_mm2": 1.5,
            "stroke_count": 1,
            "loop_count": 0,
            "strokes": [{"points": [(2.0, 5.0, 4.4), (18.0, 5.0, 4.4), (34.0, 5.0, 4.0)], "px_per_mm": ppm}],
        })

    cat = GlyphCatalogue(target_alphabet_size=None).build_catalogue(glyphs, corpus_type="voynich")
    # All 16 'o' glyphs (both 0L open and 1L closed) should share the exact same canonical_type!
    o_types = {g["canonical_type"] for g in glyphs if g["glyph_id"].startswith("GO_")}
    t_types = {g["canonical_type"] for g in glyphs if g["glyph_id"].startswith("GT_")}
    assert len(o_types) == 1, f"Expected 1 unified 'o' archetype, got {o_types}"
    assert o_types.isdisjoint(t_types)
    assert all(len(a.get("canonical_strokes_mm", [])) >= 1 for a in cat["alphabet"])
