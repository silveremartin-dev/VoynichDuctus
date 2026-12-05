"""Vectorize Official `ysig/learnable-typewriter` Emergent Sprites into Physical Millimeter Canonical Alphabets.

Slices the `torchvision.utils.make_grid(..., nrow=5, padding=2)` learned sprite
sheet (`best_masks.png`, `56x44` tiles) produced by `ysig/learnable-typewriter`,
filters out non-lexical layout artifacts (blank tiles or pure vertical column
divider rules), and vectorizes every single learned sprite with `VoynichDuctus`'s
physical millimeter calligraphic engines:
  - Voynich Manuscript: 40° beveled split goose quill (`CalligraphicVectorizer`)
    + Euler-Bernoulli skeleton (`JunctionResolver`).
  - Codex Seraphinianus: Continuous left-to-right cursive ribbon
    (`CalligraphicVectorizer(single_stroke_mode=True)`) + Euler-Bernoulli skeleton.

Outputs a standard `VoynichDuctus` `dual_catalogue` dict (`G01..Gnn`) with
`canonical_strokes_mm`, `exemplar_svg_content`, and `exemplar_euler_svg_content`,
ready to plug directly into `ClosedLoopStage3Refiner` and `grand_glyph_explorer.html`.
"""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from voynich_ductus.clustering.corpus_matcher import CorpusCorrespondenceMatcher
from voynich_ductus.clustering.glyph_catalogue import GlyphCatalogue
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.vectorizer.calligraphic_tracker import CalligraphicVectorizer
from voynich_ductus.vectorizer.export_format import VectorExporter
from voynich_ductus.vectorizer.junction_resolver import JunctionResolver
from voynich_ductus.vectorizer.skeleton import Skeletonizer
from voynich_ductus.vectorizer.stroke_graph import StrokeGraphExtractor


class LearnableTypewriterAlphabetBuilder:
    """Converts a `ysig/learnable-typewriter` `best_masks.png` grid into a physical-mm Canonical Catalogue."""

    def __init__(
        self,
        tile_h: int = 56,
        tile_w: int = 44,
        nrow: int = 5,
        pad: int = 2,
    ) -> None:
        self.tile_h = int(tile_h)
        self.tile_w = int(tile_w)
        self.nrow = int(nrow)
        self.pad = int(pad)

    def slice_sprite_grid(self, masks_png_path: Path, max_sprites: Optional[int] = None) -> List[np.ndarray]:
        """Slices a `make_grid(..., nrow=5, padding=2)` sprite sheet into individual `(56, 44)` uint8 tiles."""
        grid = cv2.imread(str(masks_png_path), cv2.IMREAD_GRAYSCALE)
        if grid is None:
            raise FileNotFoundError(f"Could not read sprite sheet: {masks_png_path}")

        H, W = grid.shape[:2]
        step_y = self.tile_h + self.pad
        step_x = self.tile_w + self.pad
        nrows = max(1, (H - self.pad) // step_y)
        ncols = max(1, (W - self.pad) // step_x)

        tiles: List[np.ndarray] = []
        for r in range(nrows):
            for c in range(ncols):
                if max_sprites is not None and len(tiles) >= max_sprites:
                    break
                y0 = self.pad + r * step_y
                x0 = self.pad + c * step_x
                y1 = y0 + self.tile_h
                x1 = x0 + self.tile_w
                if y1 <= H and x1 <= W:
                    tile = grid[y0:y1, x0:x1].copy()
                    # Skip trailing empty grid slots (make_grid pads unused cells with 0)
                    if int(np.sum(tile > 96)) >= 14:
                        tiles.append(tile)
        return tiles

    @staticmethod
    def _clean_sprite_mask(tile_u8: np.ndarray) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
        """Thresholds a soft sprite mask (0..255, white=ink) into a clean binary mask + tight bbox."""
        # Upscale 2x for crisp sub-pixel skeletonization & quill fitting
        up = cv2.resize(tile_u8, (tile_u8.shape[1] * 2, tile_u8.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(up, (3, 3), 0.6)
        peak = float(np.max(blur))
        if peak < 90.0:
            return np.zeros_like(up), None
        thr = max(80.0, 0.44 * peak)
        raw_bin = (blur >= thr).astype(np.uint8)

        # Keep main connected components (>= 15% of largest CC, or >= 18 px for diacritics)
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(raw_bin, connectivity=8)
        if num_l <= 1:
            return np.zeros_like(up), None
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(np.max(areas))
        if max_area < 24:
            return np.zeros_like(up), None

        clean = np.zeros_like(raw_bin)
        h_up = up.shape[0]
        # Identify main body component(s) in the central text band (18%..82% of tile height)
        central_areas = []
        for lbl_idx in range(1, num_l):
            cy_i = float(stats[lbl_idx, cv2.CC_STAT_TOP]) + 0.5 * float(stats[lbl_idx, cv2.CC_STAT_HEIGHT])
            if 0.16 * h_up <= cy_i <= 0.84 * h_up:
                central_areas.append(int(stats[lbl_idx, cv2.CC_STAT_AREA]))
        if not central_areas:
            # Pure neighbor-line ascender/descender smudge at top/bottom edge -> reject!
            return np.zeros_like(up), None
        ref_area = max(central_areas)

        for lbl_idx in range(1, num_l):
            area = int(stats[lbl_idx, cv2.CC_STAT_AREA])
            y0_i = int(stats[lbl_idx, cv2.CC_STAT_TOP])
            h_i = int(stats[lbl_idx, cv2.CC_STAT_HEIGHT])
            y1_i = y0_i + h_i
            cy_i = y0_i + 0.5 * h_i
            # Reject disconnected neighbor-line smudges hugging the extreme top or bottom border
            if (y1_i <= int(0.22 * h_up) and cy_i < 0.16 * h_up) or (y0_i >= int(0.78 * h_up) and cy_i > 0.84 * h_up):
                continue
            if (y0_i <= 2 and cy_i < 0.18 * h_up and h_i < 0.30 * h_up) or (y1_i >= h_up - 2 and cy_i > 0.82 * h_up and h_i < 0.30 * h_up):
                continue
            if area >= max(18, int(0.06 * ref_area)):
                clean[labels == lbl_idx] = 1

        ys, xs = np.where(clean > 0)
        if len(ys) < 20:
            return np.zeros_like(up), None
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1

        # Re-open plugged oval/figure-8 bowls (e.g. soft sprite 'o' / '8' whose 2px eye filled in)
        num_c, c_lbl, c_stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        for ci in range(1, num_c):
            ch_i = int(c_stats[ci, cv2.CC_STAT_HEIGHT])
            cw_i = int(c_stats[ci, cv2.CC_STAT_WIDTH])
            ca_i = int(c_stats[ci, cv2.CC_STAT_AREA])
            if ch_i >= 22 and cw_i >= 18 and (ca_i / float(ch_i * cw_i)) >= 0.58:
                comp_m = (c_lbl == ci).astype(np.uint8)
                # Check if component has no interior hole yet
                inv_c = cv2.copyMakeBorder(1 - comp_m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
                nh_c, _ = cv2.connectedComponents(inv_c, connectivity=4)
                if nh_c <= 2:
                    # Punch out its deep eroded core (> 6 px from boundary) to reopen the hollow bowl
                    dt_c = cv2.distanceTransform(comp_m, cv2.DIST_L2, 5)
                    core_r = max(5.5, 0.52 * float(dt_c.max()))
                    clean[dt_c >= core_r] = 0

        return clean, (y0, x0, y1, x1)

    def export_clean_sprite_sheet(self, masks_png_path: Path, out_png_path: Path) -> Path:
        """Masks out disconnected neighbor-line edge smudges while preserving 100% of soft calligraphic anti-aliasing."""
        grid = cv2.imread(str(masks_png_path), cv2.IMREAD_GRAYSCALE)
        if grid is None:
            raise FileNotFoundError(f"Could not read sprite sheet: {masks_png_path}")
        out = grid.copy()
        H, W = grid.shape[:2]
        step_y = self.tile_h + self.pad
        step_x = self.tile_w + self.pad
        nrows = max(1, (H - self.pad) // step_y)
        ncols = max(1, (W - self.pad) // step_x)
        for r in range(nrows):
            for c in range(ncols):
                y0 = self.pad + r * step_y
                x0 = self.pad + c * step_x
                y1, x1 = y0 + self.tile_h, x0 + self.tile_w
                if y1 > H or x1 > W:
                    continue
                tile = grid[y0:y1, x0:x1]
                clean_up, _ = self._clean_sprite_mask(tile)
                if not np.any(clean_up):
                    out[y0:y1, x0:x1] = 0
                else:
                    # Dilate clean mask slightly to keep soft anti-aliased halo around real strokes, zero out edge smudges
                    keep = cv2.resize(clean_up.astype(np.uint8) * 255, (self.tile_w, self.tile_h), interpolation=cv2.INTER_AREA)
                    keep = cv2.dilate((keep > 24).astype(np.uint8), np.ones((5, 5), np.uint8))
                    out[y0:y1, x0:x1] = np.where(keep > 0, tile, 0)
        cv2.imwrite(str(out_png_path), out)
        return out_png_path

    @staticmethod
    def _is_layout_rule_artifact(mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """Detects non-lexical vertical column divider rules (e.g. Seraphinianus table lines `|`)."""
        y0, x0, y1, x1 = bbox
        h = max(1, y1 - y0)
        w = max(1, x1 - x0)
        # Spans >= 85% of full 2x tile height (112 px) AND ultra-narrow straight vertical bar
        if h >= int(0.85 * mask.shape[0]) and (h / float(w)) >= 7.5:
            fill = float(np.sum(mask[y0:y1, x0:x1])) / float(h * w)
            if fill >= 0.72:
                return True
        return False

    @staticmethod
    def _count_interior_holes(crop_bin: np.ndarray) -> int:
        inv = (crop_bin == 0).astype(np.uint8)
        padded = cv2.copyMakeBorder(inv, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
        num_l, _labels, stats, _ = cv2.connectedComponentsWithStats(padded, connectivity=4)
        holes = 0
        for i in range(2, num_l):
            if int(stats[i, cv2.CC_STAT_AREA]) >= 12:
                holes += 1
        return holes

    def build_catalogue_from_sprite_sheet(
        self,
        masks_png_path: Path,
        manuscript_type: str = "voynich",
        max_sprites: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Vectorizes all learned sprites into a complete `VoynichDuctus` dual-ductus catalogue."""
        is_serafini = manuscript_type.lower() == "seraphinianus"
        # H=64 line height corresponds to ~4.6 mm on Voynich (225 mm folio) and ~5.6 mm on Seraphinianus (350 mm page)
        # Because we upscale each 56x44 tile 2x -> 112x88, effective px_per_mm is 2 * (64 / line_h_mm)
        line_h_mm = 5.6 if is_serafini else 4.6
        px_per_mm = 2.0 * (64.0 / line_h_mm)

        # Build a synthetic MetricScaleCalibration matching this exact px_per_mm
        folio_h_mm = 350.0 if is_serafini else 225.0
        calib = MetricScaleCalibration(
            manuscript_type=manuscript_type,
            image_height_px=int(round(folio_h_mm * px_per_mm)),
            image_width_px=int(round(0.72 * folio_h_mm * px_per_mm)),
        )

        vec = CalligraphicVectorizer()
        skel_eng = Skeletonizer()
        graph_eng = StrokeGraphExtractor()
        junc_eng = JunctionResolver()

        tiles = self.slice_sprite_grid(masks_png_path, max_sprites=max_sprites)
        alphabet_entries: List[Dict[str, Any]] = []
        euler_entries: List[Dict[str, Any]] = []
        rank = 0

        for raw_idx, tile in enumerate(tiles):
            clean_bin, bbox = self._clean_sprite_mask(tile)
            if bbox is None:
                continue
            if self._is_layout_rule_artifact(clean_bin, bbox):
                continue

            y0, x0, y1, x1 = bbox
            pad_c = 6
            cy0 = max(0, y0 - pad_c)
            cx0 = max(0, x0 - pad_c)
            cy1 = min(clean_bin.shape[0], y1 + pad_c)
            cx1 = min(clean_bin.shape[1], x1 + pad_c)
            crop_bin = clean_bin[cy0:cy1, cx0:cx1]
            ch, cw = crop_bin.shape[:2]
            tight_h_mm = round((y1 - y0) / px_per_mm, 2)
            tight_w_mm = round((x1 - x0) / px_per_mm, 2)
            loops = self._count_interior_holes(crop_bin)

            # 1. Physical Millimeter Calligraphic Vectorization (40° Quill or Continuous Cursive + Diacritics)
            quill_strokes = vec.extract_calligraphic_ductus(
                crop_bin,
                single_stroke_mode=is_serafini,
                max_strokes=3 if is_serafini else 4,
                scale_calib=calib,
            )
            if not quill_strokes:
                continue

            # 2. Comparative Euler-Bernoulli Topological Skeleton
            try:
                sk, dist_t = skel_eng.skeletonize(crop_bin.astype(np.uint8) * 255)
                g_nx = graph_eng.extract_graph(sk, dist_t)
                euler_strokes = junc_eng.resolve_strokes(g_nx)
            except Exception:
                euler_strokes = quill_strokes

            # Build normalized canonical_strokes_mm centered at (0, 0) in physical millimeters
            g_stub = {
                "strokes": quill_strokes,
                "height": float(y1 - y0),
                "width": float(x1 - x0),
                "height_mm": tight_h_mm,
                "width_mm": tight_w_mm,
                "px_per_mm": px_per_mm,
            }
            canonical_strokes_mm = GlyphCatalogue.extract_canonical_strokes_mm(g_stub, stroke_key="strokes")
            if not canonical_strokes_mm:
                continue

            # Export crisp physical-scale SVGs
            quill_svg = VectorExporter.to_svg(
                quill_strokes,
                width=cw,
                height=ch,
                px_per_mm=px_per_mm,
                variable_width=True,
            )
            euler_svg = VectorExporter.to_svg(
                euler_strokes,
                width=cw,
                height=ch,
                px_per_mm=px_per_mm,
                variable_width=False,
            )

            # Render crisp dark-ink-on-parchment PNG data URI of the TRUE learned sprite for Canonical Alphabet cards
            up_vis = cv2.resize(tile, (88, 112), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            alpha_v = np.clip((up_vis - 28.0) / 195.0, 0.0, 1.0)
            bg_rgb = np.array([232, 240, 246] if not is_serafini else [246, 247, 250], dtype=np.float32)  # BGR
            ink_rgb = np.array([16, 26, 44] if not is_serafini else [26, 20, 20], dtype=np.float32)  # BGR
            vis_bgr = np.clip(bg_rgb[None, None, :] * (1.0 - alpha_v[:, :, None]) + ink_rgb[None, None, :] * alpha_v[:, :, None], 0, 255).astype(np.uint8)
            _ok_png, png_buf = cv2.imencode(".png", vis_bgr)
            sprite_uri = f"data:image/png;base64,{base64.b64encode(png_buf.tobytes()).decode('ascii')}" if _ok_png else ""

            rank += 1
            type_id = f"G{rank:02d}"
            topo = (
                f"{'TALL' if tight_h_mm >= 2.8 else ('WIDE' if tight_w_mm >= 2.6 else 'CORE')}_SCRIPT__"
                f"{'LOOP' if loops >= 1 else 'OPEN'}"
            )
            scheme_matches = CorpusCorrespondenceMatcher.match_all_schemes(
                corpus_type=manuscript_type,
                archetype_id=type_id,
                mean_strokes=float(len(quill_strokes)),
                mean_width=float(x1 - x0),
                mean_height=float(y1 - y0),
                frequency_rank=rank,
                cluster_glyphs=[{
                    "loop_count": loops,
                    "height_mm": tight_h_mm,
                    "width_mm": tight_w_mm,
                    "strokes": quill_strokes,
                }],
            )
            primary_match = scheme_matches.get("eva" if not is_serafini else "serafini", {})
            entry = {
                "type_id": type_id,
                "rank": rank,
                "cluster_index": rank,
                "sprite_grid_index": raw_idx,
                "ductus_engine": "learnable_typewriter_quill_40" if not is_serafini else "learnable_typewriter_cursive",
                "frequency": 0,
                "folio_frequency": 0,
                "percentage": 0.0,
                "indexed_pages": [],
                "page_count": 0,
                "topology_group": topo,
                "loop_count": loops,
                "exemplar_id": f"LT_{manuscript_type[:3].upper()}_S{raw_idx:02d}",
                "exemplar_page_id": "learnable_typewriter",
                "exemplar_bbox": [y0, x0, y1, x1],
                "exemplar_crop_uri": sprite_uri,
                "exemplar_svg_content": quill_svg,
                "exemplar_euler_svg_content": euler_svg,
                "canonical_strokes_mm": canonical_strokes_mm,
                "gesteme_sequence": [],
                "mean_strokes": float(len(quill_strokes)),
                "mean_height": float(y1 - y0),
                "mean_width": float(x1 - x0),
                "mean_height_mm": tight_h_mm,
                "mean_width_mm": tight_w_mm,
                "mean_height_dmm": round(tight_h_mm * 10.0, 1),
                "mean_width_dmm": round(tight_w_mm * 10.0, 1),
                "inliers_count": 0,
                "outliers_count": 0,
                "outlier_ratio": 0.0,
                "sample_instances": [],
                "corpus_match": primary_match,
                "scheme_matches": scheme_matches,
            }
            alphabet_entries.append(entry)

            e_entry = dict(entry)
            e_entry["ductus_engine"] = "euler_bernoulli"
            e_entry["exemplar_svg_content"] = euler_svg
            euler_entries.append(e_entry)

        return {
            "corpus_type": manuscript_type,
            "induction_source": "ysig/learnable-typewriter",
            "sprite_sheet": str(masks_png_path.name),
            "canonical_alphabet_size": len(alphabet_entries),
            "total_glyphs": 0,
            "indexed_pages_count": 0,
            "alphabet": alphabet_entries,
            "euler_alphabet": euler_entries,
            "emergence_metadata": {
                "induction_mode": "learnable_typewriter_end_to_end",
                "raw_sprites": len(tiles),
                "filtered_lexical_archetypes": len(alphabet_entries),
            },
        }
