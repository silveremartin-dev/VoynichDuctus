# VoynichDuctus — Architecture, Subsystem Inventory & Operations Guide

> **Role of this document (`docs/PROJECT_STATUS_REPORT.md`)**:  
> This file is the **practical engineering & operations guide** for developers arriving on the repository: what every package and script does, how data flows across disk, how to run selective vs. full reprocessing, how to run the closed-loop Paleographic Judge (`autotune_ductus_loop.py`), and how the documentation is organized.

---

## 1. Documentation Map (Where to Find Everything)

To avoid scattered or overlapping files, all project documentation is consolidated into three complementary documents (plus `AGENTS.md`):

| File | Audience & Exact Purpose |
| :--- | :--- |
| [`../README.md`](../README.md) | **Main Entry Point, Visual Tour, Live Stats & Roadmap**: Overview of the laboratory, screenshots of the 4-panel `grand_glyph_explorer.html` UI, live auto-synchronized corpus & `BenchmarkSuite` tables, **Scientific & Engineering Roadmap**, quickstart, and Python API examples. |
| [`PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md`](PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md) | **Unified Paleographic Synthesis & Complete `v4` Model Specification**: Epistemic critique of EVA circularity, grounding in Lisa Fagin Davis (2022) 5 Scribes & Layfield-Davis (2026) Singulions, millimeter calibration, `GenerativeTypewriterDecomposer` + closed-loop word recutting, Voynich Humanist Cursive vs. Seraphinianus Left-to-Right laws, 4-pt Cubic Bézier fitting, Paleographic Judge equations, and comparative diagnostics. |
| [`PROJECT_STATUS_REPORT.md`](PROJECT_STATUS_REPORT.md) *(this file)* | **Architecture, Module Inventory & Operations Guide**: Package-by-package map of `src/voynich_ductus/`, fast selective vs. full-codex CLI workflows, and 4-tier data lifecycle. |
| [`../AGENTS.md`](../AGENTS.md) | **Developer & AI Collaboration Contract**: Mandatory architectural invariants (anti-circularity firewall, zero translation claims, zero hardcoded stats, strict English UI, and test requirements). |

---

## 2. Subsystem & Module Inventory (`src/voynich_ductus/`)

| Stage / Package | Key Modules & Classes | Operational Role |
| :--- | :--- | :--- |
| **1. `ingestion/`** | `metric_scale.py` (`MetricScaleCalibration`)<br>`binarization.py` (`Binarizer`)<br>`spatial_partitioner.py` (`SpatialWordPartitioner`)<br>`glyph_segmenter.py` (`GlyphSegmenter`)<br>`codicology.py` (Singulions + Davis 5 Scribes)<br>`image_registration.py` (`MultimodalFolioAligner`) | Physical `mm`/`dmm` calibration across DPIs; Sauvola + ring-contrast cavity recovery + hole-safe hysteresis; Voronoi disjoint word masks; MST word envelopes & `evenodd` loop holes; SIFT/RANSAC HD registration; Layfield-Davis (2026) Singulion order & Lisa Fagin Davis (2022) 5-Scribe registry + forensic `[n]`/`[k]`/`[f]`/`bridge-gallows` profiler. |
| **2. `vectorizer/`** | `calligraphic_tracker.py` (`CalligraphicVectorizer`)<br>`calibrated_ductus_params.json`<br>`skeleton.py`, `stroke_graph.py`, `junction_resolver.py`<br>`export_format.py` (`VectorExporter`) | **`humanist_quill_mm_v4` engine**: 40° beveled goose quill on Voynich (CCW loops, unbroken `[n]` finials, 2-phase straight-stem gallows, 4-pt Cubic Bézier spines) & strict Left-to-Right continuous cursive tour (`x_start <= x_end`) + detached diacritics on Seraphinianus; comparative Euler-Bernoulli skeleton; physical-scale variable-width ribbon SVG export. |
| **3. `embeddings/`** | `word_decomposition.py` (`GenerativeTypewriterDecomposer`, `WordScribalEncoder`)<br>`multimodel_pipeline.py` (`enrich_page_multimodel`)<br>`geometric_features.py` | Unsupervised `24×24` sprite dictionary + Viterbi MDL word segmentation coupled with **closed-loop `refine_glyph_slices_with_ductus`** (splitting wide 4-stroke-saturated compounds); shared gentle multi-worker page enrichment pipeline. |
| **4. `clustering/`** | `glyph_catalogue.py` (`GlyphCatalogue`)<br>`corpus_matcher.py` (`CorpusCorrespondenceMatcher`)<br>`tokenizer.py` (`StrokeTokenizer`) | Parameter-free Kneedle-Fisher natural archetype emergence (`0L / 1L / 2+L` $\times$ `TINY / CORE / TALL / WIDE`) over post-scaled kinematic ductus + 16-D PCA DINOv2 embeddings; 36 medoid-sorted multi-folio samples per archetype; downstream EVA/Voynichese cross-referencing. |
| **5. `diagnostics/`** | `entropy.py`, `memory_dfa.py`, `compression.py`, `markov_fsa.py`, `benchmark_suite.py` | Shannon $H_1 / H_2$, DFA Hurst exponent $H$, LZMA/gzip/bz2 Kolmogorov ratios, Order-1/2/3 Markov transition determinism, and automated `BenchmarkSuite` evaluation. |
| **6. `generators/` & `models/`** | `timm_self_citation.py`, `rugg_cardan.py`, `baselines.py`, `seraphinianus.py`, `scribal_trainer.py` | Seeded deterministic synthetic controls (Timm self-citation, Rugg Cardan grille, 15th-c. Latin herbal, uniform noise) and BnF Gallica medieval scribal calibration trainer. |

---

## 3. Operational Scripts & Common Workflows (`scripts/`)

### A. Reprocess a Subset of Pages (Recommended Fast Workflow — ~1–2 min)
You do **not** need to reprocess all 596 pages to test or inspect model improvements. Use `--pages` to reprocess only the first 5 text pages of each manuscript (plus `serafini_p030` preloaded in the Explorer) and dynamically synchronize `grand_glyph_explorer.html` + `README.md`:

```bash
python scripts/reprocess_full_codex.py --force --pages "f1r,f1v,f2r,f2v,f3r,serafini_p002,serafini_p004,serafini_p006,serafini_p008,serafini_p010,serafini_p030" --workers 3
```

*(Add `--skip-explorer` if you only want to update the page `.json` files without rebuilding the unified catalogues and HTML Explorer; or omit `--pages` to run resumable checkpointed reprocessing across all 225 Voynich + 371 Seraphinianus pages.)*

### B. Run the Paleographic Judge & Autonomous Self-Calibration Loop
Evaluate `CalligraphicVectorizer` on the 28-glyph multi-scribe Voynich + Seraphinianus trap panel and generate side-by-side visual proof plates (`scratch/ductus_judge/*.png`):

```bash
# Single diagnostic evaluation + visual proof plates
python scripts/autotune_ductus_loop.py --tag check

# Multi-round closed-loop self-calibration (persists optimal defaults to calibrated_ductus_params.json)
python scripts/autotune_ductus_loop.py --autotune --rounds 14
```

### C. Rebuild Only the Explorer & Live Corpus Statistics
```bash
python scripts/build_dynamic_grand_explorer.py
```

### D. Launch the Interactive Explorer & Run the Test Suite
```bash
# Launch http://localhost:8000/grand_glyph_explorer.html (or double-click launch_explorer.bat on Windows)
python data/processed/atlas_dataset/serve_multithreaded.py

# Run all 68 deterministic unit & integration tests
pytest tests/ -v
```

---

## 4. Data Directory Lifecycle

- **`data/raw/`**: Immutable inputs (Yale IIIF HD scans, BnF Gallica plates, and `voynichese` XML word coordinates used strictly for SIFT/RANSAC registration and downstream concordance checks).
- **`data/processed/atlas_dataset/`**:
  - `voynich/pages/*.json` & `*.jpg` (225 folios) + `voynich_alphabet_catalogue.json`
  - `seraphinianus/pages/*.json` & local `*.jpg` (371 pages; raster scans git-ignored for copyright compliance) + `seraphinianus_alphabet_catalogue.json`
  - `grand_glyph_explorer.html`: Standalone dark-theme 4-panel interactive paleography workbench.
- **`releases/dataset_zips/`**: Partitioned `< 100 MB` vector coordinate archives for GitHub distribution (`scripts/package_dataset_releases.py` / `scripts/unpack_dataset.py`).
