# VoynichDuctus — Architecture, Subsystem Inventory & Operations Guide

> **Role of this document (`docs/PROJECT_STATUS_REPORT.md`)**:  
> This file is the **practical engineering & operations guide** for developers arriving on the repository: what every package and script does, how data flows across disk, how to run selective vs. full reprocessing, how to run the closed-loop Paleographic Judge (`autotune_ductus_loop.py`), and how the documentation is organized.

---

## 1. Documentation Map (Where to Find Everything)

To avoid scattered or overlapping files, all project documentation is consolidated into three complementary documents (plus `AGENTS.md`):

| File | Audience & Exact Purpose |
| :--- | :--- |
| [`../README.md`](../README.md) | **Main Entry Point, Visual Tour, Live Stats & Roadmap**: Overview of the laboratory, screenshots of the 4-panel `grand_glyph_explorer.html` UI, live auto-synchronized corpus & `BenchmarkSuite` tables, **Scientific & Engineering Roadmap**, quickstart, and Python API examples. |
| [`PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md`](PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md) | **Unified Paleographic Synthesis & Complete `v6` Forger Specification**: Epistemic critique of EVA circularity, grounding in Lisa Fagin Davis (2022) 5 Scribes & Layfield-Davis (2026) Singulions, millimeter calibration, causal 1-pass Forger Bézier word pursuit (`ForgerWordEngine`), two-tier Gesteme (`Mxx`) & MDL/Occam glyph composition (`ForgerGlyphComposer`), Continuous Bézier Clustering + Generative Substitutability Gate (`Gxx`), and comparative diagnostics. |
| [`PROJECT_STATUS_REPORT.md`](PROJECT_STATUS_REPORT.md) *(this file)* | **Architecture, Module Inventory & Operations Guide**: Package-by-package map of `src/voynich_ductus/`, fast 11-page Forger workbench vs. full-codex CLI workflows, and 4-tier data lifecycle. |
| [`../AGENTS.md`](../AGENTS.md) | **Developer & AI Collaboration Contract**: Mandatory architectural invariants (anti-circularity firewall, zero translation claims, zero hardcoded stats, strict English UI, and test requirements). |

---

## 2. Subsystem & Module Inventory (`src/voynich_ductus/`)

| Stage / Package | Key Modules & Classes | Operational Role |
| :--- | :--- | :--- |
| **1. `ingestion/`** | `metric_scale.py` (`MetricScaleCalibration`)<br>`binarization.py` (`Binarizer`)<br>`spatial_partitioner.py` (`SpatialWordPartitioner`)<br>`glyph_segmenter.py` (`GlyphSegmenter`)<br>`codicology.py` (Singulions + Davis 5 Scribes)<br>`image_registration.py` (`MultimodalFolioAligner`) | Physical `mm`/`dmm` calibration across DPIs; Sauvola + ring-contrast cavity recovery + hole-safe hysteresis; Voronoi disjoint word masks; MST word envelopes & `evenodd` loop holes; SIFT/RANSAC HD registration; Layfield-Davis (2026) Singulion order & Lisa Fagin Davis (2022) 5-Scribe registry + forensic `[n]`/`[k]`/`[f]`/`bridge-gallows` profiler. |
| **2. `vectorizer/`** | `forger_word_engine.py` (`ForgerWordEngine`)<br>`calligraphic_tracker.py` (`CalligraphicVectorizer`)<br>`calibrated_ductus_params.json`<br>`skeleton.py`, `stroke_graph.py`, `junction_resolver.py`<br>`export_format.py` (`VectorExporter`) | **Causal `forger_bezier_mm_v6` engine**: 1-pass left-to-right Bézier quill pursuit directly on continuous grayscale word envelopes `I_ink(y, x)` with collinear ink-residual subtraction (`ForgerWordEngine`), 40° beveled goose quill on Voynich & tangent-guided Chinese-Postman cursive tour + $C^1$ trochoid micro-loops on Seraphinianus, comparative Euler-Bernoulli skeleton, and physical-scale variable-width ribbon SVG export. |
| **3. `embeddings/`** | `word_decomposition.py` (`ForgerWordDecomposer`, `WordScribalEncoder`)<br>`multimodel_pipeline.py` (`enrich_corpus_forger`, `enrich_page_multimodel`)<br>`geometric_features.py` | Causal Word-Ductus-First word decomposition (`ForgerWordDecomposer`) and corpus-level enrichment (`enrich_corpus_forger`), partitioning contested crossing ink pixels strictly by stroke distance without premature vertical pixel slicing. |
| **4. `clustering/`** | `forger_glyph_composer.py` (`ForgerGlyphComposer`)<br>`glyph_catalogue.py` (`GlyphCatalogue`)<br>`corpus_matcher.py` (`CorpusCorrespondenceMatcher`)<br>`tokenizer.py` (`StrokeTokenizer`) | Two-tier induction: (1) elementary **Gestemes (`M01..Mnn`)** + Occam's Razor benched-gallows disentanglement (`cth -> ch + t`) + corpus spatial BPE/MDL composition; (2) **Canonical Glyph Archetypes (`G01..Gnn`)** via Continuous Bézier Winding + Fixed-MM Canvas + 16-D PCA DINOv2 + **Generative Substitutability Split/Merge Gate** (eliminating `0L/1L` duplicate archetypes and exporting `canonical_strokes_mm` for Full-Page Forger Retro-Writing). |
| **5. `diagnostics/`** | `entropy.py`, `memory_dfa.py`, `compression.py`, `markov_fsa.py`, `benchmark_suite.py` | Shannon $H_1 / H_2$, DFA Hurst exponent $H$, LZMA/gzip/bz2 Kolmogorov ratios, Order-1/2/3 Markov transition determinism, and automated `BenchmarkSuite` evaluation. |
| **6. `generators/` & `models/`** | `timm_self_citation.py`, `rugg_cardan.py`, `baselines.py`, `seraphinianus.py`, `scribal_trainer.py` | Seeded deterministic synthetic controls (Timm self-citation, Rugg Cardan grille, 15th-c. Latin herbal, uniform noise) and BnF Gallica medieval scribal calibration trainer. |

---

## 3. Operational Scripts & Common Workflows (`scripts/`)

### A. Run the Clean-Slate 11-Page Forger Workbench (Recommended Fast Workflow — ~2–3 min)
Run the causal `forger_bezier_mm_v6` pipeline across the 5 Voynich HD folios (`f1r..f3r`) and 6 Codex Seraphinianus pages (`serafini_p002..p010, p030`), purging any legacy pre-Forger glyphs and inducing fresh Gesteme (`Mxx`) + Canonical Archetype (`Gxx`) catalogues from scratch:

```bash
python scripts/run_forger_workbench.py
python scripts/build_dynamic_grand_explorer.py --skip-catalogue
```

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
