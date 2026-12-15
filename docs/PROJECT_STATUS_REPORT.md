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
| **1. `ingestion/`** | `metric_scale.py` (`MetricScaleCalibration`)<br>`recto_verso_bleed.py` (`RectoVersoBleedRemover`)<br>`ink_separation.py` (`NeuralHistoricalBinarizer` U-Net v4, `OpticalDensityDeconvolver`)<br>`binarization.py` (`Binarizer`)<br>`spatial_partitioner.py` (`SpatialWordPartitioner`)<br>`glyph_segmenter.py` (`GlyphSegmenter`)<br>`codicology.py` (Singulions + Davis 5 Scribes)<br>`image_registration.py` (`MultimodalFolioAligner`) | Physical `mm`/`dmm` calibration across DPIs; folio-agnostic **Recto/Verso Show-Through Subtraction** (`r <-> v` ECC affine registration); **Self-Supervised Residual Ink U-Net v4** (`NeuralHistoricalBinarizer`, 4-channel `RGB + 21 px Black Top-Hat` + 8-connected hysteresis tail preservation -> `<fid>_neural_ink.png`); Voronoi disjoint word masks; SIFT/RANSAC HD registration; Layfield-Davis (2026) Singulion order & Lisa Fagin Davis (2022) 5-Scribe registry. |
| **2. `vectorizer/`** | `forger_word_engine.py` (`ForgerWordEngine`)<br>`calligraphic_tracker.py` (`CalligraphicVectorizer`)<br>`calibrated_ductus_params.json`<br>`skeleton.py`, `stroke_graph.py`, `junction_resolver.py`<br>`export_format.py` (`VectorExporter`) | **Clean-room `forger_bezier_mm_v6` engine**: Voynich 40° beveled goose quill (`0.65 mm` max nib, 1–4 strokes/letter); Seraphinianus continuous left-to-right cursive ribbon (`2×` bicubic upscaling on `< 9 px/mm` crops, arc-length-proportional sampling, tangent-continuous Hierholzer Eulerian crossings, Piste 3 plugged-loop recovery); comparative Euler-Bernoulli skeleton (`cv2.approxPolyDP`), and physical-scale variable-width ribbon SVG export. |
| **3. `embeddings/`** | `word_decomposition.py` (`ForgerWordDecomposer`, `WordScribalEncoder`)<br>`multimodel_pipeline.py` (`enrich_corpus_forger`, `enrich_page_multimodel`)<br>`geometric_features.py`<br>`dinov2_embeddings.py` (`DINOv2EmbeddingEngine`) | Causal Word-Ductus-First word decomposition (`ForgerWordDecomposer`) and corpus-level enrichment (`enrich_corpus_forger`), partitioning contested crossing ink pixels strictly by stroke distance without premature vertical pixel slicing, plus cached 768-D Meta DINOv2 embeddings. |
| **4. `clustering/`** | `learnable_typewriter_alphabet.py` (`LearnableTypewriterAlphabetBuilder`)<br>`forger_glyph_composer.py` (`ForgerGlyphComposer`)<br>`glyph_catalogue.py` (`GlyphCatalogue`)<br>`closed_loop_refiner.py` (`ClosedLoopStage3Refiner`)<br>`corpus_matcher.py` (`CorpusCorrespondenceMatcher`)<br>`tokenizer.py` (`StrokeTokenizer`) | **Stage 3 Official `ysig/learnable-typewriter` vectorization (`LearnableTypewriterAlphabetBuilder`)**: slices learned `56×44` sprites (`55` Voynich / `36` Seraphinianus) and vectorizes each into physical-mm Calligraphic Ductus & Euler-Bernoulli SVGs.<br>**Forger two-tier induction & closed-loop refinement**: elementary Gestemes (`M01..Mnn`), Occam's Razor benched-gallows disentanglement (`cth -> ch + t`), Continuous Bézier Winding + DINOv2 16-D PCA (`GlyphCatalogue`), and Level A/B `ClosedLoopStage3Refiner`. |
| **5. `diagnostics/`** | `entropy.py`, `memory_dfa.py`, `compression.py`, `markov_fsa.py`, `benchmark_suite.py` | Shannon $H_1 / H_2$, DFA Hurst exponent $H$, LZMA/gzip/bz2 Kolmogorov ratios, Order-1/2/3 Markov transition determinism, and automated `BenchmarkSuite` evaluation. |
| **6. `generators/` & `models/`** | `timm_self_citation.py`, `rugg_cardan.py`, `baselines.py`, `seraphinianus.py`<br>`scribal_trainer.py`<br>`learnable_typewriter.py` (`DifferentiableTypewriter`) | Seeded deterministic synthetic controls (Timm self-citation, Rugg Cardan grille, 15th-c. Latin herbal, uniform noise), BnF Gallica medieval scribal trainer, and **Piste 1 PyTorch `DifferentiableTypewriter`** (end-to-end grayscale sprite learning + convolutional slot decoder, benchmarked via `scripts/run_learnable_typewriter_benchmark.py`). |

---

## 3. Operational Scripts & Common Workflows (`scripts/`)

### A. Run the Clean-Slate 11-Page Forger Workbench (Recommended Fast Workflow)
Run the clean-room `forger_bezier_mm_v6` + Closed-Loop Stage 3 pipeline across the 5 Voynich HD folios (`f1r..f3r`, with automatic `r <-> v` bleed-through subtraction) and 6 Codex Seraphinianus pages (`serafini_p011, p012, p013, p014, p016, p030`, with automatic 90° upright redressment & `2×` low-DPI upscaling):

```bash
python scripts/run_forger_workbench.py
python scripts/measure_stage3_reconstruction.py
python scripts/build_dynamic_grand_explorer.py --skip-catalogue
```

### B. Full-Codex Forger Regeneration & Stage 3 Official `ysig/learnable-typewriter`
```bash
# 1. Full-codex resumable Forger pipeline (225 Voynich + 352 Seraphinianus pages)
python scripts/run_full_codex_forger.py --workers 2

# 2. Export clean H=64 line-strip archives for Colab T4 GPU training
#    (see notebooks/VoynichDuctus_Official_Learnable_Typewriter_Colab.ipynb)
python scripts/export_learnable_typewriter_datasets.py

# 3. Direct local model_best.pth Stage 3 inference & physical-mm sprite vectorization
python scripts/run_learnable_typewriter_stage3.py --manuscript voynich --all
python scripts/run_learnable_typewriter_stage3.py --manuscript seraphinianus --all

# 4. Benchmark Neural Ink U-Net v4 vs. Beer-Lambert Optical Deconvolution
python scripts/benchmark_ink_separation.py
```

### C. Run the Paleographic Judge & Autonomous Self-Calibration Loop
Evaluate `CalligraphicVectorizer` on the 28-glyph multi-scribe Voynich + Seraphinianus trap panel and generate side-by-side visual proof plates (`scratch/ductus_judge/*.png`):

```bash
# Single diagnostic evaluation + visual proof plates
python scripts/autotune_ductus_loop.py --tag check

# Multi-round closed-loop self-calibration (persists optimal defaults to calibrated_ductus_params.json)
python scripts/autotune_ductus_loop.py --autotune --rounds 14
```

### D. Rebuild Only the Explorer & Live Corpus Statistics
```bash
python scripts/build_dynamic_grand_explorer.py
```

### E. Launch the Interactive Explorer & Run the Test Suite
```bash
# Launch http://localhost:8000/grand_glyph_explorer.html (or double-click launch_explorer.bat on Windows)
python data/processed/atlas_dataset/serve_multithreaded.py

# Run all deterministic unit & integration tests (76 tests)
pytest tests/ -v
```

---

## 4. Data Directory Lifecycle

- **`data/raw/`**: Immutable inputs (Yale IIIF HD scans, BnF Gallica plates, and `voynichese` XML word coordinates used strictly for SIFT/RANSAC registration and downstream concordance checks).
- **`data/intermediate/`**: Self-supervised Neural Ink U-Net checkpoint (`voynich_ink_unet.pt`), exported Stage 3 line archives (`lt_dataset_*.zip`), trained `ysig/learnable-typewriter` checkpoints (`learnable_typewriter_models/<ms>_extracted/model_best.pth`, `best_masks.png`), and DINOv2 patch cache (`dinov2_patch_cache.pkl`).
- **`data/processed/atlas_dataset/`**:
  - `voynich/pages/*.json`, `*.jpg`, & `*_neural_ink.png` (225 folios) + `voynich_alphabet_catalogue.json` + `voynich_lt_catalogue.json`
  - `seraphinianus/pages/*.json` & local `*.jpg` (371 pages; raster scans git-ignored for copyright compliance) + `seraphinianus_alphabet_catalogue.json` + `seraphinianus_lt_catalogue.json`
  - `grand_glyph_explorer.html`: Standalone dark-theme 4-panel interactive paleography workbench.
- **`releases/dataset_zips/`**: Partitioned `< 100 MB` vector coordinate & public-domain scan archives for GitHub distribution (`scripts/package_dataset_releases.py` / `scripts/unpack_dataset.py`).
