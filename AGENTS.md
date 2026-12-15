# AGENTS.md — Developer & AI Agent Collaboration Guide

## 1. System Overview & Purpose

`VoynichDuctus` is an open-source scientific pipeline for digital paleography, stroke vectorization, and computational linguistics. Its primary mission is to **decouple the analysis of the Voynich Manuscript (Beinecke MS 408) from subjective human transliteration schemes (like the EVA alphabet)**.

By converting raw high-resolution raster scans into topological stroke graphs and inferring scribal kinematics (*offline-to-online handwriting derendering*), the system discovers an **emergent, objective alphabet** via unsupervised clustering and tests it against formal information-theoretic diagnostic criteria.

---

## 2. Core Architectural Principles for AI Agents

When interacting with or extending this codebase, all AI agents must adhere to the following principles:

1. **Zero Translation Hallucination**:
   - Never attempt or claim to "translate" the Voynich manuscript into modern language without rigorous, verifiable ground truth.
   - Frame all deliverables around measurable geometric properties (ductus, stroke curvature, pen lift, thickness) and formal information-theoretic signatures (Kolmogorov complexity, Hurst exponent, conditional entropy).

2. **Decoupled Modularity**:
   - Maintain strict separation of concerns across the 6 pipeline stages: `ingestion` ➔ `vectorizer` ➔ `embeddings` ➔ `clustering` ➔ `diagnostics` ➔ `generators`.
   - Ensure every module is callable both via programmatic Python API and the CLI (`voynich_ductus.cli`).

3. **Deterministic & Reproducible Benchmarks**:
   - Any new generative model (e.g., variant of Timm's algorithm or combinatoric wheels) must be added under `voynich_ductus.generators` and exposed in `voynich_ductus.diagnostics.benchmark_suite`.
   - All tests must be deterministic when random seeds are provided.

4. **Zero Dead Code & Clean Fallbacks**:
   - Never retain deprecated shims, dead multi-model prototypes, or unimplemented adapter stubs. Keep only active, tested engines with clean deterministic CPU execution when GPU accelerators are unavailable.

5. **Mandatory Live Synchronization (Zero Hardcoded Stats)**:
   - Every regeneration or reprocessing of manuscript pages MUST dynamically rebuild **Unified Canonical Alphabets** and **`live_stats` (`BenchmarkSuite` + real page/word/glyph counts)** via `scripts/build_dynamic_grand_explorer.py` (which calls `rebuild_dual_catalogue_from_pages` + `compute_live_corpus_statistics`).
   - Never display hardcoded canonical counts, diagnostic metrics (`H1`, `H2`, `Hurst H`, `LZMA`), or extrapolated totals in `grand_glyph_explorer.html`. Every number shown in the Explorer or Help Guide must carry its exact corpus scope (e.g., *processed HD folios* vs *indexed dataset stubs* vs *seeded synthetic controls*), and archetype sample galleries (`max_samples=36`) must explicitly specify that instances are sorted by **ascending Euclidean distance to cluster medoid** (interleaved across processed folios).

6. **Convergence Over Proliferation (Converged 3-Stage Architecture)**:
   - The strategic objective is **NOT** to accumulate redundant segmentation tabs or ductus engines indefinitely, nor to mimic manual human transliterations (like *Voynichese*, where a human intuited an alphabet and transcribed folios by hand).
   - The laboratory has converged on a single clean **3-Stage Architecture**:
     1. **Stage 1 (Clean Ink Field)**: `RectoVersoBleedRemover` + self-supervised `NeuralHistoricalBinarizer` (U-Net v4 with 8-connected hysteresis tail preservation) on Voynich; upright redressment + `2×` low-DPI upscaling on Seraphinianus.
     2. **Stage 2 (Scribal Kinematics)**: `ForgerWordEngine` + `CalligraphicVectorizer` (`forger_bezier_mm_v6`) + Euler-Bernoulli `JunctionResolver` strictly in physical millimeters.
     3. **Stage 3 (Emergent Alphabet & Retro-Writing)**: Direct `ysig/learnable-typewriter` `model_best.pth` inference (`scripts/run_learnable_typewriter_stage3.py` + `LearnableTypewriterAlphabetBuilder`), complemented by `GlyphCatalogue` + `ClosedLoopStage3Refiner`.

7. **100%-Coverage Emergent Retro-Transcription**:
   - Because every ink component inside every word is assigned to an emergent canonical archetype (`G01..Gnn`, zero unindexed ink), the system supports **automatic retro-transcription** of words and folios into their emergent token sequence (`G07·G01·G12`) and canonical medoid glyphs — providing a direct generative reconstruction check against the raw scan (and, on Voynich words, side-by-side comparison with `EVA / Currier / v101` word transcriptions without displaying redundant `Currier`/`v101` cards on individual glyph/archetype cards).

---

## 3. Subsystems & Pipeline Specification

```
┌────────────────────────────────────────────────────────────────────────┐
│                        voynich_ductus Pipeline                         │
└────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────┐    ┌────────────────────┐    ┌─────────────────────┐
│ 1. Ingestion     │ ──▶│ 2. Vectorization   │ ──▶│ 3. Embeddings       │
│ - IIIF Client    │    │ - Medial Axis Skel │    │ - 16-D Geom Features│
│ - Sauvola / Wolf │    │ - Stroke Graph (NX)│    │ - Latent Projector  │
│ - Line / Word CC │    │ - Junction Resolver│    │   (PCA / Autoenc)   │
└──────────────────┘    └────────────────────┘    └─────────────────────┘
                                                             │
                                                             ▼
┌──────────────────┐    ┌────────────────────┐    ┌─────────────────────┐
│ 6. Ground Truth  │ ◀──│ 5. Diagnostics     │ ◀──│ 4. Clustering       │
│ - Timm Self-Cite │    │ - Shannon H1 / H2  │    │ - HDBSCAN / DBSCAN  │
│ - Rugg Cardan    │    │ - Hurst / DFA      │    │ - Tokenizer         │
│ - Latin Herbal   │    │ - Lempel-Ziv LZMA  │    │   (e.g. G01-G12)    │
│ - Random Noise   │    │ - Markov FSA Order │    │                     │
└──────────────────┘    └────────────────────┘    └─────────────────────┘
```

### 3.1 `ingestion`
- **Goal**: Fetch scans, calibrate physical resolution, and segment parchment into ink masks.
- **Key Classes**:
  - `MetricScaleCalibration` (`voynich_ductus.ingestion.metric_scale`): Converts between physical metric units (millimeters, tenths of a millimeter) and digital scan pixels across codices (Voynich Beinecke MS 408: 225 mm, Seraphinianus: 350 mm, Gallica: 280 mm). Guarantees scale-invariant thresholds for nib widths, dot impact footprints (diameter <= 0.55 mm / 5.5 dmm), min glyph extents (0.85 mm / 8.5 dmm), scale bands (`TINY <= 1.3 mm`, `CORE`, `TALL >= 2.6 mm`, `WIDE >= 2.4 mm`), and inter-word whitespace (1.1 mm).
  - `IIIFClient`: Handles Beinecke MS 408 native full-resolution IIIF master scans (`~2400–2500 x 3168–3390 px`, on-demand), standardizes folio IDs (e.g. `f001r`, `f067v2`).
  - `RectoVersoBleedRemover` (`voynich_ductus.ingestion.recto_verso_bleed`): Folio-agnostic `r <-> v` ECC affine registration and vellum translucency estimation to subtract verso show-through before ink extraction.
  - `NeuralHistoricalBinarizer` & `OpticalDensityDeconvolver` (`voynich_ductus.ingestion.ink_separation`): Self-supervised 4-channel Residual U-Net v4 (`RGB + 21 px Black Top-Hat`) with 8-connected hysteresis tail preservation (`<fid>_neural_ink.png`, pure `#FFFFFF` background, zero green-leaf show-through), plus Beer-Lambert 3-pigment optical deconvolution baseline.
  - `Binarizer`: Implements Sauvola ($k=0.2, R=128$, `4.1 mm` metric window) always on the **Natural** unenhanced grayscale scan, paired with **Local Ring-Contrast Cavity Recovery** (re-opening tight enclosed bowls such as `d`/`8` eyes despite optical ink bleed) and **Bounded 8-Connected Hysteresis** (`0.45 mm` tail halo) in `binarize_word_crop_hysteresis` — explicitly protecting interior closed holes (`core_holes`) so faint *déliés* tails are recovered outward without ever plugging `'o'/'a'/'d'` bowls (canvas `InkBoost` is display-only).
  - `LineSegmenter`: Projects profiles and connected components for line/word bounding boxes.
  - `SpatialWordPartitioner`: Guarantees strict disjoint spatial partitioning across all words on a page (zero shared parchment, Voronoi/watershed contested boundary arbitration).
  - `GlyphSegmenter`: Builds word masks & **MST-bridged word polygons** (`compute_ink_polygon`, preserving detached overhead loops like `sh`), extracts interior **loop hole polygons** (`compute_hole_polygons` down to `0.020 mm²`, punched out via `evenodd` clipping on isolated glyph crops), and assembles word components into glyphs with physical nib impact thresholding and supralinear diacritic decoupling.

### 3.2 `vectorizer`
- **Goal**: Convert 2D ink masks into biomechanically ordered $(y, x, w_{\text{px}})$ stroke trajectories governed strictly in physical millimeters (`mm`) by nib mechanics, muscular pressure, and motion economy, outputting the **Biomechanical Millimeter Quill-Bernoulli Ductus (40°)** alongside the bare **Euler-Bernoulli Topological Skeleton**.
- **Biomechanical Millimeter Quill-Bernoulli Laws (`CalligraphicVectorizer` + `VectorExporter`)**:
  - **Fixed Physical Instrument Scale (`mm`, Zero Box-Relative Auto-Scaling, `humanist_quill_mm_v4`)**:
    - **Voynich (`single_stroke_mode=False`, `max_strokes=4`)**: 15th-century Italian Humanist Cursive with a `40°` right-handed split goose quill ($w_{\text{nib}} \approx 0.45\text{ mm}$, chisel edge $\approx 0.13\text{ mm}$, max pressed *plein* $\le 0.92\text{ mm}$, Cartesian `atan2(-dy, dx)` bevel): continuous counter-clockwise (`CCW`) single-gesture closed loops (`o`, `e`, `8`, `9`), unbroken upward-left `[n]` finials, two-phase tall gallows (`k`, `t`, `p`, `f`: straight vertical hampes top-to-bottom first with Y-junction kink elimination, upper crossbar/loop second), and analytical 4-control-point Cubic Bézier fitting (`_fit_cubic_bezier_piece`).
    - **Codex Seraphinianus (`single_stroke_mode=True`)**: Continuous cursive nib ($w_{\text{nib}} \approx 0.42\text{ mm}$) entering at the leftmost free tip with **strict Left-to-Right progression (`x_start <= x_end`)**, tangent-continuous loop splicing, and decoupled supralinear/infralinear diacritics (`is_diacritic=True`).
    - **Sub-Nib Physical Impossibility Gate**: Marks $\le 0.55\text{ mm}$ ($\le 1.22 \, w_{\text{nib}}$) or $\text{area} \le 0.35\text{ mm}^2$ bypass trajectory tracking and derender strictly as stationary nib impacts (`is_impact=True`, $\text{length}=0.0\text{ mm}$).
    - **Macro / Non-Scribal Ceiling**: Shapes $> 15\text{ mm}$ or ink walls $> 3 \, w_{\text{nib}}$ keep physical nib width capped at $\le 0.92\text{ mm}$ (`is_macro_non_scribal=True`), and `VectorExporter.to_svg` renders true variable-width nib + pressure ribbons in real physical scale (`min_view = 1.60 mm`, zero `glyph_dim` percentage scaling).
  - **Minimum Biomechanical Action & Hole-Safe Pressure Profiling**:
    - Built directly on the homotopy-preserving medial skeleton graph (preserving 100% of closed Euler loop cycles and stem-to-bowl Eulerian trails without artificial loop amputation), splicing `'3'`-shaped cusp tongues (`_splice_cusp_tongues`), chaining junctions when on-vellum bend cost in `mm` beats pen-lift cost $C_{\text{lift}} = 1.45\text{ mm}$, minimizing hand air-travel + anti-grain quill gouging across strokes, and inferring smooth muscular pressure $p(s)$ clamped outside interior loop cavities (`dist_to_hole`).
- **Key Classes**:
  - `ForgerWordEngine`: 1-pass continuous grayscale word-level Bézier pursuit (`forger_bezier_mm_v6`).
  - `CalligraphicVectorizer`: Direct 40° beveled quill Bézier silhouette fitter and single-stroke continuous cursive tracker (with Piste 3 plugged-loop recovery).
  - `Skeletonizer`: Cython `skeletonize` + Euclidean distance transform for stroke width profiling (*plein/délié*), with `medial_axis` backwards compatibility.
  - `StrokeGraphExtractor`: Vectorized `cv2.filter2D` 8-connectivity degree maps to `NetworkX` graph isolating path segments between critical nodes (degree $\neq 2$).
  - `JunctionResolver`: Resolves crossing ambivalences via minimum bending energy (Euler-Bernoulli) and applies 15th-century right-handed scribal priors with the 1–4 stroke ceiling; generates the comparative **Euler-Bernoulli Skeleton Ductus** displayed alongside every glyph.
  - `VectorExporter`: Exports standardized SVG (with kinematic color mapping and custom `data-order` attributes) and structured JSON.

### 3.3 `embeddings` & `word_decomposition`
- **Goal**: Continuous numerical representation of strokes/glyphs and **causal Word-Ductus-First ("Forger", `forger_bezier_mm_v6`) word reconstruction & decomposition** (`ForgerWordDecomposer` + `ForgerWordEngine` + `ForgerGlyphComposer`).
- **Causal Forger Architecture (`ForgerWordEngine` + `ForgerGlyphComposer`)**:
  1. **1-Pass Continuous Grayscale Bézier Pursuit (`ForgerWordEngine.reconstruct_word_strokes`)**: Reconstructs continuous word envelopes $I_{\text{ink}}(y, x) \in [0, 1]$ left-to-right with 40° beveled quill / cursive Bézier trajectories, subtracting rendered ink from the residual $R(y, x)$ (zero premature vertical pixel slicing, zero EVA priors).
  2. **Elementary Gesteme Discovery (`M01..Mnn`)**: Induces ~12–18 canonical elementary scribal gestures via Ward + Kneedle-Fisher in physical millimeters.
  3. **Occam's Razor Gallows Disentanglement & Spatial BPE/MDL Composition (`ForgerGlyphComposer`)**: Separates superposed benched gallows (`cth -> ch + t`, `ckh -> ch + k`), composes touching/co-occurring open strokes via PMI/MDL, and partitions contested crossing pixels strictly by stroke distance.
- **Key Classes**:
  - `ForgerWordDecomposer` (in `voynich_ductus.embeddings.word_decomposition`) & `ForgerWordEngine` (in `voynich_ductus.vectorizer.forger_word_engine`).
  - `WordScribalEncoder`: Deterministic 1D reading-axis trajectory encoder $Z(x) \in \mathbb{R}^{32}$.
  - `GeometricFeatureExtractor`: 16-D invariant descriptors (bounded closed-loop tortuosity, aspect ratio, entry/exit tangents, full-360° 5-bin length-weighted orientation histograms).
  - `StrokeLatentProjector`: Normalization and dimensionality reduction (PCA / VAE).
  - `DINOv2EmbeddingEngine`: Meta DINOv2 self-supervised 768-D visual features (with persistent SHA-1 patch cache `dinov2_patch_cache.pkl`) projected via 16-D PCA and combined with physical logarithmic scale invariants ($\log h, \log w, \log \text{area}$).

### 3.4 `clustering`
- **Goal**: Parameter-free Unsupervised Emergent Alphabet induction (`GlyphCatalogue(target_alphabet_size=None)`) and Two-Tier Gesteme/Glyph tokenization (`Mxx -> Gxx`).
- **Continuous Bézier Emergence & Generative Forger Gate**:
  - **Continuous Bézier Winding (Zero Rigid `0L/1L` Pixel-Hole Walls)**: Uses continuous signed winding, curvature turning, soft loop closure, and a `10x10` fixed-mm rendered Bézier canvas (stratified only by physical scale regime `TINY / CORE / TALL / WIDE`), so a $345^\circ$ slightly-open `'o'` merges naturally with a $360^\circ$ closed `'o'`.
  - **Generative Substitutability Gate (`_apply_generative_forger_gate`)**: Splits impure compromise clusters (`>= 22%` members with rendered Bézier `IoU < 0.44`) and merges near-duplicate medoids (`IoU >= 0.72` at matching `mm` scale), exporting `canonical_strokes_mm` per `Gxx` for **Full-Page Canonical `Gxx` Retro-Writing** in `grand_glyph_explorer.html`.
  - **Parameter-Free Kneedle-Fisher Emergence (`_discover_emergent_clusters`)**: Within each topological stratum, builds exact Ward dendrograms, expands a global priority frontier ordered by the Fisher modal separation-to-dispersion ratio $\rho = \|\mu_L - \mu_R\|_2 / \sigma_{\text{within}}$, and selects the emergent alphabet size $K^*$ at the Kneedle maximum-curvature rate-distortion elbow (zero hardcoded `28` or `45` targets).
  - **Post-Scaled Joint Kinematic & DINOv2 Feature Space (`GlyphCatalogue.extract_glyph_features`)**: Combines kinematic ductus descriptors, metric scale (mm), and $L_2$-normalized **16-D PCA projection of 768-D DINOv2 embeddings**, applying subspace weights **after** `StandardScaler` so coarse 8x8 ink grid pixels cannot overwhelm geometry.
  - **Live Counts & Multi-Folio Sampling (`max_samples=36`)**: Archetype counts reflect real observed occurrences across the active processed pages (zero extrapolated corpus totals). Up to **36 conformant instances sorted by ascending Euclidean distance to cluster medoid** (interleaved round-robin across processed folios) are embedded per archetype.
  - **Transliteration Cross-Referencing (`CorpusCorrespondenceMatcher`)**: On glyph/archetype views, displays `EVA` (morphological match) and `Voynichese 2014 XML` (empirical token-vote purity); `Currier` and `v101` are displayed exclusively at the **word transcription level** (`EVA · Currier · v101`) alongside the emergent retro-transcription sequence.
- **Key Classes**:
  - `LearnableTypewriterAlphabetBuilder`: Slices official `ysig/learnable-typewriter` `best_masks.png` (`56×44` tiles) and vectorizes every learned sprite (`55` Voynich / `36` Seraphinianus) into physical-millimeter Calligraphic Ductus and Euler-Bernoulli SVGs.
  - `ForgerGlyphComposer`: Elementary Gesteme (`Mxx`) discovery, Occam's Razor benched-gallows disentanglement (`cth -> ch + t`), and spatial BPE/MDL glyph composition.
  - `GlyphClusterer` & `GlyphCatalogue`: Continuous Bézier winding + DINOv2 16-D PCA & Kinematic Ductus clustering (Kneedle-Fisher emergence + Generative Substitutability Gate + `48×48` consensus medoids).
  - `ClosedLoopStage3Refiner`: Level A local `(dx, dy, sx, sy)` affine registration & conservative reassignment + Level B 1D Viterbi DP word re-segmentation.
  - `StrokeTokenizer`: Generates unbiased token sequences (e.g. `G01-G04-G12`).

### 3.5 `diagnostics`
- **Goal**: Mathematical discrimination between language, cipher, and mechanical gibberish.
- **Key Classes**:
  - `ShannonEntropyAnalyzer`: Computes $H_1$ and conditional 2nd-order entropy $H_2$.
  - `LongRangeMemoryAnalyzer`: Detrended Fluctuation Analysis (DFA) on word recurrence intervals to measure the Hurst parameter $H$.
  - `CompressibilityAnalyzer`: Lossless compression ratios (gzip, bz2, lzma) approximating Kolmogorov complexity.
  - `MarkovAutomatonAnalyzer`: Evaluates transition determinism under order-1/2/3 Markov assumptions.
  - `BenchmarkSuite`: Automated evaluation engine producing comparative Markdown tables and JSON summaries (invoked dynamically during explorer generation for `live_stats`).

### 3.6 `generators`
- **Goal**: Synthetic adversarial baselines.
- **Key Classes**:
  - `TimmSelfCitationGenerator`: Torsten Timm's self-citation algorithm (sliding memory buffer + stochastic mutations).
  - `RuggCardanGenerator`: Gordon Rugg's Cardan grille across combinatorial syllable tables.
  - `BaselineGenerator`: Authentic 15th-century Latin herbal texts (Pseudo-Apuleius / Circa Instans), uniform noise, and Markov babblers.

### 3.7 `gallica, medieval calibration & open-source SOTA references`
- **Goal**: Curate 3 authentic 14th/15th-century French & Latin herbal codices digitized by Bibliothèque nationale de France (BnF) to benchmark neural scribal recognizers (`ScribalKinematicFlowNet`, `ScribalContrastiveEmbeddingNet`) against geometric ductus engines, calibrate medieval quill priors, and evaluate open-source paleography/derendering architectures:
  - **Joint Unsupervised Segmentation, Archetype Discovery & Retro-Transcription**: *The Learnable Typewriter* (`ysig/learnable-typewriter`, ICDAR Best Paper, LIGM École des Ponts — evaluated on the Copiale cipher & medieval charters) & *DTI-Sprites* (`monniert/dti-clustering`).
  - **Medieval HTR & Baseline Segmentation**: `Kraken` (`mittagessen/kraken`, LGPL) & `PyLaia` (`jpuigcerver/PyLaia`, MIT).
  - **Offline-to-Online Derendering & Differentiable Stroke Fitting**: Google Research `InkSight` (`google-research/inksight`, `Derendering/InkSight-Small-p`) & Weighted Bézier Stroke Reconstruction (`hzwer/Stroke-basedCharacterReconstruction`).
- **Key Classes**:
  - `GallicaManuscriptClient`: Standardizes Gallica ARK identifiers (`latin_6823` = `ark:/12148/btv1b6000517p`, `latin_6862` = `ark:/12148/btv1b84262821`, `francais_12322` = `ark:/12148/btv1b90610505`) and fetches IIIF plates.
  - `MedievalScribalTrainer`: Offline trainer (`scripts/train_on_gallica_pdfs.py`) for competitive neural models; runtime extraction applies deterministic geometric priors directly.
  - `DifferentiableTypewriter` (`voynich_ductus.models.learnable_typewriter`): Native PyTorch CPU/GPU differentiable sprite-slot typewriter (Piste 1 benchmark).

---

## 4. Guidelines for Future Agent Tasks

### When adding a new stroke extraction model:
1. Implement the extractor under `voynich_ductus.vectorizer` (alongside `ForgerWordEngine` and `CalligraphicVectorizer`).
2. Ensure it outputs standard stroke dictionaries containing `stroke_id`, `points: [(y, x, width)]`, and `order_index` calibrated in physical millimeters via `MetricScaleCalibration`.
3. Add a corresponding unit test in `tests/test_vectorizer.py`.

### When adding a new diagnostic metric:
1. Place the estimator class in `voynich_ductus.diagnostics`.
2. Connect the metric into `BenchmarkSuite.evaluate_corpus()`.
3. Update `voynich_ductus.utils.io.BenchmarkFormatter.to_markdown_table()` so the CLI output includes the new column.

### Running Tests
Always verify code changes by running:
```bash
pytest tests/ -v
```

---

## 5. Coding Standards
- Python 3.9+ compatible.
- Type annotations on all public methods (`typing.List`, `typing.Dict`, `typing.Tuple`, `typing.Optional`, `typing.Union`).
- Comprehensive docstrings explaining theoretical rationale and mathematical equations.
- Non-interactive matplotlib backend (`matplotlib.use("Agg")`) for headless execution.
- **Strict English UI**: All user interfaces, dashboards, visualizers, and web explorers (including HTML/CSS/JS labels, buttons, comboboxes, tooltips, status banners, inspector details, and codicological notes) must be written exclusively in English.
