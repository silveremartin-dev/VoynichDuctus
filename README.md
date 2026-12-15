# VoynichDuctus: An Experimental Digital Paleography Laboratory for Autonomous Word, Letter & Glyph Recognition, Kinematic Ductus Reconstruction & Unsupervised Archetype Induction

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab (Native)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/VoynichDuctus/blob/main/notebooks/VoynichDuctus_Learnable_Typewriter_Colab.ipynb)
[![Open In Colab (Official ysig/learnable-typewriter)](https://img.shields.io/badge/Colab-Official%20Learnable%20Typewriter%20(T4)-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/silveremartin-dev/VoynichDuctus/blob/main/notebooks/VoynichDuctus_Official_Learnable_Typewriter_Colab.ipynb)
[![Paleography: Autonomous Ductus Lab](https://img.shields.io/badge/paleography-autonomous%20ductus%20lab-brightgreen.svg)]()
[![Corpora: Voynich | Seraphinianus | Gallica BnF | Extensible](https://img.shields.io/badge/corpora-Voynich%20%7C%20Seraphinianus%20%7C%20BnF%20%7C%20Extensible-purple.svg)]()
[![Diagnostics: H1 | H2 | DFA | LZMA | Markov](https://img.shields.io/badge/diagnostics-H1%20%7C%20H2%20%7C%20DFA%20%7C%20LZMA%20%7C%20Markov-orange.svg)]()

> **More than a Voynich tool: an open-source experimental paleography laboratory.**  
> Although named **VoynichDuctus** after its historical testbed (*Beinecke MS 408*), this framework is a **universal, script-agnostic computational laboratory** built to perform **fully automatic recognition of lines, words, letters, and glyphs**, **reconstruct dynamic scribal ductus** (*offline-to-online stroke derendering*), and **induce canonical alphabet archetypes via unsupervised machine learning**—with zero reliance on human transcription schemes.  
> Currently deployed across the **Voynich Manuscript** (225 folios), Luigi Serafini's asemic **Codex Seraphinianus** (371 pages), and **14th/15th-century BnF Gallica medieval codices**, its modular metric-calibrated architecture is directly extensible to any historical manuscript, undeciphered script, or calligraphic corpus.

![VoynichDuctus Grand Glyph Explorer — 4-Panel Interactive Workbench](docs/images/01_voynich_4panel_word_inspector.png)

---

## Table of Contents

- [1. What VoynichDuctus Does: An Experimental Laboratory for Autonomous Script Recognition & Ductus Induction](#1-what-voynichductus-does-an-experimental-laboratory-for-autonomous-script-recognition--ductus-induction)
- [2. Visual Tour & Interactive Grand Glyph Explorer (`grand_glyph_explorer.html`)](#2-visual-tour--interactive-grand-glyph-explorer-grand_glyph_explorerhtml)
  - [2.1 Synchronized 4-Panel Workbench & Word-Level Ductus Inspector](#21-synchronized-4-panel-workbench--word-level-ductus-inspector)
  - [2.2 Glyph-Level Dual-Ductus Comparison (Quill 40° vs. Euler-Bernoulli Skeleton)](#22-glyph-level-dual-ductus-comparison-quill-40-vs-euler-bernoulli-skeleton)
  - [2.3 Clean-Room 3-Stage Progression: Scan → Continuous Bézier Ductus → Canonical `Gxx` Rewrite](#23-clean-room-3-stage-progression-scan--continuous-bézier-ductus--canonical-gxx-rewrite)
  - [2.4 Unsupervised Canonical Alphabet & Medoid Catalogue](#24-unsupervised-canonical-alphabet--medoid-catalogue)
  - [2.5 Cross-Folio Archetype Variations & 1-Click Page Localization](#25-cross-folio-archetype-variations--1-click-page-localization)
  - [2.6 Codex Seraphinianus: Continuous Cursive Ribbon & Authentic Manuscript Medoids](#26-codex-seraphinianus-continuous-cursive-ribbon--authentic-manuscript-medoids)
  - [2.7 Built-In Scientific Methodology, Ductus Calibration & Live Diagnostics](#27-built-in-scientific-methodology-ductus-calibration--live-diagnostics)
- [3. The Epistemic Trap: Human Transliteration Bias & The Anti-Circularity Firewall](#3-the-epistemic-trap-human-transliteration-bias--the-anti-circularity-firewall)
- [4. End-to-End Converged Architecture & Anti-Circularity Pipeline](#4-end-to-end-converged-architecture--anti-circularity-pipeline)
- [5. Autonomous Multi-Scale Recognition: From Raw Parchment to Disjoint Words & Word Decomposition](#5-autonomous-multi-scale-recognition-from-raw-parchment-to-disjoint-words--word-decomposition)
- [6. Biomechanical Millimeter Quill-Bernoulli Kinematics (`forger_bezier_mm_v6`)](#6-biomechanical-millimeter-quill-bernoulli-kinematics-forger_bezier_mm_v6)
- [7. Unsupervised Emergent Alphabet Induction (`LearnableTypewriterAlphabetBuilder` & `GlyphCatalogue`)](#7-unsupervised-emergent-alphabet-induction-learnabletypewriteralphabetbuilder--glyphcatalogue)
- [8. Popperian Falsification (Proposition 4)](#8-popperian-falsification-proposition-4)
- [9. Live Corpus Statistics, Diagnostics & Roadmap](#9-live-corpus-statistics-diagnostics--roadmap)
  - [9.A Live Synchronized Database Scope & Information-Theoretic Benchmark](#a-live-synchronized-database-scope--information-theoretic-benchmark)
  - [9.B Principal Quantitative Results (Forger Closed-Loop & Official Learnable Typewriter)](#b-principal-quantitative-results-forger-closed-loop--official-learnable-typewriter)
  - [9.C Honest Scientific Self-Critique & Roadmap](#c-honest-scientific-self-critique--roadmap)
- [10. Extending the Laboratory to New Manuscripts & Writing Systems](#10-extending-the-laboratory-to-new-manuscripts--writing-systems)
- [11. Installation, Zero-Recomputation Quickstart & CLI](#11-installation-zero-recomputation-quickstart--cli)
- [12. Repository Architecture & 4-Tier Data Lifecycle](#12-repository-architecture--4-tier-data-lifecycle)
- [13. Public Datasets, Archive.org Sources & Copyright Policy](#13-public-datasets-archiveorg-sources--copyright-policy)
- [14. License](#14-license)

---

## 1. What VoynichDuctus Does: An Experimental Laboratory for Autonomous Script Recognition & Ductus Induction

**What does this project actually do?**  
Give `VoynichDuctus` raw scans of any manuscript—whether historical, undeciphered, or completely invented—and it executes a **100% automated, end-to-end paleographical analysis without any human intervention or prior alphabet**:

1. **Automatic Spatial Recognition & Causal "Forger" Word Reconstruction (Lines $\to$ Words $\to$ Gestemes `Mxx` $\to$ Glyphs `Gxx`)**:
   - Filters out colored illustrations and parchment stains, detects text lines, and partitions the page into **strictly disjoint lexical words** (via Voronoi/watershed boundary arbitration with zero overlapping boxes).
   - Reconstructs each continuous grayscale word envelope $I_{\text{ink}}(y, x)$ left-to-right via 1-pass biomechanical Bézier pursuit (`ForgerWordEngine`), discovers elementary scribal **Gestemes (`M01..Mnn`)**, disentangles superposed benched gallows (`cth -> ch + t`) via Occam's Razor, and composes strokes into glyphs via spatial BPE/MDL (`ForgerGlyphComposer`).
2. **Automatic Dual-Engine Kinematic Ductus Reconstruction (*Offline-to-Online Derendering*)**:
   - Infers how the writer's hand actually moved across the page and displays **two complementary ductus reconstructions side-by-side** for every glyph:
     1. **Quill Calligraphic Bézier Silhouette Fit (40° Nib)**: Crossing-preserving topological centerline extraction + 11-o'clock loop rings + normal-axis silhouette centering + residual uncovered-ink recovery + `IoU`-optimal 40° beveled quill width calibration (`IoU = 0.607`, `Recall = 77.9%` across HD Voynich glyphs).
     2. **Euler-Bernoulli Topological Skeleton**: Pure 1D Medial Axis Transform + `NetworkX` graph junction resolver minimizing bending energy $\int \kappa^2(s)\,ds$.
3. **Automatic Unsupervised Alphabet & Graphical Archetype Induction**:
   - Without knowing what alphabet is written on the page, **Stage 3 (`ysig/learnable-typewriter`, direct `model_best.pth` inference)** discovers whole-character emergent sprites (`G01..Gnn`) end-to-end directly from clean text lines (zero EVA / zero human labels), stamps high-fidelity learned sprites at exact sub-pixel STN coordinates (`🏛️ 3. Canonical Gxx`), and pairs every archetype in the **Canonical Alphabet** tab with its **Physical-mm Calligraphic Ductus** (`40°` goose quill / continuous cursive ribbon) and comparative **Euler-Bernoulli Skeleton** (`LearnableTypewriterAlphabetBuilder`).

### Who Does What & How — The Converged 3-Stage Architecture

| Stage & Explorer View | Core Python Modules / Scripts | What It Does & How It Works | Output & Role |
| :--- | :--- | :--- | :--- |
| **Stage 1 — Clean Ink Field**<br>(`1. Scan` + `🧠 Neural Ink`) | `RectoVersoBleedRemover`<br>`NeuralHistoricalBinarizer` (U-Net v4)<br>`scripts/run_full_codex_forger.py` | **Voynich:** Aligns each folio's horizontally flipped verso to subtract show-through, then applies our self-supervised 4-channel Residual U-Net (`RGB + 21 px Black Top-Hat`) with 8-connected **hysteresis tail preservation**.<br>**Seraphinianus:** Auto-redresses sideways 90° plates + `2×` low-DPI upscaling. | Produces pure `#FFFFFF` background + jet-black ink maps (`<fid>_neural_ink.png`) with 100% preserved quill tails (*déliés*) and zero verso leaf bleed. |
| **Stage 2 — Scribal Kinematics**<br>(`2. Forger Bézier`) | `ForgerWordEngine`<br>`CalligraphicVectorizer`<br>`JunctionResolver` | Reconstructs free, word-level scribal trajectories strictly in **physical millimeters** (`40°` split goose quill on Voynich, 1–4 strokes; continuous cursive ribbon + Piste 3 plugged-loop recovery on Seraphinianus) alongside comparative **Euler-Bernoulli** skeletons. | Recovers **how the scribe moved the pen** (stroke order, pen lifts, *pleins et déliés*, curvature). |
| **Stage 3 — Emergent Alphabet & Retro-Writing**<br>(`3. Canonical Gxx` & `Canonical Alphabet`) | `scripts/export_learnable_typewriter_datasets.py`<br>`notebooks/VoynichDuctus_Official_Learnable_Typewriter_Colab.ipynb`<br>`scripts/run_learnable_typewriter_stage3.py`<br>`LearnableTypewriterAlphabetBuilder` | Trains `ysig/learnable-typewriter` (`H=64`, `pooling_on_width=8`, `56×44` sprites, `color=0.04`) blindly on clean lines, then runs direct local `model_best.pth` inference with **sub-pixel STN asymmetry compensation** to stamp true learned sprites (`lt_stage3_placements` + word `lt_sequence`) and vectorize every sprite to physical-mm SVGs. | Discovers **whole canonical letters** (zero EVA, zero Lego fragments), rewrites pages faithfully in Mode 3, and unifies **Learned Sprite + Calligraphic Ductus + Euler-Bernoulli** in *Canonical Alphabet*. |
| **Explorer & Diagnostics**<br>(`grand_glyph_explorer.html`) | `scripts/build_dynamic_grand_explorer.py`<br>`scripts/generate_full_glyph_corpus_and_explorer.py`<br>`BenchmarkSuite` | Compiles all 225 Voynich folios + 352 Seraphinianus pages, live `H1/H2/Hurst/LZMA/Markov` diagnostics, and interactive HTML workbench (`launch_explorer.bat`). | Zero-dependency interactive local web lab on `http://localhost:8000/grand_glyph_explorer.html`. |

### Why Two Flagship Codices? (Voynich MS vs. Codex Seraphinianus) — And Why It Extends to Any Project

Although the project is named **VoynichDuctus** after its initial benchmark, it is designed as a **comparative experimental laboratory** tested simultaneously on two radically different scripts—and extensible to any future manuscript project:

| Experimental Dimension | 1. Voynich Manuscript (*Beinecke MS 408*, ca. 1404–1438) | 2. *Codex Seraphinianus* (Luigi Serafini, 1981) | 3. Extensibility to Other Manuscripts & Scripts |
| :--- | :--- | :--- | :--- |
| **Nature of the Script** | Undeciphered 15th-century medieval codex (225 folios indexed). | Famous 20th-century **asemic encyclopedia** (371 pages indexed) written in an imaginary, untranscribed cursive script with **no existing alphabet or human transliteration**. | Any historical manuscript, undeciphered writing system (Rohonc Codex, Rongorongo, Linear A, Indus script), medieval palimpsest, or calligraphic corpus. |
| **Why It Is in the Lab** | **Testbed for Falsifying Human Transliterations (EVA)**: Tests whether physical quill strokes match or refute 1990s human ASCII transcriptions (*Proposition 4*). | **Ultimate Blind Test for Pure Unsupervised Discovery**: Recognizes words and glyphs autonomously from raw ink masks, reconstructs continuous single-stroke cursive ribbon ductus, and induces **emergent graphical vector archetypes (`G01`..`G_K`)** without any pre-existing transcription. | **Universal Metric & Kinematic Plug-and-Play**: Calibrates automatically to any page size in millimeters (`MetricScaleCalibration`) and any writing tool (broad quill, reed calame, brush, or monoline stylus). |
| **Physical Ductus Mode** | **Multi-Stroke Medieval Quill (`1 to 4 strokes/glyph`)**: 40° beveled goose quill producing *pleins et déliés* and deliberate pen lifts in **both** Quill and Euler-Bernoulli modes. | **Single-Stroke Cursive Ribbon (`1 continuous stroke/glyph`)**: Modern monoline fineliner (`single_stroke_mode=True`) in **both** Ribbon and Euler-Bernoulli modes. | Configurable physical profile (`single_stroke_mode`, `max_strokes`, `nib_angle_deg`) tailored to the target scriptorium or medium. |
| **Live Synchronized Scope** | **Live-synced counts**: Every explorer rebuild dynamically sums processed Yale HD folios, Dual Alphabet clusters, and live `BenchmarkSuite` diagnostics (no hardcoded numbers). | **Live-synced counts**: Processed HD plates recompute their live 1-stroke ribbon counts, graphical symbol clusters, and `BenchmarkSuite` metrics on every build. | Ready for batch processing locally (`2` gentle workers) or at cloud scale (Docker / Cloud Run). |

---

## 2. Visual Tour & Interactive Grand Glyph Explorer (`grand_glyph_explorer.html`)

The pipeline compiles its entire multi-codex output into a standalone, zero-dependency interactive web workbench located at `data/processed/atlas_dataset/grand_glyph_explorer.html` (launchable in one click via `launch_explorer.bat`).

### 2.1 Synchronized 4-Panel Workbench & Word-Level Ductus Inspector

![Synchronized 4-Panel Workbench & Word-Level Inspector](docs/images/01_voynich_4panel_word_inspector.png)

*Figure 1 — The 4-panel workspace on Voynich folio `f1r` with word `L01_W00` (`ykal`) selected:*
- **Panel 1 (Left — Folio Navigator)**: Browse all 225 Voynich folios or 371 Seraphinianus pages. Switch dynamically between **Traditional Beinecke Codex Order** (`f1r` $\to$ `f116v`) and **Singulion Quire Order** (*Layfield & Davis, Digital Medievalist 2026*).
- **Panel 2 (Center-Left — Deep-Zoom Parchment Canvas)**: Interactive high-resolution viewport (up to 800% magnification) with live minimap, display filter (`✨ Ink Boost`, `🔥 High-Pass`, `📜 Pure Ink`, **`🧠 Neural Ink (U-Net v4)`** displaying the exact self-supervised jet-black-on-white U-Net v4 ink map per Voynich folio, and `📷 Natural`), hole-punched glyph contours (`evenodd` clipping down to tight `d`/`8` eyes), and toggleable vector layers (`🟣 Lines`, `📦 Word Boxes`, `🟡 Words`, `🔵 Glyphs`).
- **Panel 3 (Center-Right — Words & Glyphs Grid)**: Instant switching between extracted lexical word crops (`🟡 Words`) and constituent character crops (`🔵 Glyphs`), filterable by induced canonical archetype.
- **Panel 4 (Right — Inspector & Kinematic Ductus)**: In **Word view**, displays the word's **3-Scheme Reference Transcriptions (`EVA · Currier · v101`)** on Voynich, the **Bounded 8-Connected Hysteresis Mask + MST Envelope** diagnostic, the **Instance Ductus Sequence**, and directly beneath it the **100%-Coverage Emergent Retro-Transcription** bar (`Gxx` canonical medoid reconstruction).

---

### 2.2 Glyph-Level Dual-Ductus Comparison (Quill 40° vs. Euler-Bernoulli Skeleton)

![Glyph-Level Kinematic Ductus Reconstruction & 4-Way Comparison](docs/images/02_voynich_glyph_ductus_inspector.png)

*Figure 2 — Drilling down into an individual glyph (`f1r_L01_W00_G01`, Archetype `G01`, 2 strokes) inside word `L01_W00`:*
- **Constituent Glyph Strip**: Navigate sequentially (`◀ Prev Glyph` / `Next Glyph ▶`) across the characters composing the active word.
- **4-Box Side-by-Side Visual Verification**:
  1. **Original Scan Crop**: High-contrast parchment crop of the isolated character.
  2. **Quill Ductus (40° Nib)**: Our physical calligraphic reconstruction with chronological color encoding (`● Green Dot` = Pen Touchdown, `— Cyan` = Stroke 1, `— Emerald` = Stroke 2 post pen-lift, `— Amber` = Stroke 3, `— Violet` = Stroke 4), full nib-footprint extinction (no internal Brownian bounce), and Ramer-Douglas-Peucker spline smoothing.
  3. **Euler-Bernoulli Skeleton**: Side-by-side comparative topological skeleton graph extracted via 1D Medial Axis Transform + `NetworkX` minimum bending energy $\int \kappa^2(s)\,ds$.
  4. **Canonical Reference Font (Voynich) / Manuscript Cluster Medoid (Seraphinianus)**: Visual comparison with reference paleographic typography (`VoynichEVA`) on Voynich, or the authentic manuscript cluster medoid (`G01`..`G_K`) on Codex Seraphinianus.
- **Transliteration Cross-Checking**: Posterior cross-checking against `EVA` and `Voynichese (2014)` on Voynich glyphs (`EVA · Currier · v101` at word level), and emergent medoid comparison on Codex Seraphinianus.

---

### 2.3 Clean-Room 3-Stage Progression: Scan → Continuous Bézier Ductus → Canonical `Gxx` Rewrite

`VoynichDuctus` runs a **3-Stage Converged Pipeline**: clean ink extraction (`RectoVersoBleedRemover` + `NeuralHistoricalBinarizer` U-Net v4), causal Word-Ductus-First Bézier kinematics (`ForgerWordEngine` + `CalligraphicVectorizer`), and Stage 3 **Canonical `Gxx` Rewrite**—combining **Official `ysig/learnable-typewriter`** direct `model_best.pth` sprite inference (`scripts/run_learnable_typewriter_stage3.py`) with **Closed-Loop Analysis-by-Synthesis** (`ClosedLoopStage3Refiner`: Level A local `(dx, dy, sx, sy)` registration & Level B 1D Viterbi DP):

![Codex Seraphinianus 3-Stage Progression](docs/images/09_seraphinianus_stages_1_2_3.png)

*Figure 3A — **Codex Seraphinianus (`p011`)**: Stage 1 (raw scan + folio-agnostic word envelopes) → Stage 2 (continuous cursive Bézier ductus with `2×` low-DPI upscaling, arc-length-proportional sampling & tangent-continuous Eulerian crossings) → Stage 3 (Closed-Loop Canonical `Gxx` Rewrite, whole-word IoU **`29.35% → 43.99%`**, `+14.64 pts`).*

![Voynich Manuscript 3-Stage Progression](docs/images/10_voynich_stages_1_2_3.png)

*Figure 3B — **Voynich Manuscript (`f1r`)**: Stage 1 (Yale HD scan + word envelopes, transparently showing where verso show-through and parchment stains still intrude on line 1) → Stage 2 (40° beveled quill ductus, `0.65 mm` max nib, 1–4 strokes) → Stage 3 (Closed-Loop Canonical `Gxx` Rewrite, whole-word IoU **`44.79% → 57.60%`**, `+12.81 pts`).*

![Emergent Canonical Archetypes — Voynich & Seraphinianus](docs/images/11_canonical_archetypes_dual_codex.png)

*Figure 3C — **Emergent Canonical Archetypes (`G01..G12`) across both codices**: Solid cyan/purple = Quill 40° / Cursive Ribbon ductus; dashed amber = comparative Euler-Bernoulli topological skeleton, with live observed frequencies and physical millimeter dimensions.*

#### Explicit Codex-Specific Processing Differences (Voynich vs. Codex Seraphinianus)

While both manuscripts share the same blind, folio-agnostic unsupervised architecture (zero per-folio conditionals, zero EVA priors), they intentionally use **distinct physical preprocessing and writing-instrument profiles** reflecting their real material differences:

| Processing Stage | Voynich Manuscript (*Beinecke MS 408*, 225 mm) | *Codex Seraphinianus* (1981, 350 mm) |
| :--- | :--- | :--- |
| **Scan Pre-Processing** | Native HD (`~14 px/mm`), **no upscaling**; folio-agnostic **Recto/Verso Bleed Removal** (`RectoVersoBleedRemover`: 8×6 coarse parchment background + horizontally flipped opposite-folio alignment) followed by our **Self-Supervised Neural Ink U-Net v4 (`NeuralHistoricalBinarizer`)** with 8-connected **Hysteresis Tail Preservation** (`#FFFFFF` pure background, bold jet-black iron-gall ink with zero thin-tail amputation; viewable live in the Explorer via `🧠 Neural Ink (U-Net v4)`). | Automatic folio-agnostic **90° upright redressment** of sideways plates + word-gap splitting (`≥ 1.15 mm`) + **`2×` bicubic upscaling & unsharp contrast** on low-DPI (`< 9 px/mm`) crops so tight cursive `'e'` eyes open naturally. |
| **Pen / Nib Physics** | 15th-century **`40°` beveled goose quill** (`0.45 mm` nominal, `0.65 mm` max nib, **1–4 strokes/glyph** with pen lifts). | Modern **round monoline fineliner** (`0.42 mm`, **1 continuous left-to-right cursive ribbon** with tangent-continuous crossing traversal & decoupled supralinear diacritics). |
| **Glyph Composition** | Reunites split half-letters (`≤ 0.36 mm` touch or `≥ 45%` X-overlap) and disentangles superposed benched gallows (`cth → ch + t`). | Slices continuous word ribbons at baseline valleys (`≥ 1.35 mm` minimum character width). |
| **Stage 3 Closed-Loop Refinement** | Level A local `(dx, dy, sx, sy)` registration (`+8%` reassignment guard) + Level B 1D Viterbi DP (`+3%` monotonic whole-word IoU gate). | Identical Level A + Level B closed-loop Analysis-by-Synthesis with cursive inter-character ligature rendering. |

#### Self-Supervised Neural Ink Separation (`NeuralHistoricalBinarizer v4`) vs. Optical Deconvolution

Because Voynich Beinecke MS 408 suffers from 600 years of parchment foxing, water stains, faded iron-gall ink (`~0.20` raw contrast), and heavy botanical verso show-through (e.g., green leaves bleeding through onto `f3r L10_W00`), we benchmarked two physical/neural ink-separation paradigms (`src/voynich_ductus/ingestion/ink_separation.py`, `scripts/benchmark_ink_separation.py`):

![Voynich Ink Separation Benchmark — v4 Hysteresis Tail-Preserving Neural Ink U-Net](docs/images/14_voynich_ink_separation_benchmark.png)

*Figure 3D — 4-way benchmark across `f1r` (water stains + faded cover ink), `f2r` (upper botanical text), and `f3r L10_W00` (brown text written directly over a green verso leaf):*
1. **Beer-Lambert Optical Density Deconvolution (Column 3 — Negative Baseline)**: Fails on Voynich because brown parchment stains share the same RGB absorption spectrum as faded iron-gall ink, and subtracting green pigment erases brown letters sitting over green verso leaves.
2. **Self-Supervised Residual Ink U-Net v4 with 8-Connected Hysteresis Tail Preservation (Column 4 — Production Engine)**:
   - **Input**: 4-channel tensor (`RGB` + `21 px` local morphological `Black Top-Hat`).
   - **Self-Supervised Training (Zero Human Masks)**: Synthesizes physically realistic 40° beveled iron-gall strokes (`alpha = 0.14–0.46`) + green verso leaf distractors (negative class) directly onto real blank Voynich parchment/stain patches (`~340 KB` checkpoint `data/intermediate/voynich_ink_unet.pt`, Focal-weighted BCE + Dice loss).
   - **v4 Hysteresis + Tail-Preserving Post-Processing**: Anchors high-confidence core strokes (`prob ≥ 0.20`), then applies 8-connected hysteresis (`prob ≥ 0.045`) plus a bounded `9 px` local dark-tail halo around real strokes (`GaussianBlur(0.55)` + crisp sigmoid `center=0.14, slope=20`). This erases 100% of parchment grain and green verso leaves to pure `#FFFFFF` while preserving 100% of thin calligraphic tails (*déliés*) and closed loop arches.
   - **Measured Impact on Voynich (`f1r` 30-word benchmark & `f3r L10_W00`)**:
     - **Token/Char Ratio** (`1.0` = ideal 1-to-1): **`1.99× → 1.47×`** (dramatic drop in over-segmentation).
     - **Stage 3 Precision**: **`74.25% → 76.06%`** | **Stage 3 Mean IoU**: **`59.96% → 61.43%`**.
     - **`f3r L10_W00` (green verso leaf)**: **`16 glyphs (raw) → 9 (Recto/Verso) → 8 (Neural Ink U-Net v4)`** with zero green-leaf hallucinations.
     - **Explorer Integration**: Every Voynich folio saves its lossless `<fid>_neural_ink.png` map, selectable live in Panel 2's scan filter dropdown (`🧠 Neural Ink (U-Net v4)`).

---

### 2.4 Unsupervised Canonical Alphabet & Medoid Catalogue

![Canonical Alphabet Archetypes & Standard Transliteration Corpora](docs/images/04_canonical_alphabet_catalogue.png)

*Figure 4 — The **Canonical Alphabet & Corpora** tab (`setTab('catalogue')`):*
- Displays the emergent Canonical Alphabet induced with zero human labels:
  - **Stage 3 Learnable Typewriter Catalogue (`LearnableTypewriterAlphabetBuilder`)**: Whole-character sprites (`G01..G55` on Voynich, `G01..G36` on Seraphinianus) learned end-to-end by `ysig/learnable-typewriter` on clean lines and vectorized into physical-mm Calligraphic Ductus and Euler-Bernoulli SVGs.
  - **Forger Kinematic Catalogue (`GlyphCatalogue`, Kneedle-Fisher)**: Continuous Bézier winding + 16-D PCA DINOv2 embeddings stratified by physical millimeter scale bands (`TINY`, `CORE`, `TALL`, `WIDE`) with `48×48` consensus medoids.
- Each archetype card displays `LEARNED SPRITE / MEDOID SCAN` | `QUILL / RIBBON DUCTUS (mm)` | `EULER-BERNOULLI` (plus `EVA FONT` on Voynich), live observed occurrence counts across processed pages, and physical dimensions strictly in millimeters (`mm` / `dmm`).

---

### 2.5 Cross-Folio Archetype Variations & 1-Click Page Localization

![Archetype Variations Modal & Cross-Corpus Localization](docs/images/05_archetype_variations_explorer.png)

*Figure 5 — Clicking any archetype card opens the **Archetype Morphological Variations Explorer**:*
- Inspect up to **36 conformant instances sorted by ascending Euclidean distance to the cluster medoid** (interleaved round-robin across processed folios).
- Each variation card shows the local `SCAN` crop alongside its reconstructed `DUCTUS` trajectory, physical metric dimensions (`mm`), stroke count, and 1-click folio localization.

---

### 2.6 Codex Seraphinianus: Continuous Cursive Ribbon & Authentic Manuscript Medoids

![Codex Seraphinianus Word-Level Continuous Ribbon Inspector](docs/images/06_seraphinianus_continuous_ribbon_word.png)

![Codex Seraphinianus Glyph-Level Single-Stroke Ductus](docs/images/07_seraphinianus_glyph_ductus.png)

*Figure 6 — Switching the top header to **Codex Seraphinianus**:*
- **Word-Level Emergent Retro-Transcription**: Words are segmented and retro-transcribed into emergent manuscript medoids (`G01`..`G_K`).
- **Authentic Manuscript Medoids (Zero Synthetic Cartoons)**: Because no external reference font exists for *Codex Seraphinianus*, every archetype is represented strictly by its real manuscript medoid crop and variable-width cursive ribbon SVG in millimeters.

---

### 2.7 Built-In Scientific Methodology, Ductus Calibration & Live Diagnostics

![Scientific Methodology, Calibration Protocols & BnF Codices](docs/images/08_methodology_and_bnf_calibration.png)

*Figure 7 — The **📖 Methodology & Help Guide** tab embeds five interactive documentation panes:*
1. **Interface & Commands**: 4-panel architecture, Word Hysteresis + Envelope preview, and keyboard shortcuts (`◀`/`▶` folios, `Escape` reset).
2. **Scientific Approach & Sources**: Live database scope per manuscript, Bounded 8-Connected Hysteresis & MST Envelope, `Natural` vs. `InkBoost`, and the 3 BnF Gallica medieval calibration codices.
3. **Word Segmentation & Ductus**: Formal specification of the causal `ForgerWordDecomposer` (`forger_bezier_mm_v6`) + Biomechanical Millimeter Quill-Bernoulli kinematics, Stage 3 `ysig/learnable-typewriter` retro-writing, and the Anti-Circularity Firewall.
4. **Ductus & Emergent Alphabet Calibration**: Physical millimeter calibration (`225 mm` / `350 mm` / `280 mm`), 40° quill bevel & pressure profiling, and Kneedle-Fisher natural archetype emergence.
5. **Live Diagnostics & Roadmap**: Dynamically computed database counts, live `BenchmarkSuite` diagnostics (`H₁`, `H₂`, Hurst `H`, `LZMA`, Markov top-1 accuracy), and the scientific roadmap.

---

## 3. The Epistemic Trap: Human Transliteration Bias & The Anti-Circularity Firewall

### A. Why Transliteration-Based Studies Fail (The EVA Bias)
The European Voynich Alphabet (EVA) was designed in 1998 to encode the manuscript into 7-bit ASCII:
- **Arbitrary Compound Grouping**: EVA makes subjective decisions on whether adjacent strokes constitute a single letter or a multi-letter sequence (e.g., treating bench ligatures `ch`, `sh` or compound gallows `cth`, `ckh` as digraphs/trigraphs, or splitting connected minim waves `aiin` into four letters).
- **Allograph Conflation**: Visually distinct scribal gestures are collapsed into a single ASCII symbol, while minor flourish variations are split into separate letters.

### B. The Ouroboros Circularity Trap
When a computational pipeline uses EVA character counts to tune its glyph segmentation or train its recognizer, and then runs statistical linguistics on the resulting tokens, it falls into the **Ouroboros trap** (the serpent eating its own tail): the model merely rediscovers the human linguistic assumptions baked into EVA in 1998.

### C. Our Anti-Circularity Firewall (Zero-Ouroboros Guarantee)
In **VoynichDuctus**, Stages 1 through 4 operate behind an air-tight mathematical quarantine:
- **Zero Transcription Labels in Upstream Stages**: No EVA, Currier, v101, or Latin labels ever enter `RectoVersoBleedRemover`, `NeuralHistoricalBinarizer`, `Binarizer`, `SpatialWordPartitioner`, `CalligraphicVectorizer`, `ForgerWordEngine`, `ForgerWordDecomposer`, `LearnableTypewriterAlphabetBuilder`, or `GlyphCatalogue`.
- **Purely Physical & Topological Priors**: Stroke extraction and clustering rely exclusively on ink reflectance, metric millimeter thresholds, Euclidean distance ridges, 40° quill bevel geometry, Euler-Bernoulli bending energy, and self-supervised visual representations (DINOv2).
- **Downstream Popperian Falsification Only**: Human schemes (EVA, Currier, v101, Voynichese 2014) are loaded strictly in Stages 5 & 6 as external reference targets to measure concordance and expose transcription biases.

---

## 4. End-to-End Converged Architecture & Anti-Circularity Pipeline

```mermaid
flowchart TD
    subgraph S1["Stage 1: Ingestion, Bleed Subtraction, Neural Ink U-Net v4 & Metric Calibration"]
        A1["High-Res Manuscript Scans (Voynich / Seraphinianus / BnF / Custom)"] --> A2["Recto/Verso Bleed Removal & Self-Supervised Neural Ink U-Net v4 (Hysteresis Tail Preservation)"]
        A2 --> A3["Physical Metric Calibration (mm / dmm) & SIFT/RANSAC Subpixel Registration"]
        A3 --> A4["Disjoint Spatial Word Partitioner (Voronoi / Watershed: 0 Shared Parchment)"]
    end

    subgraph S2["Stage 2: Causal Forger Bézier Kinematics & Gesteme Composition"]
        B1["1-Pass Continuous Grayscale Bézier Pursuit (ForgerWordEngine)"]
        B2["40° Beveled Goose Quill / 1-Stroke Cursive Ribbon + Piste 3 Plugged-Loop Recovery"]
        B3["Elementary Gestemes (Mxx) & Occam/MDL Glyph Composition (ForgerGlyphComposer)"]
        B4["Ordered Physical-mm Trajectories (x, y, t, width) & Euler-Bernoulli Skeleton (JunctionResolver)"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph S3["Stage 3: Emergent Alphabet Induction & Retro-Writing"]
        C1["Official ysig/learnable-typewriter (H=64, 56x44 Sprites, Direct model_best.pth Inference)"]
        C2["LearnableTypewriterAlphabetBuilder (55 Voynich / 36 Seraphinianus Whole-Char Sprites -> mm SVGs)"]
        C3["Forger GlyphCatalogue (Continuous Bézier Winding + 16-D PCA DINOv2 + Kneedle-Fisher)"]
        C4["Closed-Loop Stage 3 Refiner (Level A Affine Registration + Level B 1D Viterbi DP)"]
        C1 --> C2
        C3 --> C4
    end

    subgraph FIREWALL["🛡️ ANTI-CIRCULARITY FIREWALL (Zero-Ouroboros Quarantine)"]
        direction LR
        FW["100% Blind to EVA / Currier / Phonetic Assumptions in Stages 1–3"]
    end

    subgraph S4["Downstream: Popperian Falsification & Information-Theoretic Diagnostics"]
        E1["Proposition 4 Discordance Detector (Physical Strokes N vs Transcribed Letters M)"]
        E2["Formal Diagnostics: Shannon H1/H2, Hurst DFA, Lempel-Ziv LZMA, Markov Order 1-3"]
        E3["External Reference Schemes: EVA, Currier, v101, Voynichese 2014, Serafini Typology"]
        E4["Adversarial Baselines: 15th-c. Latin Herbals, Timm Self-Citation, Rugg Cardan Grille, Noise"]
        E3 -.->|Popperian Target| E1
        E4 -.->|Control Baseline| E2
    end

    S1 --> S2 --> S3
    S1 --> C1
    S3 --> FIREWALL --> S4

    style FIREWALL fill:#0f172a,stroke:#e11d48,stroke-width:3px,stroke-dasharray: 5 5,color:#f43f5e
    style S1 fill:#091e17,stroke:#10b981,color:#ecfdf5
    style S2 fill:#0c2d48,stroke:#38bdf8,color:#f0f9ff
    style S3 fill:#311042,stroke:#c084fc,color:#fae8ff
    style S4 fill:#2d1a08,stroke:#f59e0b,color:#fef3c7
```

---

## 5. Autonomous Multi-Scale Recognition: From Raw Parchment to Disjoint Words & Letters

To serve as an automated laboratory across heterogeneous manuscripts, `VoynichDuctus` implements six foundational computer vision and codicological innovations:

1. **Physical Millimeter Calibration (`MetricScaleCalibration`)**:
   - Digital scans vary wildly in pixel density: Yale Voynich HD plates run at $\approx 14.08\text{ px/mm}$ ($225\text{ mm}$ height), standard Voynich scans at $\approx 8.00\text{ px/mm}$, and Codex Seraphinianus folio plates at $\approx 6.28\text{ px/mm}$ ($350\text{ mm}$ height).
   - Hardcoded pixel thresholds fail across manuscripts. Every filter in `VoynichDuctus` is defined in physical **millimeters (mm)** and **tenths of a millimeter (dmm)**:
     - Nib touchdown dot impact: $\text{diameter} \le 0.55\text{ mm}$ ($5.5\text{ dmm}$), $\text{area} \le 0.35\text{ mm}^2$.
     - Minimum legible glyph extent: $H \ge 0.85\text{ mm}$ ($8.5\text{ dmm}$), $W \ge 0.45\text{ mm}$ ($4.5\text{ dmm}$).
     - Physical scale bands: `TINY` ($H \le 1.30\text{ mm}$), `CORE` ($1.30 < H < 3.40\text{ mm}$), `TALL` ($H \ge 3.40\text{ mm}$), `WIDE` ($W \ge 3.40\text{ mm}$).
     - Inter-word whitespace threshold: $\ge 1.10\text{ mm}$ ($11.0\text{ dmm}$).

2. **Chromatic Pigment Subtraction & Adaptive Binarization**:
   - Separates low-chroma scribal ink ($\Delta\text{RGB} \le 0.16, S \le 0.20$) from high-chroma botanical green, azurite blue, and rubric red illustrations prior to dual-window Sauvola ($k=0.2, R=128$) and Wolf-Jolion thresholding.

3. **Multimodal SIFT/RANSAC Subpixel Image Registration (`MultimodalFolioAligner`)**:
   - Aligns reference coordinate sets onto native Yale Beinecke HD master plates ($2400 \times 3300\text{ px}$) across all 225 folios via subpixel affine transformation $M \in \mathbb{R}^{2 \times 3}$, correcting translation shifts ($T_x \in [234, 500]\text{ px}$) and camera tilts ($\theta \in [-1.5^\circ, +1.5^\circ]$) for a **+750% area resolution gain** and **100% word ink hit rate**.

4. **Strict Disjoint Spatial Word Partitioning (`SpatialWordPartitioner`)**:
   - Enforces mutual spatial exclusivity across all words on a page ($M_{w_i} \cap M_{w_j} = \emptyset$). Contested bounding regions are arbitrated via geodesic Voronoi/watershed tessellation against lexical ink cores, guaranteeing **zero overlapping word boxes** and **zero double-interpreted parchment**.

5. **Supralinear Diacritic & Nib Impact Decoupling**:
   - Instantaneous vertical pen touches ($\max(h,w) \le 0.55\text{ mm}$) and floating supralinear accents are decoupled as structured glyph attributes rather than polluting the base character skeleton.

6. **Causal Word-Ductus-First "Forger" Decomposition (`ForgerWordDecomposer` v6) & Direct Stage 3 Learnable Typewriter Inference**:
   - Reconstructs each continuous grayscale word envelope left-to-right via 1-pass biomechanical Bézier pursuit (`ForgerWordEngine`), discovers elementary scribal Gestemes (`M01..Mnn`), disentangles superposed benched gallows (`cth -> ch + t`) via Occam's Razor, and composes strokes into glyphs via spatial BPE/MDL (`ForgerGlyphComposer`) without premature vertical pixel slicing.
   - In parallel, Stage 3 (`scripts/run_learnable_typewriter_stage3.py`) runs direct `ysig/learnable-typewriter` `model_best.pth` inference on clean lines to predict whole-character sprites (`G01..Gnn`) at exact sub-pixel STN coordinates.
   - Every isolated glyph and learned sprite is vectorized into both the **Biomechanical Millimeter Quill-Bernoulli Ductus** and the comparative **Euler-Bernoulli Skeleton**.

---

## 6. Biomechanical Millimeter Quill-Bernoulli Kinematics (`forger_bezier_mm_v6`)

`CalligraphicVectorizer` and `VectorExporter` operate 100% in physical millimeters (`mm`, zero pixel constants and zero box-relative auto-scaling), enforcing the authentic paleographic laws of each script (detailed in [`docs/PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md`](docs/PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md)):

1. **Voynich Manuscript — 15th-Century Italian Humanist Cursive (`single_stroke_mode=False`, `max_strokes=4`)**:
   - **40° Right-Handed Split Goose Quill**: Nominal nib $w_{\text{nib}} \approx 0.45\text{ mm}$, thin chisel edge $\approx 0.13\text{ mm}$, max pressed *plein* $\le 0.92\text{ mm}$ (`atan2(-dy, dx)` Cartesian bevel projection).
   - **Single-Gesture Counter-Clockwise Loops & `[n]` Finials** (*Lisa Fagin Davis 2022; Voynich.nu*): Closed bowls (`o`, `e`, `8`, `9`) execute as continuous counter-clockwise (`CCW`) loops (heavy down-left *plein*, unloaded upward $+40^\circ$ *délié* closure); word-final EVA `[n]` (`in`/`iin`) preserves its unbroken down-right $\to$ upward-left finial flourish.
   - **Two-Phase Tall Gallows (`k`, `t`, `p`, `f`)**: Straight vertical hampes are pulled **top-to-bottom first** (welded straight through crossings with zero medial-axis Y-junction kinks), followed by the upper crossbar and head loop(s).
   - **Analytical 4-Control-Point Cubic Bézier Spines**: Fitted via regularized least squares (`_fit_cubic_bezier_piece`) within $0.22\text{ mm}$ tolerance, eliminating sub-nib pixel-staircase tremor by construction.
2. **Codex Seraphinianus — Strict Left-to-Right Continuous Cursive Ribbon (`single_stroke_mode=True`)**:
   - Continuous nib ($w_{\text{nib}} \approx 0.42\text{ mm}$) entering at the **leftmost free endpoint** and progressing **strictly Left-to-Right (`x_start <= x_end`)**, splicing self-crossing loops by tangent continuity while isolating detached supralinear/infralinear accents and dots (`is_diacritic=True`).
3. **Closed-Loop Word Re-Segmentation & Self-Calibration (`autotune_ductus_loop.py`)**:
   - Wide candidate slices ($\ge 3.10\text{ mm}$) that exhaust all 4 strokes with $\ge 14\%$ ($\ge 0.35\text{ mm}^2$) uncovered ink are automatically re-cut at their deepest hole-safe ink valley (`refine_glyph_slices_with_ductus`).
   - Physical parameters are self-calibrated against a 28-glyph multi-scribe Paleographic Judge (`scripts/autotune_ductus_loop.py --autotune` $\to$ `calibrated_ductus_params.json`), while `codicology.py` automatically profiles **Lisa Fagin Davis's 5 Scribes** (`[n]`, `[k]`, `[f]`, `bridge-gallows`) alongside **Layfield & Davis (2026) Singulions**.

---

## 7. Unsupervised Emergent Alphabet Induction (`LearnableTypewriterAlphabetBuilder` & `GlyphCatalogue`)

`VoynichDuctus` supports two complementary, 100% label-free alphabet induction engines:
1. **Stage 3 Official `ysig/learnable-typewriter` (`LearnableTypewriterAlphabetBuilder`)**: Learns whole-character sprite sheets (`56×44` tiles, `H=64`, `pooling_on_width=8`, `color=0.04`) end-to-end on clean text lines (**55/56** active Voynich sprites across 225 folios; **36/36** active Seraphinianus cursive sprites across 326 pages), filters out non-lexical layout artifacts, and vectorizes every learned sprite into physical-millimeter Calligraphic Ductus and Euler-Bernoulli SVGs.
2. **Parameter-Free Forger Kinematic Induction (`GlyphCatalogue`, `target_alphabet_size=None`)**:
   - **Continuous Bézier Winding & Physical Scale Bands**: Replaces rigid binary `0L/1L/2+L` pixel-hole walls with continuous signed winding, soft loop closure, and physical millimeter scale stratification (`TINY / CORE / TALL / WIDE`), so a $345^\circ$ slightly-open `'o'` merges naturally with a $360^\circ$ closed `'o'`.
   - **Post-Scaled Joint Feature Space**: Combines kinematic ductus descriptors, logarithmic millimeter dimensions, and **16-D PCA of 768-D Meta DINOv2 ViT** embeddings (weighted *after* `StandardScaler`).
   - **Fisher Modal Separation + Kneedle Rate-Distortion Elbow**: Expands Ward dendrograms across strata in decreasing order of the dimensionless Fisher separation-to-dispersion ratio $\rho = \|\mu_L - \mu_R\|_2 / \sigma_{\text{within}}$, selecting $K^*$ automatically at the Kneedle maximum-curvature inflection point of $\text{WCSS}(K)/\text{TSS}$ with a Generative Substitutability Gate (`_apply_generative_forger_gate`).

---

## 8. Popperian Falsification (Proposition 4)

In Panel 4 of the Explorer, the number of physical components $N$ extracted inside each word is compared against external reference character counts $M$ (`EVA · Currier · v101` on Voynich), while generating a 100%-coverage emergent retro-transcription stream (`Gxx`) across both manuscripts.

---

## 9. Live Corpus Statistics, Diagnostics & Roadmap

### A. Live Synchronized Database Scope & Information-Theoretic Benchmark

Every execution of `scripts/build_dynamic_grand_explorer.py` dynamically recomputes and injects the exact corpus counts and `BenchmarkSuite` diagnostics from `data/processed/atlas_dataset/` into both `grand_glyph_explorer.html` and the block below (zero hardcoded statistics):

<!-- LIVE_CORPUS_STATS_START -->
*Auto-synchronized from `data/processed/atlas_dataset/` on `2026-12-05 19:03:47` via `scripts/build_dynamic_grand_explorer.py`:*

| Metric / Database Scope | Voynich Manuscript (Beinecke MS 408 · 225 mm) | Codex Seraphinianus (1981 · 350 mm) |
| :--- | :--- | :--- |
| **Indexed Dataset Pages (Canvas Stubs)** | **225** folios (37,601 words, 171,005 glyphs) | **371** pages (63,999 words, 351,523 glyphs) |
| **Active HD Reprocessed Set** | **225** HD folios (`f100r, f100v, f101r1, f101v2, f102r1, f102r2, f102v1, f102v2`) | **352** HD plates (`serafini_p002, serafini_p004, serafini_p006, serafini_p008, serafini_p010, serafini_p011, serafini_p012, serafini_p013`) |
| **Processed Words & Glyphs (`ForgerWordDecomposer` v6)** | **37,601** words · **171,005** isolated glyphs | **71,800** words · **351,523** isolated glyphs |
| **Live Canonical Alphabet Size (100% Coverage)** | **49** emergent archetypes | **52** emergent archetypes |

| Corpus / Seeded Control (`BenchmarkSuite`) | Evaluated Scope | $H_1$ (bits) | $H_2$ Cond. (bits) | Hurst $H$ (DFA) | LZMA Ratio | Markov Top-1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Voynich (HD Ductus G-Tokens)** | 225 HD folios (37601 words) | 5.31 | 5.09 | 0.590 | 0.200 | O1=17% / O2=18% |
| **Codex Seraphinianus (Ribbon G-Tokens)** | 352 text pages (71800 words) | 4.43 | 3.25 | 0.820 | 0.140 | O1=40% / O2=41% |
| **Natural Latin Herbal (Control)** | Seeded baseline (37259 words) | 4.04 | 3.28 | 0.500 | 0.020 | O1=22% / O2=47% |
| **Timm Self-Citation (Baseline)** | Seeded baseline (37259 words) | 3.16 | 2.97 | 0.620 | 0.020 | O1=22% / O2=31% |
| **Rugg Cardan Grille (Baseline)** | Seeded baseline (37259 words) | 3.74 | 2.40 | 0.520 | 0.090 | O1=37% / O2=45% |
| **Random Uniform Noise (Baseline)** | Seeded baseline (37259 words) | 4.70 | 4.70 | 0.220 | 0.580 | O1=4% / O2=7% |
<!-- LIVE_CORPUS_STATS_END -->

> [!IMPORTANT]
> **Scientific Honesty & Open-Source SOTA Positioning**:
> 1. **Production Neural + Kinematic Engines**: Stage 1 (`RectoVersoBleedRemover` + self-supervised `NeuralHistoricalBinarizer` U-Net v4) and Stage 2 (`ForgerWordDecomposer` / `ForgerWordEngine` `forger_bezier_mm_v6`) are clean-room native Python/PyTorch implementations. Stage 3 integrates **actual trained `ysig/learnable-typewriter` (`model_best.pth`) checkpoints** (trained blind on Colab T4 GPU via `notebooks/VoynichDuctus_Official_Learnable_Typewriter_Colab.ipynb` and inferred locally via `scripts/run_learnable_typewriter_stage3.py`), alongside our lightweight CPU-native PyTorch `DifferentiableTypewriter`.
> 2. **100% Physical Millimeter Calibration**: All paleographic thresholds derive strictly from physical codex heights (`225 mm` for Beinecke MS 408, `350 mm` for *Codex Seraphinianus*, `280 mm` for BnF Gallica) via `MetricScaleCalibration`—zero pixel thresholds.
> 3. **Zero Translation Claims**: `VoynichDuctus` makes **no translation or decipherment claims**, providing strictly measurable geometric and information-theoretic metrics.

### B. Principal Quantitative Results (Forger Closed-Loop & Official Learnable Typewriter)

Measured on the 11-page HD verification batch (`5` Voynich folios · `6` Seraphinianus plates) via `scripts/measure_stage3_reconstruction.py` and `ClosedLoopStage3Refiner`:

| Corpus | Emergent Alphabet | Level A Glyph IoU (Before → After) | Level B Viterbi Accepted | Whole-Word Stage 3 IoU (Before → After) | Whole-Word Recall / Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Voynich (`225/225` full codex) — Forger + Recto/Verso + Neural Ink U-Net v4** | **49** archetypes (`171,005` glyphs, `-29.6k` bleed/noise removed) | **`69.6%`** full-codex mean Level A IoU | `3,229` words Viterbi-improved | **`63.95%`** `f1r` (`1.52×` Token/Char) | **`77.53%` / `78.20%`** |
| **Voynich (`f1r` / 5 folios) — Forger + Closed-Loop (pre-U-Net baseline)** | **53** archetypes (`3,561` glyphs) | `45.1%` → **`60.8%`** (`+15.7 pts`) | `52 / 574` words (`+6.5%` mean gain) | `44.79%` → **`58.17%`** (**`+13.38 pts`**) | `74.90%` / `71.92%` |
| **Codex Seraphinianus (`p011` / 6 pages) — Forger + Piste 3** | **50** archetypes (`10,460` glyphs) | `38.4%` → **`55.6%`** (`+17.2 pts`) | `1 / 1,046` words (`+6.1%` mean gain) | `29.35%` → **`42.62%`** (**`+13.27 pts`**) | `64.89%` / `55.33%` |
| **Voynich (`25` folios, `6,589` words) — Piste 1 Native PyTorch Learnable Typewriter** | **9** active grayscale sprites (vertical STN `±4 px` + sharpness loss) | End-to-end `Adam` (zero binarization, CPU) | — | **`52.16%`** all 25 folios / **`43.83%`** `f1r` (`15.53 dB` PSNR) | `87.44%` / `56.44%` |
| **Voynich (`225/225` full codex, `3,950` lines) — Official `ysig/learnable-typewriter` (T4 GPU)** | **55 / 56** active U-Net sprites (`G01..G55`, `H=64`, `pooling_on_width=8`, `size=[56,44]`, 250 epochs) | Official ICDAR 2024 repo on Colab T4 GPU (zero EVA labels!) | — | **`133,059`** Stage 3 placements across all 225 folios; discovers whole glyphs & ligatures (`qo`, `ch`, `ee`, `cth`, `ckh`, `t`, `k`, `p`, `8`, `9`, `o`, `c`) | 55 / 56 active |
| **Codex Seraphinianus (`326/354` pages, `5,583` pure cursive lines) — Official `ysig/learnable-typewriter` (T4 GPU)** | **36 / 36** active U-Net cursive sprites (`G01..G36`, `H=64`, `pooling_on_width=8`, `size=[56,44]`, 200 epochs) | Official ICDAR 2024 repo on Colab T4 GPU (zero human labels!) | — | **`153,884`** Stage 3 placements across all 371 pages; full cursive recovery (looped `e`, `w`, `ff`, final dotted curl `ɔ`, diacritics) | 36 / 36 active |

> [!TIP]
> **Dual-Codex Breakthrough on Official *The Learnable Typewriter* (`ysig/learnable-typewriter`, T4 GPU):**
> On raw low-contrast beige parchment (`~0.20` contrast), RGB $L_2$ loss initially collapsed to soft brown airbrush dots; and with default narrow sprite slots (`H=96`, `pooling_on_width=4`, `sprites.size=[48,48]`, `color=0.5`), the model suffered a "Lego collapse" (rebuilding letters from 6 tiny sub-strokes while 34 sprites died). Once we fed **VoynichDuctus Recto/Verso + Neural Ink U-Net v4** crisp black-on-white strips (`~0.98` contrast) AND calibrated `pooling_on_width=8`, full-height `sprites.size=[56,44]`, and jet-black ink init `color=0.04` (`H=64`), **55/56 Voynich sprites (unconstrained beyond EVA on all 225 folios) AND 36/36 Codex Seraphinianus cursive sprites converged cleanly into unmistakable whole characters and ligatures!** Our `LearnableTypewriterAlphabetBuilder` (`src/voynich_ductus/clustering/learnable_typewriter_alphabet.py`) pairs these learned sprites with physical-millimeter calligraphic SVGs (`40°` quill / continuous cursive ribbon) and `EVA` correspondence (`133,059` Voynich + `153,884` Seraphinianus Stage 3 placements).

![Official ysig/learnable-typewriter Emergent 55-Sprite Voynich Alphabet](docs/images/15_learnable_typewriter_voynich_alphabet.png)

*Figure 8A — **Official `ysig/learnable-typewriter` (T4 GPU, 225 Voynich folios)**: 55/56 active whole-character U-Net sprites discovered blindly from Neural Ink U-Net v4 line strips (`H=64`, `pooling_on_width=8`, `56×44` sprites, zero EVA labels).*

![Official ysig/learnable-typewriter Color-Coded Voynich Line Reconstructions](docs/images/16_learnable_typewriter_voynich_reconstructions.png)

*Figure 8B — **Color-coded Voynich line reconstructions** showing individual emergent sprite placements across full lines.*

![Official ysig/learnable-typewriter Emergent 36-Sprite Codex Seraphinianus Cursive Alphabet](docs/images/17_learnable_typewriter_seraphinianus_alphabet.png)

*Figure 8C — **Official `ysig/learnable-typewriter` (T4 GPU, 326 Codex Seraphinianus pages)**: 36/36 active cursive sprites discovered blindly from pure cursive line strips (`153,884` Stage 3 placements).*

![Piste 1 — Differentiable Learnable Typewriter Emergent Voynich Sprites](docs/images/12_learnable_typewriter_sprites.png)

*Figure 8D — **Piste 1 Native PyTorch `DifferentiableTypewriter` (CPU, 25 Voynich folios / `6,589` words)**: Top emergent grayscale sprites learned end-to-end with 5-position vertical STN shift (`±4 px`) and binary sharpness regularization (zero binarization, zero EVA), reaching **`52.16%`** whole-word IoU (`87.44%` Recall, `15.53 dB` PSNR) — also runnable on GPU via [`Open in Colab (Native)`](https://colab.research.google.com/github/silveremartin-dev/VoynichDuctus/blob/main/notebooks/VoynichDuctus_Learnable_Typewriter_Colab.ipynb).*

![Piste 1 — Differentiable Learnable Typewriter Voynich f1r Reconstructions](docs/images/13_learnable_typewriter_reconstructions.png)

*Figure 8E — **Piste 1 Native PyTorch `DifferentiableTypewriter`** word-level grayscale reconstructions on Voynich `f1r`.*

### C. Honest Scientific Self-Critique & Roadmap

As an open-source experimental laboratory, `VoynichDuctus` prioritizes **scientific honesty over cherry-picked metrics**. Below is a candid assessment of what genuinely succeeded, what remains challenging, and the next concrete engineering milestones:

#### What Worked Well
1. **Recto/Verso Bleed Subtraction + Self-Supervised Neural Ink U-Net v4**: Solved the upstream parchment-stain and green-leaf show-through bottleneck on Voynich (zero human masks): `f1r` Stage 3 whole-word IoU rose to **`63.95%`** (`77.53%` Recall / `78.20%` Precision), Token/Char ratio dropped from **`1.99× → 1.47×`**, `29.6k` bleed/noise artifacts were eliminated across all 225 folios, and `f3r L10_W00` dropped from `16` raw glyphs to `8` clean glyphs with zero green-leaf hallucinations.
2. **Official `ysig/learnable-typewriter` Whole-Character Convergence**: Feeding crisp `Neural Ink U-Net v4` strips (`~0.98` contrast) with calibrated `H=64`, `pooling_on_width=8`, `56×44` sprites, and `color=0.04` eliminated the "Lego collapse" and converged to **55/56** active Voynich sprites (`133,059` placements across 225 folios) and **36/36** active Codex Seraphinianus cursive sprites (`153,884` placements across 371 pages), unified with physical-mm calligraphic SVGs via `LearnableTypewriterAlphabetBuilder`.
3. **Codex Seraphinianus Stage 2 & Stage 3**: Arc-length-proportional sampling, tangent-continuous Hierholzer crossing traversal, `2×` bicubic upscaling on `< 9 px/mm` crops, and Piste 3 plugged-loop recovery made Stage 2 cursive ductus faithful to Serafini's hand, while Closed-Loop Level A + B lifted Forger Stage 3 IoU from **`29.35% → 42.62%`**.
4. **100% Folio-Agnostic Automation & Anti-Circularity**: Automatic 90° upright orientation redressment, millimeter-calibrated thresholds (`MetricScaleCalibration`), and strict EVA-blind execution across Stages 1–3 keep the laboratory script-agnostic and free of transliteration circularity.

#### Remaining Limitations (Honest Assessment)
1. **Reference EVA Alignment Still Uses Greedy Majority Voting**: When cross-checking emergent `Gxx` alphabets against external EVA/Voynichese corpora downstream, positional majority voting lacks a 1-to-1 global sequence constraint, allowing high-frequency characters (`o`, `e`) to absorb impure or ligature clusters.
2. **Stage 2 Kinematics and Stage 3 Learned Sprites Are Coupled Sequentially, Not Jointly**: `LearnableTypewriterAlphabetBuilder` vectorizes learned Stage 3 sprites into physical-mm Bézier ductus post-hoc, whereas true joint differentiable optimization of pen trajectories and sprite templates remains future work.
3. **Extreme Non-Linear Layouts (Astronomical Diagrams, Rosettes & Circular Labels)**: Line-strip extraction works cleanly on prose/herbal/pharmaceutical/recipe folios, while radial/circular Voynich labels (`f67r–f73v`, `f86v`) still rely primarily on word-level Forger envelopes rather than curved baseline unwrapping.
4. **Live Explorer Auto-Stats Scope**: `scripts/build_dynamic_grand_explorer.py` auto-syncs Forger v6 full-codex counts (`49` Voynich / `52` Seraphinianus archetypes) into Section 9.A, while Stage 3 `ysig/learnable-typewriter` sprite counts (`55` / `36`) are tracked in `<ms>_lt_catalogue.json` and Section 9.B.

#### Scientific & Engineering Roadmap
- [x] **1. End-to-End Differentiable Template Learning (*The Learnable Typewriter*)**: Deployed official `ysig/learnable-typewriter` (T4 GPU, `55/56` Voynich + `36/36` Seraphinianus sprites, `286,943` total Stage 3 placements) + CPU-native PyTorch `DifferentiableTypewriter`.
- [x] **2. Recto/Verso Show-Through Subtraction & Neural Ink Separation**: Deployed `RectoVersoBleedRemover` + self-supervised `NeuralHistoricalBinarizer` U-Net v4 with 8-connected hysteresis tail preservation across all 225 Voynich folios.
- [x] **3. External Contour & Plugged-Loop Recovery (Piste 3)**: Integrated contour/curvature plugged-loop recovery for low-DPI cursive loops on Codex Seraphinianus.
- [ ] **4. Optimal-Transport / 1-to-1 Hungarian Alignment for Reference Diagnostics**: Replace greedy per-cluster majority voting with sequence-level edit-distance / Hungarian matching when cross-checking emergent `Gxx` alphabets against external EVA/Voynichese corpora.
- [ ] **5. Radial/Curved Baseline Unwrapping & Unified Live Diagnostics**: Extend line-strip extraction to circular astronomical/rosette diagrams (`f67r–f73v`) and add Stage 3 `ysig/learnable-typewriter` `Gxx` token streams directly into `BenchmarkSuite` auto-synced diagnostics.

---

## 10. Extending the Laboratory to New Manuscripts & Writing Systems

Because `VoynichDuctus` is architected as a **script-agnostic paleography engine**, adding a new historical manuscript, undeciphered script, or calligraphic dataset requires only three steps:

1. **Define Physical Folio Dimensions (`MetricScaleCalibration`)**:
   Specify the physical height of the manuscript page in millimeters (e.g., `page_height_mm=280.0`) so all nib impact thresholds, scale bands (`TINY`, `CORE`, `TALL`, `WIDE`), and whitespace tolerances self-calibrate automatically to your scan's DPI.
2. **Choose the Writing Instrument Kinematic Profile (`CalligraphicVectorizer`)**:
   - Set `single_stroke_mode=False, max_strokes=4, nib_angle_deg=40.0` for broad-nib quills, reed pens (*calames*), or brush scripts with pen lifts.
   - Set `single_stroke_mode=True, max_strokes=1` for continuous cursive ribbons, monoline pens, or stylus incisions.
3. **Run Unsupervised Induction & Diagnostics**:
   Pass the extracted glyphs through `DINOv2EmbeddingEngine` + `GlyphClusterer` to induce canonical archetypes (`G01`..`G_K`), export the interactive explorer, and benchmark the resulting token stream in `BenchmarkSuite`.

```python
from voynich_ductus.ingestion.metric_scale import MetricScaleCalibration
from voynich_ductus.vectorizer.calligraphic_tracker import CalligraphicVectorizer
from voynich_ductus.clustering.glyph_catalogue import GlyphCatalogue

# 1. Calibrate physical resolution for any custom manuscript (e.g., 260 mm folio height at 3000 px)
calib = MetricScaleCalibration(manuscript_type="voynich", image_height_px=3000)

# 2. Reconstruct scribal ductus trajectories [(y, x, width_px), ...] in physical millimeters
vectorizer = CalligraphicVectorizer(nib_angle_deg=40.0)
strokes = vectorizer.extract_calligraphic_ductus(
    binary_glyph_mask, single_stroke_mode=False, max_strokes=4, scale_calib=calib
)

# 3. Induce parameter-free emergent canonical archetypes (Kneedle-Fisher elbow, zero human labels)
catalogue = GlyphCatalogue(target_alphabet_size=None).build_catalogue(
    glyph_records, corpus_type="voynich", scale_calib=calib
)
```

---

## 11. Installation, Zero-Recomputation Quickstart & CLI

> [!TIP]
> **No recomputation required!** All pre-computed vector coordinates, full-codex Canonical Alphabets (`G01..Gnn`), Voynich public-domain folio scans, and the standalone interactive `grand_glyph_explorer.html` are bundled in GitHub-safe archives under `releases/dataset_zips/`. Follow the 3 steps below to open the complete laboratory in under 1 minute.

### A. 3-Step Quickstart (Ready to Use Immediately)

#### Step 1 — Clone & Install Python Dependencies (Python 3.9+)
```bash
git clone https://github.com/silveremartin-dev/VoynichDuctus.git
cd VoynichDuctus
pip install -e .
```

#### Step 2 — Unpack Pre-Computed Full-Codex Datasets & Explorer
```bash
python scripts/unpack_dataset.py
```
This extracts all partitioned archives from `releases/dataset_zips/` directly into `data/processed/atlas_dataset/`:
- **Voynich Manuscript (100% Complete)**: All **225** public-domain folio scans (`.jpg`), all **225** derived vector/glyph JSONs, and the full-codex Canonical Alphabet (`voynich_alphabet_catalogue.json`).
- **Codex Seraphinianus (100% Vectors & Archetypes)**: All **371** derived vector/glyph JSONs and the full-codex Canonical Alphabet (`seraphinianus_alphabet_catalogue.json`) — strictly **zero copyrighted `.jpg` scans**. *(Optional: if you hold a local personal copy of the book, placing `serafini_p001.jpg`..`serafini_p371.jpg` inside `data/processed/atlas_dataset/seraphinianus/pages/` enables the raster backdrop behind the pre-computed vectors.)*
- **Pre-Built Interactive Explorer**: `grand_glyph_explorer.html` and `serve_multithreaded.py`.

#### Step 3 — Launch the Interactive Grand Glyph Explorer
Always serve the Explorer via the bundled local HTTP server (not `file://`) so the browser can dynamically load all 577 folio JSONs on demand:

- **Windows (1-click)**: double-click or run:
  ```cmd
  launch_explorer.bat
  ```
- **macOS / Linux / Windows CLI**:
  ```bash
  python data/processed/atlas_dataset/serve_multithreaded.py
  ```
  Then open **http://localhost:8000/grand_glyph_explorer.html** in your browser.
  - Use the top-left switcher to toggle between **Voynich Manuscript** and **Codex Seraphinianus**.
  - On the main canvas, switch between **1. Scan + Word Envelopes**, **2. Continuous Bézier Ductus**, and **3. Closed-Loop Canonical `Gxx` Rewrite**.
  - Open **Canonical Alphabet & Corpora** to inspect all emergent archetypes (`G01..Gnn`), dual ductus (`Quill/Ribbon` vs. `Euler-Bernoulli`), and cross-folio variations.

### B. Optional: Re-Running the Pipeline, Benchmarks & Test Suite

```bash
# 1. Run all 76 deterministic unit & integration tests
pytest tests/ -v

# 2. Fast 11-page HD workbench (5 Voynich + 6 Seraphinianus, ~5–10 min)
python scripts/run_forger_workbench.py
python scripts/build_dynamic_grand_explorer.py --skip-catalogue

# 3. Full-codex resumable Forger regeneration (all 225 Voynich + 352 Seraphinianus pages)
python scripts/run_full_codex_forger.py --workers 2

# 4. Stage 3 Official ysig/learnable-typewriter line export & local model_best.pth inference
python scripts/export_learnable_typewriter_datasets.py
python scripts/run_learnable_typewriter_stage3.py --manuscript voynich --all
python scripts/run_learnable_typewriter_stage3.py --manuscript seraphinianus --all

# 5. Measure Stage 3 whole-word IoU / Recall / Precision benchmark
python scripts/measure_stage3_reconstruction.py

# 6. Run the standalone information-theoretic diagnostics benchmark (H1, H2, Hurst DFA, LZMA, Markov)
python scripts/run_comprehensive_diagnostics.py

# 7. Repackage GitHub-safe (< 85 MB) release archives into releases/dataset_zips/
python scripts/package_dataset_releases.py
```

### C. Complete Documentation Guide (`docs/`)

All model equations, paleographic syntheses, and operational workflows are consolidated into **two clean, non-overlapping documents** under [`docs/`](docs/):

| Document | Scope & Contents |
| :--- | :--- |
| **[`docs/PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md`](docs/PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md)** | **Unified Paleographic Synthesis & Complete `v6` Forger Specification**: Epistemic critique of EVA circularity, grounding in Lisa Fagin Davis (2022) 5 Scribes & Layfield-Davis (2026) Singulions, millimeter calibration, Recto/Verso bleed subtraction, Voynich 40° Quill vs. Seraphinianus Cursive Ribbon + Piste 3 plugged-loop recovery, Closed-Loop Level A/B Analysis-by-Synthesis, and comparative diagnostics. |
| **[`docs/PROJECT_STATUS_REPORT.md`](docs/PROJECT_STATUS_REPORT.md)** | **Architecture, Module Inventory & Operations Guide**: Package-by-package map of `src/voynich_ductus/`, fast workbench vs. full-codex CLI workflows, Piste 1 Learnable Typewriter benchmark, and 4-tier data lifecycle. |

---

## 12. Repository Architecture & 4-Tier Data Lifecycle

```
VoynichDuctus/
├── AGENTS.md                        # Architectural rules & AI collaboration specification
├── launch_explorer.bat              # 1-click launcher for the interactive Grand Glyph Explorer
├── pyproject.toml                   # Package configuration & entry points
├── docs/
│   ├── images/                      # High-resolution screenshots & benchmark figures
│   ├── PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md  # Unified paleographic synthesis & complete v6 Forger specification
│   └── PROJECT_STATUS_REPORT.md                # Architecture, module inventory & CLI operations guide
├── notebooks/
│   ├── VoynichDuctus_Official_Learnable_Typewriter_Colab.ipynb  # Official ysig/learnable-typewriter T4 GPU training
│   └── VoynichDuctus_Learnable_Typewriter_Colab.ipynb           # Native PyTorch DifferentiableTypewriter Colab
├── data/
│   ├── raw/                         # TIER 1: Immutable Raw Inputs (Scans & Rosetta XML annotations)
│   ├── intermediate/                # TIER 2: Neural checkpoints (.pt/.pth), SIFT/RANSAC matrices & LT datasets
│   ├── processed/                   # TIER 3: User-Facing Deliverables
│   │   └── atlas_dataset/           # grand_glyph_explorer.html + Voynich (225) & Seraphinianus (371) JSON/SVG
│   └── cache/                       # TIER 4: Ephemeral IIIF & test caches
├── releases/
│   └── dataset_zips/                # GitHub-safe partitioned coordinate & scan archives (< 100 MB each)
├── scripts/
│   ├── run_forger_workbench.py                 # Fast 11-page HD Forger workbench (5 Voynich + 6 Seraphinianus)
│   ├── run_full_codex_forger.py                # Full-codex resumable Forger pipeline (225 + 352 pages)
│   ├── export_learnable_typewriter_datasets.py # Exports clean H=64 line strips for ysig/learnable-typewriter
│   ├── run_learnable_typewriter_stage3.py      # Direct local model_best.pth Stage 3 inference & SVG vectorization
│   ├── build_dynamic_grand_explorer.py         # Rebuilds emergent alphabets, live stats, README & HTML Explorer
│   ├── generate_full_glyph_corpus_and_explorer.py # Full HD extraction & interactive Explorer UI generator
│   ├── run_comprehensive_diagnostics.py        # Computes H1, H2, Hurst DFA, LZMA & Markov benchmarks
│   ├── unpack_dataset.py / package_dataset_releases.py # Release archive unpacker & packager
│   └── gcp/                                    # Serverless Google Cloud Run / Spot VM batch infrastructure
├── src/voynich_ductus/
│   ├── ingestion/                   # MetricScaleCalibration, RectoVersoBleedRemover, NeuralHistoricalBinarizer (U-Net v4), Binarizer, SpatialWordPartitioner
│   ├── vectorizer/                  # ForgerWordEngine, CalligraphicVectorizer (40° Quill / Cursive Ribbon), JunctionResolver, VectorExporter
│   ├── embeddings/                  # ForgerWordDecomposer (v6), WordScribalEncoder, GeometricFeatureExtractor, DINOv2EmbeddingEngine
│   ├── clustering/                  # LearnableTypewriterAlphabetBuilder, ForgerGlyphComposer, GlyphCatalogue, ClosedLoopStage3Refiner, CorpusCorrespondenceMatcher
│   ├── diagnostics/                 # ShannonEntropy, LongRangeMemory (DFA), Compressibility, MarkovAutomaton, BenchmarkSuite
│   ├── generators/                  # TimmSelfCitationGenerator, RuggCardanGenerator, BaselineGenerator
│   └── models/                      # DifferentiableTypewriter (PyTorch Piste 1), MedievalScribalTrainer (BnF Gallica)
└── tests/                           # Deterministic unit & integration test suite (76 tests)
```

---

## 13. Public Datasets, Archive.org Sources & Copyright Policy

- **Voynich Manuscript (Beinecke MS 408)**:
  - **Status**: Public Domain (Early 15th Century, radiocarbon-dated 1404–1438 AD).
  - **Archive.org Master Scan**: [The Voynich Manuscript on Archive.org](https://archive.org/details/TheVoynichManuscript)
  - **Yale Beinecke Digital Library**: [Beinecke MS 408 High-Resolution IIIF Collection](https://beinecke.library.yale.edu/)
- **Codex Seraphinianus (Luigi Serafini, 1981)**:
  - **Status**: Under exclusive copyright (Luigi Serafini / Franco Maria Ricci).
  - **Strict Copyright Compliance**: To respect the author's intellectual property, **no raster page scans of the *Codex Seraphinianus* are distributed or hosted in this repository**. Only derived mathematical vector annotations, bounding polygons, and stroke coordinate graphs (`.json`) are published for non-commercial computational paleography research.
  - **Archive.org Reference Copy for Local Testing**: [Luigi Serafini — Codex Seraphinianus on Archive.org](https://archive.org/details/Luigi.Serafini..Codex.Seraphinianus_201608/page/n315/mode/2up)
- **BnF Gallica Medieval Calibration Codices**:
  - **Status**: Public Domain (Digitized by Bibliothèque nationale de France).
  - Codices: [*BnF Latin 6823* (`Liber de herbis`)](https://gallica.bnf.fr/ark:/12148/btv1b6000517p), [*BnF Latin 6862* (`Herbarius illustratus`, Pseudo-Apuleius)](https://gallica.bnf.fr/ark:/12148/btv1b84262821), [*BnF Français 12322* (`Le Livre des simples medecines`, Platearius)](https://gallica.bnf.fr/ark:/12148/btv1b90610505).
- **The Voynichese Project**:
  - Curated word-level reference coordinates used strictly for SIFT/RANSAC registration and downstream Proposition 4 falsification checks (Apache-2.0).

---

## 14. License

This project is licensed under the [MIT License](LICENSE).  
The Voynichese annotation dataset bundled under `data/raw/annotations/voynichese/` is licensed under the Apache License, Version 2.0.
