# Paleographic Synthesis, Scribal Physics & Complete v6 Forger Model Specification
*Unified Scientific & Mathematical Reference for Causal Word-Ductus-First Reconstruction, Elementary Gestemes (`Mxx`), Occam MDL Glyph Composition & Emergent Alphabet Induction (`Gxx`) in `VoynichDuctus`*

> **Role of this document (`docs/PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md`)**:  
> This unified reference combines the **paleographic & epistemic synthesis** (why human transliterations like EVA create circularity bias, how 15th-century Italian Humanist Cursive and Lisa Fagin Davis's 5-Scribe model ground our laws, and how Voynich compares to *Codex Seraphinianus*) with the **complete mathematical and algorithmic specification** of the causal `forger_bezier_mm_v6` architecture.  
> *(For software architecture & CLI commands, see [`PROJECT_STATUS_REPORT.md`](PROJECT_STATUS_REPORT.md); for live auto-synced corpus counts & `BenchmarkSuite` metrics, see Section 9 of [`../README.md`](../README.md).)*

---

## 1. Epistemic Context: Breaking the EVA Circularity Trap

For over a century, quantitative Voynich studies have relied on **manual ASCII transliteration alphabets**—most notably the European Voynich Alphabet (**EVA**, Landini & Zandbergen 1998), Currier, and `v101`. While invaluable for indexing, human transliteration schemes bake subjective segmentational assumptions directly into the character stream:

- **Compound vs. Digraph Ambiguity**: EVA splits benched characters (`ch`, `sh`) and pedestalled gallows (`cth`, `ckh`, `cph`, `cfh`) into 2–3 Latin characters, and decomposes connected word-final waves (`aiin`, `oiin`) into 4–5 separate letters, inflating apparent word length and second-order transition predictability (`H₂`).
- **Loss of Scribal Kinematics**: ASCII symbols erase physical stroke count, pen-lift locations, *plein/délié* pressure modulation, loop closure angles, and scribal hand tells.

`VoynichDuctus` enforces an air-tight **Anti-Circularity Firewall**: Stages 1–4 (`ingestion` $\to$ `vectorizer` $\to$ `embeddings` $\to$ `clustering`) operate 100% blind to EVA/Currier/`v101` labels, discovering canonical archetypes (`G01..G_K`) purely from physical millimeter geometry, 40° quill kinematics, and self-supervised Meta DINOv2 visual representations. Human schemes enter **only downstream** to measure concordance and falsify segmentation assumptions.

---

## 2. Historical & Paleographic Grounding (Davis 2022; Layfield & Davis 2026)

Recent paleographic scholarship—**Lisa Fagin Davis** (*Voynich Paleography*, VOY2022, CEUR Vol. 3313) and **Colin Layfield & Lisa Fagin Davis** (*Singulion Structure and the Voynich Manuscript*, *Digital Medievalist*, 2026), alongside syntheses on **Voynich.nu**—establishes four foundational physical facts integrated directly into `forger_bezier_mm_v6` (`humanist_quill_mm_v4`):

1. **Fluent 15th-Century Italian Humanist Cursive**: Rather than stiff, broken Northern Gothic *Textualis*, Beinecke MS 408 exhibits a rapid, unhesitating early-15th-century humanist-influenced cursive written from left to right with near-zero erasures.
2. **Single-Gesture Counter-Clockwise Loops & Unbroken `[n]` Finials**:
   - Core signs (`c`, `e`, `o`, `9`/`y`, `8`/`d`, `2`/`s`) execute in 1–2 fluid gestures with **counter-clockwise (`CCW`) loops**: heavy downward-left *plein* followed by an unloaded upward closure gliding along the thin $40^\circ$ chisel edge (*délié*).
   - Word-final **EVA `[n]`** (`in`, `iin`) is written as a single continuous stroke: descending from top-left to bottom-right like `[i]`, turning right at the baseline, and sweeping **upward and back to the left** in a scribe-specific finial flourish.
3. **Two-Phase Tall Gallows (`k`, `t`, `p`, `f`)**: To prevent a split goose quill from catching calfskin fibers and splattering ink on long upward pushes, scribes pulled the **tall vertical hampes top-to-bottom first**, then lifted or pivoted at the apex to form the **upper crossbar and loop(s)**.
4. **Five Distinct Scribal Hands & Singulion Booklets**:
   - Davis identifies **five collaborating hands (Scribes 1–5)** distributed along individual bifolia ("singulions"), distinguishable via `[n]` finial geometry ($90^\circ$ wide loop in Scribe 1 vs $\approx 45^\circ$ tight bounce in Scribe 2, nearly closed in Scribe 3, open right in Scribe 4, long low left in Scribe 5), `[k]`/`[f]` crossbar lifting (straight lifted bar in Scribes 2 & 4 vs bowed bar in Scribes 1, 3, 5), and rare multi-gallows **bridge ligatures** (`f8r`, `f68r2`, `f86r`).

---

## 3. End-to-End 6-Stage Pipeline & Physical Millimeter Calibration

Digital manuscript scans vary from $\approx 6.3\text{ px/mm}$ (1600 px Seraphinianus plates) to $\approx 14.1\text{ px/mm}$ (Yale HD Voynich master scans). Hardcoded pixel constants are strictly prohibited; `MetricScaleCalibration` normalizes every threshold into physical **millimeters (`mm`)** and **tenths of a millimeter (`dmm`)** from true folio heights (`225 mm` Voynich; `350 mm` Codex Seraphinianus; `280 mm` BnF Gallica):

| Physical Quantity | Metric Specification | Paleographic Rationale |
| :--- | :--- | :--- |
| **Voynich Nominal Quill Nib ($w_{\text{nib}}$)** | $0.45\text{ mm}$ (`[0.30, 0.65] mm` adaptive) | 15th-century split goose quill cut at $40^\circ$; thin chisel edge $\approx 0.13\text{ mm}$, max pressed *plein* $\le 0.92\text{ mm}$. |
| **Seraphinianus Cursive Nib ($w_{\text{nib}}$)** | $0.42\text{ mm}$ | Fine 20th-century pen/felt nib with smooth pressure modulation. |
| **Sub-Nib Stationary Impact Gate** | $\text{span} \le 0.55\text{ mm}$ or $\text{area} \le 0.35\text{ mm}^2$ | Marks smaller than the nib footprint cannot sustain a trajectory (`is_impact=True`, `length_mm=0.0`). |
| **Minimum Legible Glyph Extent** | $H \ge 0.85\text{ mm}$, $W \ge 0.45\text{ mm}$ | Filters isolated parchment grain pores and vellum specks. |
| **Scale Stratification Bands** | `TINY` $\le 1.3\text{ mm}$, `CORE`, `TALL` $\ge 2.6\text{–}3.4\text{ mm}$, `WIDE` $\ge 2.4\text{–}3.4\text{ mm}$ | Prevents diacritics from clustering with minims, or minims with tall gallows. |
| **Macro / Non-Scribal Ceiling** | $\text{span} > 15.0\text{ mm}$ | Flags decorative initials/frames (`is_macro_non_scribal=True`) without inflating virtual nib width beyond $0.92\text{ mm}$. |

### Ink Pre-Processing, Recto/Verso Bleed Removal, Neural Ink U-Net v4 & Codex-Specific Profiles
- **Folio-Agnostic Recto/Verso Show-Through Subtraction (`RectoVersoBleedRemover`)**: On double-sided parchment codices (Voynich MS), automatically discovers the opposite side (`fNr ↔ fNv`), aligns the horizontally-flipped verso via centroid-initialized ECC affine registration (`leaf_iou ≈ 0.98–0.99`), estimates vellum translucency $\hat{\alpha} \in [0.14, 0.52]$ under $D_{\text{obs}} = D_r + \alpha (G_\sigma * D_v)$, and lifts verso bleed-through back toward local parchment luminance while gating off strong recto ink strokes.
- **Self-Supervised Neural Ink U-Net v4 (`NeuralHistoricalBinarizer`)**: Takes a 4-channel tensor (`RGB + 21 px Black Top-Hat`) trained self-supervised on real Voynich parchment/stain/botanical-leaf patches composited with synthetic 40° beveled iron-gall strokes (`alpha = 0.14–0.46`, zero human masks), followed by **8-connected hysteresis tail preservation** (`prob ≥ 0.20` core anchor, `prob ≥ 0.045` connected halo) to produce pure `#FFFFFF` backgrounds and jet-black ink maps (`<fid>_neural_ink.png`) with zero green-leaf show-through and 100% preserved quill tails (*déliés*).
- **Seraphinianus Low-DPI Upscaling, Upright Redressment & Piste 3 Plugged-Loop Recovery**: Automatically rotates sideways 90° plates upright, splits disjoint words (`≥ 1.15 mm` gap), applies `2×` bicubic upscaling + unsharp contrast on crops with `< 9 px/mm`, and recovers plugged low-DPI cursive loops from external silhouette convexity defects.
- **Disjoint Spatial Word Partitioning (`SpatialWordPartitioner`)**: Geodesic Voronoi/watershed arbitration guarantees mutual spatial exclusivity across all words on a page ($M_{w_i} \cap M_{w_j} = \emptyset$, zero double-interpreted parchment).

---

## 4. Kinematic Divergence: Voynich Humanist Cursive vs. Seraphinianus Continuous Ribbon

`CalligraphicVectorizer` (`src/voynich_ductus/vectorizer/calligraphic_tracker.py`) enforces the distinct physical mechanics of each writing system alongside the comparative **Euler-Bernoulli Topological Skeleton** (`JunctionResolver`):

| Kinematic Dimension | Voynich Manuscript (*Beinecke MS 408*, 15th-c. Humanist Cursive) | *Codex Seraphinianus* (Luigi Serafini, 1981 Cursive) |
| :--- | :--- | :--- |
| **Stroke Budget** | **1 to 4 strokes** (`max_strokes=4`); isolated vellum specks next to real strokes are ignored. | **1 continuous main ribbon** (`cal_s00`) + `0..2` optional detached supralinear/infralinear diacritics (`is_diacritic=True`). |
| **Direction of Progression** | **Gesture-dependent**: Right-to-left closures and leftward flourishes are authentic (`CCW` `[o]`/`[c]` attack, word-final `[n]` curving up-and-left past the initial stroke). | **Strict Left-to-Right Progression (`x_start <= x_end`)**: Main ribbon always enters at the leftmost free endpoint and exits rightward across the glyph/word. |
| **Closed Loops (`o`, `e`, `8`, `9`)** | **Continuous Counter-Clockwise (`CCW`) loops** (`_signed_ring_area_xy < 0`): heavy *plein* on the down-left pull, unloaded *délié* along the $+40^\circ$ chisel edge (`atan2(-dy, dx)`) on the upward closure. | **Tangent-spliced Eulerian tour**: Self-crossing loops (`α`, `ℓ`, `8`) splice seamlessly at junctions by maximizing tangent continuity $\cos\Delta\theta$ without $180^\circ$ needle spikes. |
| **Word-Final EVA `[n]` (`in`/`iin`)** | **1 unbroken stroke**: Slanted down-right minim turning right at the baseline and curving **upward and back to the left** (`_humanist_anti_grain_cost_mm = 0`). | N/A |
| **Tall Gallows (`k`, `t`, `p`, `f`)** | **Strict 2-Phase Construction**: (1) Tall vertical hampes pulled **top-to-bottom first**, welded straight across intersections (`_resolve_collinear_junctions` + `Step 6b` EDT column ridge) with zero Y-junction kinks; (2) Upper crossbar + head loop(s) second. | Tall ascenders integrated directly into the single continuous left-to-right cursive tour. |
| **Trajectory Geometry** | **Analytical 4-Control-Point Cubic Bézier** (`_fit_cubic_bezier_piece`, regularized least squares within $0.22\text{ mm}$ tolerance), eliminating sub-nib staircase tremor by construction. | Curvilinear Taubin zero-shrinkage Gaussian fairing + loop-seam smoothing (`0` sharp cusps). |

---

## 5. Causal "Forger" Word-Ductus-First Pipeline (`forger_bezier_mm_v6`) & Paleographic Self-Calibration

### A. Causal Word-Ductus-First Architecture (`ForgerWordEngine` + `ForgerGlyphComposer`)
Rather than slicing words into broken pixel boxes first, `forger_bezier_mm_v6` reproduces the manuscript in causal scribal order:
1. **1-Pass Continuous Grayscale Bézier Pursuit (`ForgerWordEngine.reconstruct_word_strokes`)**: Calibrates continuous normalized ink darkness $I_{\text{ink}}(y, x) \in [0, 1]$ from local parchment radiometry and reconstructs each word envelope left-to-right with 40° beveled quill / cursive Bézier trajectories, subtracting each stroke's rendered ribbon from the unexplained residual $R(y, x)$ so strokes never re-trace over existing ink.
2. **Two-Tier Gesteme (`M01..Mnn`) & MDL/Occam Composition (`ForgerGlyphComposer`)**: Discovers ~12–18 canonical elementary scribal gestures (`Mxx`), disentangles superposed benched gallows (`cth -> ch + t`, `ckh -> ch + k`) via Occam's Razor instead of creating rare composite monsters, binds touching open strokes under Humanist Closed-Bowl Exclusivity, merges systematic dry-split pairs via corpus spatial BPE/MDL (`PMI`), and partitions contested crossing pixels strictly by stroke distance.
3. **Continuous Bézier Clustering + Generative Substitutability Gate (`GlyphCatalogue`)**: Removes rigid binary `0L / 1L / 2+L` pixel-hole walls so a $345^\circ$ slightly-open `'o'` merges naturally with a $360^\circ$ closed `'o'`, splits impure compromise clusters (`IoU < 0.44`), merges near-duplicate medoids (`IoU >= 0.72`), and exports `canonical_strokes_mm` for **Full-Page Canonical `Gxx` Retro-Writing** in the Explorer.

### B. Paleographic Judge & Autonomous `--autotune` Loop (`scripts/autotune_ductus_loop.py`)
To prevent Goodhart's Law (where raw pixel IoU rewards jagged multi-point zigzags or plugs tight loop eyes), `autotune_ductus_loop.py` evaluates 20 real Voynich glyphs (Scribes 1–5) and 8 real Seraphinianus cursive traps under a composite objective:

$$\mathcal{S}_{\text{judge}} = \max\!\Big(0,\; 0.55\,\text{IoU}_{\text{ribbon}} + 0.20\,\text{Recall}_{\text{ribbon}} + 0.25\,\text{HoleOpen} - P_{\text{jerk}} - P_{\text{law}}\Big)$$

Running `python scripts/autotune_ductus_loop.py --autotune` explores candidate physical constants, accepts strictly improving states without law regressions, renders side-by-side visual proof plates (`Scan | True Ribbon + Arrows`), and saves optimal defaults to `src/voynich_ductus/vectorizer/calibrated_ductus_params.json`.

---

## 6. Parameter-Free Emergent Alphabet, Forensic Profiling & Comparative Diagnostics

1. **Stage 3 Emergent Alphabets (`LearnableTypewriterAlphabetBuilder` & `GlyphCatalogue`)**:
   - **Official `ysig/learnable-typewriter` Stage 3 (`LearnableTypewriterAlphabetBuilder`)**: Trained blindly on clean `H=64` line strips (`pooling_on_width=8`, `56×44` sprites, `color=0.04`), discovering **55/56** active Voynich whole-character sprites (`133,059` placements across 225 folios) and **36/36** active Codex Seraphinianus cursive sprites (`153,884` placements across 371 pages), each vectorized into physical-millimeter Calligraphic Ductus and Euler-Bernoulli SVGs.
   - **Kneedle-Fisher Kinematic Alphabet (`GlyphCatalogue`) & Closed-Loop Refinement (`ClosedLoopStage3Refiner`)**: Post-`StandardScaler` fusion of kinematic ductus descriptors, logarithmic millimeter dimensions, continuous signed winding & soft loop closure (zero rigid `0L / 1L / 2+L` pixel-hole walls), and **16-D PCA of 768-D Meta DINOv2 ViT** embeddings stratified strictly by physical scale band (`TINY / CORE / TALL / WIDE`), selecting alphabet size $K^*$ automatically at the Kneedle curvature elbow with `48×48` consensus medoids and Level A/B closed-loop refinement.
2. **Automated Five-Scribe Forensic Profiler (`codicology.py`)**: `get_davis_scribe_attribution` maps every folio (`f1r`–`f116v`) to Scribes 1–5, while `extract_davis_scribal_forensics` measures `[n]` bottom turn angles and leftward finial reach, `[k]`/`[f]` lifted straight crossbar ratios vs. bowed bars, and §5.2 `bridge-gallows` ligatures ($H \ge 3.0\text{ mm}, W \ge 5.2\text{ mm}$).
3. **Comparative Information-Theoretic Findings (`BenchmarkSuite`, Full-Codex Scope)**:
   - **Voynich MS (225 HD folios, 37,601 words)** exhibits structured entropy ($H_1 = 5.31$, $H_2 = 5.09$), persistent long-range recurrence memory ($H_{\text{DFA}} = 0.590$), and moderate compressibility (`LZMA = 0.200`), clearly separated from uncorrelated uniform noise ($H_{\text{DFA}} = 0.220$, `LZMA = 0.580`).
   - ***Codex Seraphinianus* (352 text pages, 71,800 words)** exhibits lower conditional entropy ($H_1 = 4.43$, $H_2 = 3.25$), strong thematic recurrence ($H_{\text{DFA}} = 0.820$), and high Markov predictability (`O1=40% / O2=41%`, `LZMA = 0.140`).
   - *(Live auto-synchronized corpus counts, Stage 3 IoU benchmarks, and honest scientific self-critique are maintained in Section 9 of [`../README.md`](../README.md).)*

---

## 7. Visual Color Legend in the Interactive Explorer (`grand_glyph_explorer.html`)

| Visual Element | Color | Kinematic Meaning |
| :--- | :--- | :--- |
| **Green Dot (`●`)** | `#10b981` | Initial pen touchdown point (`start` of each stroke) |
| **Stroke 1 (`—`)** | `#38bdf8` (Cyan) | Primary stroke (`CCW` loop on `o`, minim + finial on `n`, first vertical hampe on gallows) |
| **Stroke 2 (`—`)** | `#10b981` (Emerald) | Second stroke after pen lift (right minim of `a`, second leg or lifted crossbar of `k`/`f`) |
| **Stroke 3 (`—`)** | `#f59e0b` (Amber) | Third stroke (upper gallows head loop or detached Seraphinianus diacritic) |
| **Stroke 4 (`—`)** | `#c084fc` (Violet) | Fourth stroke (compound benched gallows ceiling `cth`/`ckh`) |
