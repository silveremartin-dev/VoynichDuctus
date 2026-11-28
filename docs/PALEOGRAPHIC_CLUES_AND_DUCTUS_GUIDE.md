# Paleographic Clues, Scribal Physics & Complete v4 Model Specification
*Definitive Technical Reference for Autonomous Word Decomposition, Kinematic Ductus Derendering & Emergent Alphabet Induction in `VoynichDuctus`*

> **Role of this document (`docs/PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md`)**:  
> This file is the **complete mathematical and algorithmic specification of the `VoynichDuctus` model** (`humanist_quill_mm_v4`). Every physical threshold, binarization rule, word-cutting equation, calligraphic stroke law, closed-loop self-calibration objective, and clustering invariant used in the codebase is documented here in one place.

---

## 1. End-to-End Model Overview

`VoynichDuctus` converts raw manuscript page scans into an emergent, objective canonical alphabet and token stream **without ever consulting human transliteration labels (EVA, Currier, v101)** during extraction or clustering:

1. **Physical Millimeter Calibration (`MetricScaleCalibration`)**: Normalizes all spatial, morphological, and kinematic thresholds into physical **millimeters (`mm`)** and **tenths of a millimeter (`dmm`)** based on true folio height (`225 mm` Voynich Beinecke MS 408; `350 mm` Codex Seraphinianus; `280 mm` BnF Gallica).
2. **Natural-Scan Hysteresis Binarization & Cavity Recovery (`Binarizer`, `GlyphSegmenter`)**: Sauvola adaptive thresholding ($4.1\text{ mm}$ window) on the unenhanced `Natural` luminance channel, paired with local ring-contrast cavity recovery (re-opening tight `'e'`/`'8'`/`'k'` eyes) and bounded 8-connected hysteresis ($0.45\text{ mm}$ halo) that recovers faint *délié* hairlines while protecting enclosed interior holes (`core_holes`).
3. **Disjoint Spatial Word Partitioning (`SpatialWordPartitioner`)**: Geodesic Voronoi/watershed arbitration ensuring zero shared parchment or double-counted ink between neighboring words ($M_{w_i} \cap M_{w_j} = \emptyset$).
4. **Closed-Loop Generative Typewriter Word Decomposition (`GenerativeTypewriterDecomposer`)**:
   - **Forward Pass**: Loop-safe candidate cut lattice + unsupervised `24×24` visual sprite dictionary (`0L` vs `1+L` Ward clusters) + Viterbi Minimum Description Length (MDL) decoding.
   - **Closed-Loop Feedback (`refine_glyph_slices_with_ductus`)**: Any wide slice ($\ge 3.10\text{ mm}$) that saturates the 4-stroke quill ceiling while leaving $\ge 14\%$ ($\ge 0.35\text{ mm}^2$) uncovered ink residue is automatically re-cut at its deepest hole-safe interior ink valley.
5. **Dual-Engine Kinematic Vectorization (`CalligraphicVectorizer` v4 + `JunctionResolver`)**:
   - **Primary Engine (`humanist_quill_mm_v4`)**: Biomechanical millimeter quill/ribbon model enforcing **15th-century Italian Humanist Cursive** laws on Voynich (Lisa Fagin Davis 2022; Voynich.nu) and **strict Left-to-Right continuous cursive flow** (`x_start <= x_end`) on Codex Seraphinianus, with analytical 4-control-point **Cubic Bézier** fitting (`_fit_cubic_bezier_piece`) and autonomous parameter calibration (`calibrated_ductus_params.json`).
   - **Comparative Engine (`Euler-Bernoulli Skeleton`)**: Pure 1D medial-axis topological graph resolved via minimum bending energy $\int \kappa^2(s)\,ds$.
6. **Parameter-Free Emergent Alphabet Induction (`GlyphCatalogue`)**: Post-`StandardScaler` fusion of kinematic ductus features, logarithmic millimeter dimensions, and **16-D PCA of 768-D Meta DINOv2 ViT** patch embeddings, partitioned by loop count (`0L / 1L / 2+L`) and scale band (`TINY / CORE / TALL / WIDE`), selecting alphabet size $K^*$ automatically via Fisher modal separation + Kneedle rate-distortion curvature.
7. **Forensic Paleography & Information-Theoretic Diagnostics (`codicology`, `BenchmarkSuite`)**: Downstream cross-checking against EVA/Currier/v101, automated **Lisa Fagin Davis 5-Scribe forensic profiling** (`[n]`, `[k]`, `[f]`, `bridge-gallows`), Layfield & Davis (2026) Singulion codicology, and formal diagnostics ($H_1, H_2$, Hurst $H$ via DFA, LZMA compressibility, Markov order 1–3).

---

## 2. Physical Metric Scale Invariance (`MetricScaleCalibration`)

Digital manuscript scans vary from $\approx 6.3\text{ px/mm}$ (1600 px Seraphinianus plates) to $\approx 14.1\text{ px/mm}$ (Yale HD Voynich master scans). Hardcoded pixel constants are strictly prohibited. All geometry is governed in `mm`:

| Physical Quantity | Metric Specification | Paleographic Rationale |
| :--- | :--- | :--- |
| **Voynich Nominal Quill Nib ($w_{\text{nib}}$)** | $0.45\text{ mm}$ (`[0.30, 0.65] mm` adaptive) | 15th-century split goose quill cut at $40^\circ$; thin chisel edge $\approx 0.13\text{ mm}$, max pressed *plein* $\le 0.92\text{ mm}$. |
| **Seraphinianus Cursive Nib ($w_{\text{nib}}$)** | $0.42\text{ mm}$ | Fine 20th-century pen/felt nib with smooth pressure modulation. |
| **Sub-Nib Stationary Impact Gate** | $\text{span} \le 0.55\text{ mm}$ or $\text{area} \le 0.35\text{ mm}^2$ | Marks smaller than the nib footprint cannot sustain a trajectory (`is_impact=True`, `length_mm=0.0`). |
| **Minimum Legible Glyph Extent** | $H \ge 0.85\text{ mm}$, $W \ge 0.45\text{ mm}$ | Filters isolated parchment grain pores and vellum specks. |
| **Scale Stratification Bands** | `TINY` $\le 1.3\text{ mm}$, `CORE`, `TALL` $\ge 2.6\text{–}3.4\text{ mm}$, `WIDE` $\ge 2.4\text{–}3.4\text{ mm}$ | Prevents diacritics from clustering with minims, or minims with tall gallows. |
| **Macro / Non-Scribal Ceiling** | $\text{span} > 15.0\text{ mm}$ | Flags decorative initials/frames (`is_macro_non_scribal=True`) without inflating virtual nib width beyond $0.92\text{ mm}$. |

---

## 3. Kinematic Divergence: Voynich Italian Humanist Cursive vs. Seraphinianus Continuous Ribbon

A core scientific contribution of `humanist_quill_mm_v4` (`src/voynich_ductus/vectorizer/calligraphic_tracker.py`) is replacing generic skeleton chopping with the **authentic historical mechanics** of each script:

| Kinematic Dimension | Voynich Manuscript (*Beinecke MS 408*, 15th-c. Italian Humanist Cursive) | *Codex Seraphinianus* (Luigi Serafini, 1981 Cursive) |
| :--- | :--- | :--- |
| **Historical Hand & Tool** | Rapid 15th-century Italian *corsiva umanistica* / hybrid cursive written with a flexible $40^\circ$ split goose quill (Lisa Fagin Davis 2022; Toresella 1995; Voynich.nu). | Fluid asemic cursive written with a modern continuous nib (`single_stroke_mode=True`). |
| **Stroke Budget** | **1 to 4 strokes** (`max_strokes=4`); isolated vellum specks next to real strokes are ignored. | **1 continuous main ribbon** (`cal_s00`) + `0..2` optional detached supralinear/infralinear diacritics (`is_diacritic=True`). |
| **Direction of Progression** | **Gesture-dependent**: Right-to-left closures and leftward flourishes are authentic (e.g. CCW `[o]`/`[c]` attack, word-final `[n]` curving up-and-left past the initial stroke). | **Strict Left-to-Right Progression (`x_start <= x_end`)**: Main ribbon always enters at the leftmost free endpoint and exits rightward across the glyph/word. |
| **Closed Loops (`o`, `e`, `8`, `9`)** | **Continuous Counter-Clockwise (`CCW`) loops** (`_signed_ring_area_xy < 0`): heavy *plein* on the down-left pull, unloaded *délié* along the $+40^\circ$ chisel edge (`atan2(-dy, dx)`) on the upward closure—never artificially chopped into Gothic crescents. | **Tangent-spliced Eulerian tour**: Self-crossing loops (`α`, `ℓ`, `8`) splice seamlessly at junctions by maximizing tangent continuity $\cos\Delta\theta$ without $180^\circ$ needle spikes. |
| **Word-Final EVA `[n]` (`in`/`iin`)** | **1 unbroken stroke**: Slanted down-right minim turning right at the baseline and curving **upward and back to the left** as an unloaded hairline finial (`_humanist_anti_grain_cost_mm = 0`). | N/A |
| **Tall Gallows (`k`, `t`, `p`, `f`)** | **Strict 2-Phase Construction**: (1) Tall vertical hampes pulled **top-to-bottom first** (preventing upward split-quill ink splatter), welded straight across intersections (`_resolve_collinear_junctions` + `Step 6b` EDT column ridge) with zero Y-junction kinks; (2) Upper crossbar + head loop(s) executed second. | Tall ascenders integrated directly into the single continuous left-to-right cursive tour. |
| **Trajectory Geometry** | **Analytical 4-Control-Point Cubic Bézier** (`_fit_cubic_bezier_piece`, regularized least squares within $0.22\text{ mm}$ tolerance) + physical hand inertia, eliminating sub-nib pixel-staircase tremor by construction. | Curvilinear Taubin zero-shrinkage Gaussian fairing + loop-seam smoothing (`0` sharp cusps). |

---

## 4. Closed-Loop Word Decomposition & Ductus Re-Segmentation

`GenerativeTypewriterDecomposer` (`src/voynich_ductus/embeddings/word_decomposition.py`) unifies visual template matching with physical stroke plausibility:

1. **Disjoint Candidate Cut Lattice (`_build_word_lattice`)**: Combines connected components, supralinear diacritics ($\le 0.55\text{ mm}$), Euclidean Distance Transform (EDT) ink valleys, and 1D latent trajectory velocity peaks $\|dZ/dx\|$ from `WordScribalEncoder`, while locking all interior loop cavities (`holes_c`) so cuts can never slice across `'o'`, `'a'`, `'d'`, or gallows eyes.
2. **Unsupervised `24×24` Sprite Dictionary & Viterbi MDL (`fit_on_word_masks`, `decompose_word`)**: Induces character prototypes per loop stratum via Ward clustering and finds the globally optimal word segmentation minimizing sprite reconstruction error + MDL code length + physical millimeter width priors.
3. **Closed-Loop Ductus Feedback (`refine_glyph_slices_with_ductus`)**:
   - Every wide Voynich candidate glyph ($W \ge 3.10\text{ mm}$) is test-rendered by `CalligraphicVectorizer(max_strokes=4)`.
   - If all 4 quill strokes are exhausted (`len(strokes) == 4`) yet the rendered variable-width ribbon still misses $\ge 14\%$ of the ink ($\ge 0.35\text{ mm}^2$ uncovered residue), the slice is physically flagged as an under-segmented multi-glyph ligature and split at its deepest hole-safe interior ink valley.

---

## 5. Paleographic Judge & Autonomous Self-Calibration (`autotune_ductus_loop.py`)

To avoid Goodhart's Law (where high pixel IoU masks unnatural "Parkinsonian" zigzags or plugged loop eyes), `scripts/autotune_ductus_loop.py` implements a **multi-scribe Paleographic Judge** across 20 real Voynich glyphs (Scribes 1–5) and 8 real Codex Seraphinianus cursive traps:

$$\mathcal{S}_{\text{judge}} = \max\!\Big(0,\; 0.55\,\text{IoU}_{\text{ribbon}} + 0.20\,\text{Recall}_{\text{ribbon}} + 0.25\,\text{HoleOpen} - P_{\text{jerk}} - P_{\text{law}}\Big)$$

- **$\text{HoleOpen} \in [0, 1]$**: Fraction of enclosed loop cavities remaining unplugged after rendering the true variable-width ribbon $w(s)$.
- **$P_{\text{jerk}}$**: Penalty on sub-nib ($< 0.40\text{ mm}$) directional reversals ($\cos\Delta\theta < 0$).
- **$P_{\text{law}}$**: Script-specific paleographic law violations (right-to-left inversions on Seraphinianus; chopped `[o]` or `[n]`, clockwise single loops, kinked gallows stems, or straight upward anti-grain stem pushes on Voynich).
- **Autonomous Calibration (`--autotune`)**: Sweeps physical hyperparameters (`hole_margin_scale`, `gain_bias`, `inertia_scale`, `fit_cubic_bezier`), accepts strictly improving states without law regressions, renders side-by-side visual proof plates (`Scan | True Ribbon + Arrows`), and persists optimal defaults to `src/voynich_ductus/vectorizer/calibrated_ductus_params.json`.

---

## 6. Lisa Fagin Davis (2022) Five-Scribe Registry & Forensic Ductus Tells (`codicology.py`)

In addition to **Layfield & Davis (2026) Singulion booklet ordering** (`get_layfield_davis_order`), `src/voynich_ductus/ingestion/codicology.py` integrates **Lisa Fagin Davis's (2022) Five-Scribe paleographic model**:

1. **Canonical Scribe Attribution (`get_davis_scribe_attribution`)**: Maps every folio (`f1r`–`f116v`, including mixed Herbal bifolia in Quires 4–7, Quire 8 splits `f57v`=1 vs `f57r`/`f66`=5 vs `f58`/`f65`=3, Astrological `f67`–`f73`=4, Balneological `f75`–`f84`=2, Rosettes `f85`/`f86`, Pharmaceutical, and Starred Recipes `f103`–`f116`=3) to `davis_scribe` $\in \{1, 2, 3, 4, 5\}$.
2. **Automated Forensic Ductus Profiler (`extract_davis_scribal_forensics`)**: Quantifies the exact micro-kinematic tells described in Davis (*Voynich Paleography*, CEUR Vol. 3313, p. 3 & §5.2):
   - **EVA `[n]` Finial Flourish**: Single-stroke continuity ratio, bottom turn angle ($90^\circ$ wide loop in Scribe 1 vs $\approx 45^\circ$ tight bounce in Scribe 2), and horizontal left-reach past the initial minim touchdown (positive left reach in Scribes 1 & 5 vs open right finish in Scribe 4).
   - **Gallows `[k]` & `[f]` Crossbar Execution**: Lifted straight horizontal crossbar ratio (Scribes 2 & 4) vs continuous/bowed apex crossbar ratio (Scribes 1, 3, 5).
   - **Bridge-Gallows Ligatures (§5.2)**: Automatic detection of wide multi-ascender connected gallows spans ($H \ge 3.0\text{ mm}, W \ge 5.2\text{ mm}$).

---

## 7. Visual Color Legend in the Interactive Explorer (`grand_glyph_explorer.html`)

| Visual Element | Color | Kinematic Meaning |
| :--- | :--- | :--- |
| **Green Dot (`●`)** | `#10b981` | Initial pen touchdown point (`start` of each stroke) |
| **Stroke 1 (`—`)** | `#38bdf8` (Cyan) | Primary stroke (e.g. CCW loop on `o`, minim + finial on `n`, first vertical hampe on gallows) |
| **Stroke 2 (`—`)** | `#10b981` (Emerald) | Second stroke after pen lift (e.g. right minim of `a`, second leg or lifted crossbar of `k`/`f`) |
| **Stroke 3 (`—`)** | `#f59e0b` (Amber) | Third stroke (e.g. upper gallows head loop or detached Seraphinianus diacritic) |
| **Stroke 4 (`—`)** | `#c084fc` (Violet) | Fourth stroke (compound benched gallows ceiling `cth`/`ckh`) |
