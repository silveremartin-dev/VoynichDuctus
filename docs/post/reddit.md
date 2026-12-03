# Reddit post — VoynichDuctus (Clean-Room 3-Stage + Closed-Loop Update)

## Suggested subreddits

- **r/MachineLearning**: `[P]` tag — unsupervised alphabet induction (DINOv2 + physical-mm Bézier kinematics + closed-loop Analysis-by-Synthesis), offline-to-online derendering.
- **r/voynich**: core community — critical feedback on EVA circularity, recto/verso show-through removal, and Voynich segmentation limits.
- **r/DigitalHumanities** / **r/computervision** / **r/Paleography**: computational paleography, recto/verso bleed subtraction, and script-agnostic ductus analysis.

---

**Title:** [P] VoynichDuctus: an open-source digital paleography lab reconstructing scribal ductus and emergent alphabets directly from ink (Voynich MS & Codex Seraphinianus)

---

Hi all,

I've been building **VoynichDuctus**, an open-source Python laboratory for script-agnostic digital paleography, tested side-by-side on the **Voynich Manuscript** (*Beinecke MS 408*, 1404–1438) and Luigi Serafini's asemic ***Codex Seraphinianus*** (1981).

### Why

Most computational work on the Voynich Manuscript runs statistics on the **EVA transliteration** (1990s ASCII scheme). EVA embeds human segmentation calls (`ch`, `sh`, `cth`, `aiin`) directly into the token stream. **VoynichDuctus** runs 100% blind to EVA/Currier/v101: it extracts physical pen trajectories in millimeters and induces an emergent canonical alphabet (`G01..Gnn`) directly from the ink.

### What the clean-room 3-Stage pipeline does

1. **Stage 1 — Folio-Agnostic Ink Field & Word Envelopes**:
   - **Voynich (`225 mm` folio scale, native ~14 px/mm HD)**: Automatic **Recto/Verso Show-Through Subtraction** (`fNr ↔ fNv`, centroid-initialized ECC affine registration with `leaf_iou ≈ 0.99`, vellum translucency estimation) + iron-gall blue+green *Black Top-Hat* (`~1.1 mm`) anti-stain filtering.
   - **Codex Seraphinianus (`350 mm` plate scale)**: Automatic 90° upright redressment of sideways scans, word-gap splitting (`≥ 1.15 mm`), and `2×` bicubic upscaling on low-DPI (`< 9 px/mm`) crops so tight cursive `'e'` loops open naturally.
2. **Stage 2 — Dual-Engine Physical-mm Ductus Extraction**:
   - **Voynich**: 40° beveled goose quill (`0.45 mm` nominal, `0.65 mm` max nib, 1–4 strokes/glyph with pen lifts).
   - **Seraphinianus**: Continuous left-to-right monoline cursive ribbon with **tangent-continuous Hierholzer Eulerian crossing traversal** (smooth figure-8 `L+Z` loops) and arc-length-proportional sampling.
   - Side-by-side comparative **Euler-Bernoulli topological skeleton** (`cv2.approxPolyDP`) on every glyph.
3. **Stage 3 — Parameter-Free Emergent Alphabet + Closed-Loop Analysis-by-Synthesis**:
   - Post-scaled **16-D PCA DINOv2 + continuous winding & millimeter kinematics** clustered via parameter-free **Kneedle-Fisher Ward clustering** with `48×48` consensus medoids.
   - **Closed-Loop Refinement (`ClosedLoopStage3Refiner`)**: Level A local `(dx, dy, sx, sy)` registration & conservative reassignment (`+8%` IoU guard) + Level B 1D Viterbi DP word re-segmentation (`+3%` monotonic whole-word IoU gate, 100% lossless Stage 2 stroke preservation).
4. **Interactive Explorer & Diagnostics**:
   - Standalone 4-panel HTML workbench (`Scan` | `Continuous Bézier Ductus` | `Closed-Loop Canonical Gxx Rewrite`), `BenchmarkSuite` ($H_1, H_2$, DFA Hurst $H$, LZMA, Markov vs. 15th-c. Latin herbal, Timm self-citation, Rugg Cardan grille, and uniform noise), and **74 pytest tests**.

### Quantitative Results (11-Page HD Verification Batch)

| Corpus | Emergent Alphabet | Stage 3 Whole-Word IoU (Before → After Closed-Loop) | Recall / Precision | $H_1$ / $H_2$ | Hurst $H$ (DFA) | LZMA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voynich (`f1r` / 5 HD folios)** | 52 archetypes | `44.79%` → **`57.60%`** (`+12.81 pts`) | `74.8%` / `71.3%` | `5.52` / `4.84` | `0.67` | `0.25` |
| **Seraphinianus (`p011` / 6 plates)** | 45 archetypes | `29.35%` → **`43.99%`** (`+14.64 pts`, +50% rel.) | `64.9%` / `58.3%` | `4.86` / `4.31` | `0.71` | `0.19` |
| **Uniform Noise (Control)** | — | — | — | `4.69` / `4.51` | `0.47` | `0.63` |

*(No Seraphinianus raster scans are distributed in the repo — only derived vector/coordinate JSONs.)*

### Honest Self-Critique (What Worked & What Still Fails)

- **No decipherment or translation claims** — strictly geometric & information-theoretic measurements.
- **Seraphinianus Stage 2 & 3 worked surprisingly well**: Stage 2 reproduces Serafini's cursive loops faithfully, and closed-loop Stage 3 produces visually recognizable canonical text.
- **Voynich Stage 3 is still noisy compared to a human paleographer**: heavy parchment degradation and residual over-segmentation (`~6.95` glyphs/word vs `~5.0–5.5` EVA chars) still fragment words, and greedy positional EVA concordance over-assigns `'o'` to impure clusters.
- **Low-DPI plugged loops flatten to bars** (e.g., tiny `1 mm` double-`'e'` with zero interior white pixels become horizontal bars under medial-axis skeletonization).
- **Next horizon**: replacing open-loop binarization + Ward clustering with end-to-end **differentiable template learning** (*The Learnable Typewriter* / DTI-Sprites) directly on grayscale word images.

Repo (MIT): https://github.com/silveremartin-dev/VoynichDuctus

Critical feedback from paleographers, CV/ML researchers, and Voynich analysts is very welcome!

— Silvère Martin-Michiellot
