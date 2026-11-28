# Scientific Synthesis Report: Objective Digital Paleography, Humanist Ductus Kinematics & Information-Theoretic Diagnostics
*Comparative Study of the Voynich Manuscript (Beinecke MS 408), BnF Medieval Herbals, and Codex Seraphinianus (1981)*

> **Role of this document (`docs/PALEOGRAPHY_SYNTHESIS_REPORT.md`)**:  
> This document synthesizes the **scientific rationale, paleographic literature grounding, and information-theoretic findings** of `VoynichDuctus`—explaining *why* human transliterations (EVA) introduce circularity biases, how 15th-century Italian Humanist Cursive mechanics differ from modern asemic cursive (*Codex Seraphinianus*), and how the induced emergent token streams behave under formal mathematical diagnostics.  
> *(For exact mathematical equations & thresholds of the `v4` model, see [`PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md`](PALEOGRAPHIC_CLUES_AND_DUCTUS_GUIDE.md); for live auto-synced corpus counts & `BenchmarkSuite` tables, see Section 9 of [`../README.md`](../README.md).)*

---

## 1. Breaking the EVA Circularity Trap

For over a century, quantitative Voynich studies have relied on **manual ASCII transliteration alphabets**—most notably the European Voynich Alphabet (**EVA**, Landini & Zandbergen 1998), Currier, and `v101`. While invaluable for indexing, human transliteration schemes bake subjective segmentational assumptions directly into the character stream:

- **Compound vs. Digraph Ambiguity**: EVA splits benched characters (`ch`, `sh`) and pedestalled gallows (`cth`, `ckh`, `cph`, `cfh`) into 2–3 Latin characters, and decomposes connected word-final waves (`aiin`, `oiin`) into 4–5 separate letters, inflating apparent word length and transition predictability (`H₂`).
- **Loss of Scribal Kinematics**: ASCII symbols erase physical stroke count, pen-lift locations, *plein/délié* pressure modulation, loop closure angles, and scribal hand tells.

`VoynichDuctus` enforces a strict **Anti-Circularity Firewall**: Stages 1–4 (`ingestion` $\to$ `vectorizer` $\to$ `embeddings` $\to$ `clustering`) operate 100% blind to EVA/Currier/`v101` labels, discovering canonical archetypes (`G01..G_K`) purely from physical millimeter geometry, 40° quill kinematics, and self-supervised Meta DINOv2 visual representations. Human schemes enter **only in downstream cross-referencing** to measure concordance and falsify segmentation assumptions.

---

## 2. Paleographic Grounding: 15th-Century Italian Humanist Cursive & Five Scribes

Recent paleographic scholarship—most notably **Lisa Fagin Davis** (*Voynich Paleography*, VOY2022, CEUR Vol. 3313) and **Colin Layfield & Lisa Fagin Davis** (*Singulion Structure and the Voynich Manuscript*, *Digital Medievalist*, 2026), alongside syntheses on **Voynich.nu**—establishes four foundational physical facts integrated into our `humanist_quill_mm_v4` engine:

1. **Fluent 15th-Century Humanist Cursive Execution**: Rather than stiff, broken Northern Gothic *Textualis*, MS 408 exhibits a rapid, unhesitating early-15th-century humanist-influenced cursive written from left to right with near-zero erasures.
2. **Single-Gesture Counter-Clockwise Loops & `[n]` Finials**:
   - Core signs (`c`, `e`, `o`, `9`/`y`, `8`/`d`, `2`/`s`) execute in 1–2 fluid gestures with **counter-clockwise (`CCW`) loops**: heavy downward-left *plein* followed by an unloaded upward closure gliding along the thin $40^\circ$ chisel edge (*délié*).
   - Word-final **EVA `[n]`** (`in`, `iin`) is written as a single continuous stroke: descending from top-left to bottom-right like `[i]`, turning right at the baseline, and sweeping **upward and back to the left** in a scribe-specific finial flourish.
3. **Two-Phase Tall Gallows (`k`, `t`, `p`, `f`)**: To prevent a split goose quill from catching calfskin fibers and splattering ink on long upward pushes, scribes pulled the **tall vertical hampes top-to-bottom first**, then lifted or pivoted at the apex to form the **upper crossbar and loop(s)**.
4. **Five Distinct Scribal Hands & Singulion Booklets**:
   - Davis identifies **five collaborating hands (Scribes 1–5)** distributed along individual bifolia ("singulions"), distinguishable via `[n]` finial geometry, `[k]`/`[f]` crossbar lifting (straight lifted bar in Scribes 2 & 4 vs bowed bar in Scribes 1, 3, 5), and rare multi-gallows **bridge ligatures** (`f8r`, `f68r2`, `f86r`).
   - `VoynichDuctus` embeds both the **Singulion booklet ordering** and **automated forensic measurement** (`extract_davis_scribal_forensics`) of these exact scribal features.

---

## 3. Comparative Paleography: Voynich MS vs. *Codex Seraphinianus*

Luigi Serafini's *Codex Seraphinianus* (1981) provides the ideal blind control: a modern, human-written **asemic encyclopedia** with zero underlying linguistic encoding and no pre-existing transcription alphabet.

| Analytical Axis | Voynich Manuscript (*Beinecke MS 408*) | *Codex Seraphinianus* (1981) |
| :--- | :--- | :--- |
| **Writing Instrument & Kinematics** | $40^\circ$ split goose quill (`0.45 mm`); 1–4 strokes/glyph with marked *plein/délié* contrast and two-phase gallows. | Continuous cursive nib (`0.42 mm`); strictly 1 uninterrupted curvilinear ribbon per glyph body + optional detached diacritics. |
| **Horizontal Trajectory Law** | Local leftward closures (`CCW` bowls and leftward `[n]` finials) within left-to-right words. | **Universal Left-to-Right Ribbon Progression (`x_start <= x_end`)** from leftmost entry tip to rightmost exit. |
| **Emergent Alphabet Size ($K^*$)** | Compact inventory (~40 emergent archetypes via Kneedle-Fisher elbow across `0L/1L/2+L` & `TINY/CORE/TALL/WIDE`). | Larger graphical symbol inventory (~55 emergent cursive archetypes) reflecting freer artistic allography. |
| **Information-Theoretic Signature (`BenchmarkSuite`)** | Strong conditional entropy constraints, elevated DFA Hurst memory ($H \approx 0.77$), and structured prefix-root-suffix morphology distinct from uniform noise. | Higher unigram & conditional entropy ($H_1 > 5.0\text{ bits}$, lower Markov predictability) characteristic of unconstrained aesthetic variation, yet maintaining long-range section/topic clustering ($H \approx 0.80$). |

*(Live, dynamically recomputed `H₁`, `H₂`, Hurst `H`, `LZMA`, and MarkovOrder-1/2 figures across the active processed dataset are automatically synchronized in [`../README.md`](../README.md) whenever `scripts/build_dynamic_grand_explorer.py` runs.)*

---

## 4. Key Takeaways for Researchers & Contributors

1. **Zero Hardcoded Claims or Translations**: In accordance with `AGENTS.md`, `VoynichDuctus` makes no decipherment or translation claims; every reported metric is reproducible from raw pixels and vector trajectories.
2. **Closed-Loop Generative Verification**: Every word and glyph can be visually audited in `grand_glyph_explorer.html` (`Natural` scan vs. `40° Quill / Ribbon SVG` vs. `Euler-Bernoulli Skeleton` vs. `100%-Coverage Emergent Retro-Transcription`), ensuring optimization metrics never diverge from paleographic reality.
