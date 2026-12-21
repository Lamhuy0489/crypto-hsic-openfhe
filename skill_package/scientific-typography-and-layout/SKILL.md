---
name: scientific-typography-and-layout
description: Publication-grade typography, font engineering, color/palette design, vector Matplotlib styling, and Springer Nature (sn-jnl) / Overleaf LaTeX layout skill for both English and Vietnamese academic manuscripts. Solves exact Overleaf pdfLaTeX pitfalls (Vietnamese utf8+T5+babel, sn-jnl threeparttable resizebox conflict, BibTeX \burl DOI underscores, duplicate DOI URLs in sn-mathphys-num.bst, vector TrueType pdf.fonttype=42, despined colorblind/grayscale-safe charts, and 12-point visual QA). Use whenever configuring LaTeX preambles, fonts, tables, vector charts, Overleaf projects, or polishing PDF typography and visual layout.
---
# Scientific Typography, Fonts & Publication Layout (`scientific-typography-and-layout`)

Use this skill whenever setting up **LaTeX fonts, document templates (`sn-jnl`, IEEE, NeurIPS), color palettes, table formatting, vector Matplotlib styling, or Overleaf-ready builds** for Q1 academic papers (supporting both **Vietnamese drafts** and **English journal submissions**).

Consult the bundled engineering reference for copy-pasteable configs and checklists:
- [references/latex_fonts_and_plot_rcparams.md](references/latex_fonts_and_plot_rcparams.md) — Exact Overleaf-native `pdfLaTeX` preamble for Vietnamese & English, `sn-jnl.cls` pitfall fixes, curated muted palettes, exact `sn-jnl`/IEEE print-width sizing table, vector Matplotlib `rcParams` boilerplate, and 12-point Visual QA checklist.

---

## 1. Overleaf-Native Font & Encoding Standards (`pdfLaTeX`)

### Vietnamese Drafts on Overleaf (Zero Custom Font Errors!)
Always use the standard `pdfLaTeX` stack (works natively out-of-the-box on Overleaf with `sn-jnl.cls` — no XeLaTeX/LuaLaTeX font path failures):
```latex
\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}
\usepackage[utf8]{inputenc}
\usepackage[T5]{fontenc}
\usepackage[vietnamese]{babel}
```
- Localize theorem/algorithm captions cleanly:
  ```latex
  \renewcommand{\ALG@name}{Thuật toán}
  \renewcommand{\proofname}{Chứng minh}
  \renewcommand{\algorithmicrequire}{\textbf{Đầu vào:}}
  \renewcommand{\algorithmicensure}{\textbf{Đầu ra:}}
  ```
- **Switching to English submission later:** Simply remove `T5` and `babel[vietnamese]` (or switch to `\usepackage[T1]{fontenc}`), keep all math macros and 100% English vector figures untouched!

### Critical `sn-jnl.cls` & BibTeX Pitfalls (Solved Permanently)
1. **`threeparttable` vs `\resizebox` Crash:** `sn-jnl.cls` wraps single-column `table` in `threeparttable`, which breaks `\resizebox{\textwidth}{!}{\begin{tabular}...}`. **Fix:** Use `\begin{table*}[tbp]` for wide resized tables, and use explicit wrapping `p{0.44\textwidth}` columns for narrow tables so font size stays crisp and uniform.
2. **Underscore `_` Crash in Springer LNCS DOIs (`\burl`):** `sn-mathphys-num.bst` emits `\burl{https://doi.org/10.1007/978-..._15}`, causing `Missing $ inserted` under `babel`. **Fix:** Load `\usepackage{url}` and `\AtBeginDocument{\def\burl#1{\url{#1}}}`!
3. **Duplicate DOI Links in `sn-mathphys-num.bst`:** If a BibTeX entry contains BOTH `doi = {10....}` AND `url = {https://doi.org/10....}`, `sn-mathphys-num.bst` prints the URL twice! **Fix:** Omit `url` on entries that already have `doi`; keep `url` on arXiv/PMLR/NeurIPS entries without a DOI.
4. **European Accents in `T5` Encoding:** Convert non-Vietnamese accented author names (`é`, `ö`, `á`, `í`, `ý`, `\u00a0`) in `references.bib` to pure TeX accents (`{\'e}`, `{\"o}`, `{\'a}`, etc.) so the same `.bib` compiles cleanly in BOTH `T5` (Vietnamese) and `T1` (English).
5. **En-Dash Outside Math Mode:** Never write `$0.188\text{--}0.642$` (may render as minus inside math); write `$0.188$--$0.642$` so LaTeX renders a true typographic en-dash (`–`).
6. **Math in Section Headings (`hyperref` PDF bookmarks):** Wrap math in section titles using `\texorpdfstring{IND-CPA$^{\text{D}}$}{IND-CPA^D}` for zero PDF bookmark warnings.

---

## 2. Publication Color Palette & Vector Chart Typography

### Palette & Print-Width Discipline
- **Colorblind-safe muted palette (max 4–5 harmonious hues):**
  - Hero / Proposed: Muted Teal-Green `#1E7F5C`
  - Primary / Strong Baseline: Springer Steel Blue `#2B5B84`
  - Secondary Baseline: Muted Ochre `#D97724`
  - Alert / Leakage / Attack: Muted Crimson `#B83B3B`
  - Legacy / Neutral: Cool Slate Gray `#94A3B8` · Charcoal Edge `#1F2937`
- **Grayscale-print redundancy:** Always pair colors with distinct hatches (`""`, `"//"`, `".."`) on bar charts and distinct markers/linestyles (`o-`, `s--`, `^-.`, `D-`) on line plots.
- **Exact Print Font Scaling:** For `sn-jnl` (`119 mm` text width), design Matplotlib figures at `figsize` width `8.8–10.2 in` with `9.2–10.0 pt` fonts and `pdf.fonttype = 42` (embedded TrueType vector text). Never shrink a `14 in` plot into a `4.68 in` column!
- **Minimalist Despined Framing:** Remove top & right spines, set subtle dashed grid (`alpha=0.55`, `#CBD5E1`) strictly behind bars (`axes.axisbelow = True`), zero marketing suptitles, zero exclamation marks (`!`), **100% English inside all figures**, and `15–22%` vertical headroom above the highest bar/label so legends never clip data.

---

## 3. Overleaf Packaging & Final PDF Audit
- Include ONLY pure source files + vector assets (`.tex`, `.bib`, `.cls`, `.bst`, `figures/*.tex`, `figures/*.pdf`) in the Overleaf `.zip` (typically `< 500 KB`, builds in seconds on Overleaf with razor-sharp vector zoom!).
- Before declaring a PDF ready:
  1. Run 4-pass build (`pdflatex → bibtex → pdflatex → pdflatex`).
  2. Verify `0` LaTeX errors, `0` undefined citations/refs, `0` `[?]`/`??` in `pdftotext`, and `0` `Overfull \hbox`.
  3. Visually inspect rendered pages (`pdftoppm` + `view_file`) for Page-1 Title+Abstract+Keywords fit, balanced `[tbp]` float placement, crisp tables, and zero legend/label overlap across every figure.
