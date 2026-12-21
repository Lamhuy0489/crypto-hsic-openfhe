# LaTeX Font Preamble, `sn-jnl` Fixes, Vector Matplotlib `rcParams` & Visual QA Checklist

## 1. Overleaf-Ready `sn-jnl` Preamble (Vietnamese Draft / Easy Switch to English)

```latex
\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}

% Vietnamese on pdfLaTeX (remove these 3 lines and add \usepackage[T1]{fontenc} for English submission)
\usepackage[utf8]{inputenc}
\usepackage[T5]{fontenc}
\usepackage[vietnamese]{babel}

\usepackage{graphicx}
\usepackage{multirow}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{stmaryrd}         % \llbracket, \rrbracket for ciphertexts
\usepackage{amsthm}
\usepackage{mathrsfs}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc}
\usepackage{url}
\usepackage{hyperref}

% Critical sn-jnl + babel fix for underscores in LNCS/Springer DOIs
\AtBeginDocument{\def\burl#1{\url{#1}}}

% Curated Q1 restrained palette for TikZ diagrams
\definecolor{q1blue}{HTML}{2B5B84}
\definecolor{q1teal}{HTML}{1E6F64}
\definecolor{q1slate}{HTML}{475569}
\definecolor{q1amber}{HTML}{9A6700}
\definecolor{q1bg}{HTML}{F8FAFC}
```

---

## 2. Publication Matplotlib `rcParams` Boilerplate (Vector PDF)

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.2,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#334155",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.55,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "legend.framealpha": 0.95,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})
```

### Curated Muted Color Constants
```python
C_HERO  = "#1E7F5C"  # Muted Teal-Green (Proposed Method)
C_BLUE  = "#2B5B84"  # Springer Steel Blue (Primary Baseline)
C_OCHER = "#D97724"  # Muted Ochre (Secondary Baseline)
C_RED   = "#B83B3B"  # Muted Crimson (Attack / Plaintext Leakage)
C_GRAY  = "#94A3B8"  # Cool Slate Gray (Legacy Baseline)
C_PURP  = "#6B5B95"  # Muted Plum (Auxiliary Stage)
C_DARK  = "#1F2937"  # Charcoal Edge / Annotation
```

---

## 3. Exact Print Width Reference

| Target Template | Column Width | Suggested Matplotlib `figsize` (in) | Target Print Font |
| :--- | :---: | :---: | :---: |
| Springer `sn-jnl` (1-col) | `119 mm` (`4.68 in`) | 1×2: `(9.6, 3.9)` · 1×3: `(10.2, 3.6)` · 2×2: `(9.2, 6.2)` | `8.0–9.5 pt` |
| IEEE 2-col (1 column) | `88 mm` (`3.46 in`) | `(4.2, 3.0)` | `8.0 pt` |
| IEEE / NeurIPS (full width) | `175 mm` (`6.89 in`) | 1×3: `(10.2, 3.5)` · 2×2: `(9.2, 6.0)` | `8.5–9.5 pt` |

---

## 4. 12-Point Visual QA Checklist (Mandatory Before Finalizing PDF)
1. **100% English inside all figures** (zero Vietnamese inside TikZ/Matplotlib assets).
2. **Zero text/label overlap** across bars, lines, legends, and annotations.
3. **Zero arrow collisions** with boxes, headers, or borders in TikZ diagrams.
4. **Restrained 2–3 hue palette** (zero rainbow AI-slop).
5. **Concise 2-line node text** (no paragraphs stuffed into diagram boxes).
6. **Zero marketing suptitles or `!` exclamation marks** in plots.
7. **Readable print font size** at final column width.
8. **Legend clearance** (never overlaps data or bar values; pad `ylim` by `15–22%`).
9. **Despined axes & subtle grid behind data** (`axes.axisbelow = True`).
10. **Exact numeric consistency** between plots, tables, and experiment JSON logs.
11. **Grayscale & colorblind safety** via hatches (`//`, `..`) + distinct markers (`o`, `s`, `^`, `D`).
12. **Pure vector output** (`.tex` TikZ + `.pdf` charts; zero blurry PNG rasters in Overleaf ZIP).
