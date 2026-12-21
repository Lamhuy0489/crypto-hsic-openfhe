# Q1 Scientific Paper Visual Design System (Empirical Reference)

Derived directly from visual inspection of published figures in *Applied Intelligence* (Springer Nature, 2024–2025), *NeurIPS* (2018–2022), and *IEEE Access / S&P* FHE & XAI papers.

---

## 1. Curated Academic Color Palettes (Muted, Print-Safe, Colorblind-Safe)

### Palette A — Springer / IEEE Technical Architecture (TikZ Pipelines)
Use **2 primary hues + neutral slate** (modeled after clean Springer *Applied Intelligence* & *IEEE* system schemes):
- **Primary Steel Blue** (Core encrypted / main ML pipeline): Stroke `#2B5B84`, Fill `#EEF4FA` (or `steel!8`)
- **Secondary Muted Teal** (Output / XAI / verification module): Stroke `#1E6F64`, Fill `#ECF6F4` (or `teal!7`)
- **Neutral Slate** (Zones, offline prep, secondary blocks): Stroke `#475569`, Fill `#F8FAFC`
- **Subtle Amber Accent** (Optional highlight for 1 special mechanism such as Bootstrapping or Threat boundary): Stroke `#9A6700`, Fill `#FEF9EE`
- **Text & Arrows:** Dark charcoal `#1F2937` (never harsh pure `#000000` on large fills; thin crisp `0.65–0.85pt` strokes).

### Palette B — Quantitative Plots (Colorblind-Safe Okabe–Ito / Paul Tol Muted)
For bar charts & multi-curve plots comparing 3–5 methods:
- **Proposed Method (Hero):** Deep Forest/Teal `#1B7837` or `#0072B2` (solid, bold marker, crisp dark edge `#111827`)
- **Strong Baseline 1 (e.g., SHAP):** Muted Navy/Steel `#3B6EA5`
- **Baseline 2 (e.g., LIME):** Muted Ochre/Terracotta `#D97724`
- **Weak/Legacy Baseline (e.g., Old Gaussian / Plaintext Risk):** Warm Gray `#9CA3AF` or Muted Crimson `#C0392B` (for attack/leakage bars)
- **Additional Series (4-Dataset Line Plots):**
  1. `#2B5B84` (Steel Blue, circle `o`)
  2. `#C0392B` (Muted Crimson, square `s`)
  3. `#D97724` (Muted Ochre, triangle `^`)
  4. `#1E7F5C` (Muted Teal-Green, diamond `D`)

### Grayscale Print Safety
Always pair color with secondary visual channels:
- **Line plots:** Distinct markers (`o`, `s`, `^`, `D`) + distinct linestyles (`-`, `--`, `-.`, `:`).
- **Bar plots:** Subtle hatch patterns (`""`, `"//"`, `".."`, `"xx"`) or clear bar ordering + crisp `0.6pt` dark edge outlines (`edgecolor="#222222"`).

---

## 2. Exact Print Widths & Typography Standards

| Venue / Layout | Exact Print Width | Recommended Matplotlib `figsize` (in) | Target Print Font Size |
| :--- | :---: | :---: | :---: |
| **Springer `sn-jnl` (1-col, Applied Intelligence)** | `119 mm` (`4.68 in`) | Single panel: `(5.2, 3.3)` · 2-panel: `(7.6, 3.2)` · 2×2 grid: `(8.2, 5.8)` | `8.5–9.5 pt` at print scale |
| **IEEE 2-Column (single col)** | `88 mm` (`3.46 in`) | `(3.6, 2.6)` | `8 pt` |
| **IEEE / NeurIPS Full Width** | `174–178 mm` (`6.85–7.0 in`) | 2-panel: `(7.0, 2.9)` · 3-panel: `(8.8, 3.0)` | `8.5–9.5 pt` |

**Golden Rule on Scaling:** Never design a `14 in` wide figure with `9 pt` font and shrink it down to `4.68 in` (`sn-jnl`) — that turns `9 pt` text into unreadable `3 pt` dust! Keep `figsize` width between `7.2–8.8 in` with `9.5–11 pt` matplotlib fonts (which scale cleanly to `7.5–9 pt` at `sn-jnl` print width).

---

## 3. Publication Matplotlib Boilerplate

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def apply_q1_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,          # Vector TrueType fonts in PDF
        "ps.fonttype": 42,
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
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
        "legend.framealpha": 0.92,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
```

### Plot Craft Do's and Don'ts
- **DO:** Use neutral, crisp panel titles `(a) Sufficiency Loss@5`, `(b) Multi-m Stability`.
- **DO:** Put units & direction arrows directly in axis labels: `Sufficiency Loss@5 (↓)`, `Spearman ρ (↑)`, `Latency (s)`.
- **DO:** Save both `.pdf` (embedded in LaTeX `\includegraphics`) and `.png` (for `view_file` visual QA).
- **DON'T:** Add loud multi-line `plt.suptitle("Our Method Beats Everything!")` banners — let the LaTeX `\caption{}` carry the scientific claim.
- **DON'T:** Clutter every bar with oversized overlapping annotations; annotate only hero bars or key contrasts with generous headroom (`ylim` padded by `15–22%`).

---

## 4. Clean LaTeX TikZ Architecture Standards

```latex
% Define restrained Springer/IEEE technical palette in preamble or TikZ scope
\definecolor{q1blue}{HTML}{2B5B84}
\definecolor{q1teal}{HTML}{1E6F64}
\definecolor{q1slate}{HTML}{475569}
\definecolor{q1amber}{HTML}{9A6700}
\definecolor{q1bg}{HTML}{F8FAFC}
```

- **Node text budget:** Maximum **2 short lines** per box (`\textbf{Title}\\[1.5pt] concise math/tag`). Never stuff 4-line bulleted paragraphs inside TikZ rectangles.
- **Stroke discipline:** `line width=0.65pt` for inner nodes, `0.75pt` for arrows (`-{Stealth[length=4.5pt,width=3.5pt]}`), subtle `0.6pt` dotted/dashed frames (`q1slate!45`) for trust-boundary containers.
- **Container headers:** Left-aligned small-caps or crisp `7.5pt` bold slate label with generous padding above the top row of nodes (`inner ysep` asymmetric or explicit header anchor).
- **Arrow routing:** Strictly horizontal/vertical orthogonal tracks with dedicated channels (`xshift`/`yshift`) so NO arrow ever crosses a box, text label, or another arrow.
