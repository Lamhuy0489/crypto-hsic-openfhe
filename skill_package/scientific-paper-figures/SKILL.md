---
name: scientific-paper-figures
description: Publication-grade scientific figure, architecture pipeline (LaTeX TikZ), and quantitative plot (vector Matplotlib/PGF) design workflow grounded in empirical visual analysis of Q1 Springer Applied Intelligence, NeurIPS, IEEE, and ACM papers. Enforces anti-AI-slop restraint (muted 2-3 color palettes, concise node labels, despined minimalist plots, grayscale/colorblind safety), mandatory 100% English figure labels, exact print-width typography, and a strict Render -> Visually Inspect -> Fix quality loop. Use whenever designing, drawing, redrawing, auditing, or fixing diagrams and plots for academic papers.
---
# Scientific Paper Figures & Pipeline Design (`scientific-paper-figures`)

Use this skill whenever creating, redesigning, or auditing **system architecture diagrams, cryptographic/ML pipeline schematics, or quantitative experimental charts** for Q1 journals and conferences (e.g., *Applied Intelligence*, *IEEE TIFS/TDSC/TPAMI*, *NeurIPS*, *ICML*, *ACM CCS*).

Before generating any figure code, consult both bundled design references:
- [references/q1_visual_design_system.md](references/q1_visual_design_system.md) — Empirically calibrated palettes (Springer Steel-Blue/Slate, Okabe–Ito muted), exact print-width sizing (`sn-jnl` 1-col `119 mm` / IEEE 2-col `88 mm` & `178 mm`), Matplotlib `rcParams` boilerplate, and clean TikZ architecture styles modeled after real published *Applied Intelligence* & *NeurIPS* papers.
- [references/visual_qa_checklist.md](references/visual_qa_checklist.md) — Mandatory 12-point visual inspection checklist executed on every rendered figure before acceptance.

---

## Core Non-Negotiable Rules (Anti-"AI-Slop" Standard)

### 1. 100% English Inside EVERY Figure (Always!)
- **Every text element embedded inside a figure** — diagram nodes, arrow annotations, axis labels, tick labels, legends, subpanel tags `(a), (b)`, and callouts — **MUST be written in concise, standard academic English**, even when drafting the surrounding manuscript in Vietnamese or another language.
- **Rationale:** Figures are expensive to regenerate and are reused across English journal submissions, slides, and arXiv preprints. Only LaTeX `\caption{...}` text changes with manuscript language.

### 2. Visual Restraint Over "AI Rainbow Soup"
Real published Q1 figures (verified directly from *Applied Intelligence* 2024–2025, *NeurIPS*, and *IEEE* papers) look unmistakably human-crafted because of restraint:
- **Palette cap:** Use at most **2–3 muted, desaturated hues** + crisp charcoal (`#1F2937`) + neutral slate (`#64748B`) + pure white background. **NEVER** combine saturated orange, purple, hot pink, bright cyan, and lime green boxes in one diagram.
- **No paragraph walls inside boxes:** Each architecture/pipeline node should contain **1 short title (2–5 words)** and at most **1 concise subtitle or math symbol** (e.g., `$x_0 \in \mathbb{R}^d$`, `$\widetilde{\text{Diag}}_r$`, `BSGS + Cheb-SiLU`). Put detailed explanations and metrics in the LaTeX `\caption{}` and body text!
- **No marketing slogans or exclamation marks (`!`) inside plots:** NEVER write chart titles like `"Our Method beats X on 4/4!"` or giant multi-line bold suptitles. Use clean, neutral panel titles (`(a) Sufficiency Loss@5`, `(b) Ranking Stability vs. m`) or omit redundant titles altogether and explain the takeaway in `\caption{}`.
- **Clean whitespace & alignment:** Prefer thin crisp borders (`0.6–0.8pt`), subtle fills (`5%–10%` tint or pure white), strict grid alignment, orthogonal/straight arrows, and generous margins so nothing feels cramped.

### 3. Vector-First Tool Selection
- **Architecture, Pipeline, Protocol & Slot-Packing Diagrams → Pure LaTeX `TikZ` (`.tex` included via `\input{}`):**
  - Renders 100% crisp vector graphics in the exact document font and math engine (`$\llbracket c \rrbracket$`, `$\varepsilon$`, `$\text{IND-CPA}^\text{D}$`).
  - Editable directly inside Overleaf in seconds without external drawing tools.
  - Design natively at target column width (`~11.8 cm` for Springer `sn-jnl`, `~17.5 cm` for 2-column full width) so `\resizebox` scaling stays near `0.95–1.0×` (never shrink a 25 cm wide diagram down to 11 cm!).
- **Quantitative Charts (Bar, Line, Stacked Latency, Scaling Curves) → Publication Matplotlib Exported as Vector `.pdf` (plus `.png` preview):**
  - Save directly as `.pdf` (`plt.savefig("fig.pdf", bbox_inches="tight")`) with `pdf.fonttype = 42` (embedded TrueType vector text).
  - Despine top & right axes, put ultra-subtle horizontal gridlines (`alpha=0.22`, `linewidth=0.6`) strictly behind data (`ax.set_axisbelow(True)`), and encode series with **both color AND distinct markers/hatches** for colorblind & grayscale-print clarity.

---

## Mandatory 4-Step Figure Production & Visual QA Loop

**NEVER** write TikZ or Matplotlib code and assume it looks right. For EVERY figure:

1. **Plan Layout & Exact Print Dimensions:**
   - Choose exact aspect ratio matching `\textwidth` (`sn-jnl`: width `4.7–6.8 in` scaled smoothly to `119 mm`, font sizes `8.5–10 pt` at print scale).
   - Map out explicit coordinates/grid tracks so arrows NEVER cross boxes or other arrows.
2. **Generate Vector Artifact:**
   - Compile TikZ inside a standalone test or directly in `main.tex` via `pdflatex`.
   - Run Matplotlib script exporting vector `.pdf` + `200 DPI` `.png` preview.
3. **Render & Visually Inspect (`view_file`):**
   - Convert compiled PDF pages/figures via `pdftoppm -png -r 150` and inspect EVERY figure image with `view_file`.
   - Score against all 12 checks in [references/visual_qa_checklist.md](references/visual_qa_checklist.md) (text overlap, arrow collisions, tiny/unreadable fonts, margin clipping, legend covering data, stray non-English text, exclamation marks, number mismatch vs tables).
4. **Fix & Re-Verify Until 100% Clean:**
   - If ANY flaw appears (even a 2 mm arrow touching a border or a legend brushing a bar), adjust coordinates/spacing, re-render, and re-inspect with `view_file` before finalizing.
