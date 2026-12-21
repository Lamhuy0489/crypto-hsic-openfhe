---
name: tikz-architecture-pipelines
description: Specialized LaTeX TikZ skill for drawing publication-grade Q1 academic architecture diagrams, multi-party ML/cryptographic pipelines, trust-boundary system schemes, and SIMD/memory slot-packing schematics (modeled directly on Springer Applied Intelligence, NeurIPS, and IEEE S&P visual standards). Includes ready-to-adapt battle-tested TikZ templates, orthogonal zero-crossing arrow routing patterns, restrained 2-hue academic palettes, concise 2-line node grammar, mandatory 100% English figure labels, and a Render -> Visually Inspect -> Fix verification loop. Use whenever designing or redrawing pipeline, architecture, or protocol diagrams natively in LaTeX TikZ for Overleaf.
---
# Native LaTeX TikZ Architecture & Pipeline Diagrams (`tikz-architecture-pipelines`)

Use this skill whenever drawing **system architectures, end-to-end pipelines, client–server protocols, or SIMD/tensor/memory packing schematics** directly in LaTeX `TikZ` for Overleaf and Q1 journals (*Applied Intelligence*, *IEEE TIFS/TDSC*, *NeurIPS*, *ACM CCS*).

Before writing TikZ code, inspect both battle-tested reusable templates bundled with this skill:
- [references/tikz_pipeline_template.tex](references/tikz_pipeline_template.tex) — Clean 3-zone trust-boundary architecture template (Offline / Trusted Client / Honest-but-Curious Server, orthogonal side channels, optional dashed/amber branch, right-aligned zone header trick so vertical arrows never collide with titles).
- [references/tikz_simd_slot_template.tex](references/tikz_simd_slot_template.tex) — Clean horizontal slot-packing / tensor-fusion step-by-step schematic template.

---

## 1. Visual Craft Rules (Authentic Q1 Paper Look, Zero "AI Slop")

1. **100% English Inside All TikZ Diagrams:** Keep every node title, math annotation, zone header, and arrow label in concise academic English — even when drafting the surrounding paper in Vietnamese — so diagrams transfer directly to English journal submission without redrawing.
2. **Restrained 2-Hue Academic Palette:** Define 5 clean hex colors in the preamble and stick to them strictly:
   ```latex
   \definecolor{q1blue}{HTML}{2B5B84}  % Primary pipeline / client encryption
   \definecolor{q1teal}{HTML}{1E6F64}  % Output / XAI / decryption stage
   \definecolor{q1slate}{HTML}{475569} % Neutral frames, offline prep, arrows
   \definecolor{q1amber}{HTML}{9A6700} % Single optional highlight (e.g., Bootstrapping)
   \definecolor{q1bg}{HTML}{F8FAFC}    % Ultra-light zone background tint
   ```
   - Use **pure white** or **7–12% tint** (`q1blue!7`, `q1teal!7`) for node fills, thin crisp `0.7pt` borders, and `0.65pt` `densely dashed` trust-boundary zones.
   - NEVER use rainbow neon boxes (bright orange + pink + purple + cyan in the same figure).
3. **Concise 2-Line Node Grammar (No Paragraph Walls):**
   - Line 1 (`\textbf{...}`): Short 2–5 word step name, optionally numbered `(1) Single-Point Encryption`.
   - Line 2 (`\footnotesize`): Compact mathematical notation or key spec (`$x_0 \in \mathbb{R}^d \mapsto \llbracket c_{\text{in}} \rrbracket$ (1 Ct, 32.5 MB)`).
   - Move detailed prose explanations to the LaTeX `\caption{}` and main text.
4. **Native Print-Width Geometry & Modular Overleaf Inclusion:**
   - Design total TikZ width around `11.2–12.0 cm` so `\resizebox{\textwidth}{!}{\input{figures/fig1_pipeline_tikz.tex}}` renders near `1.0×` scale inside Springer `sn-jnl` (`119 mm`) with readable `7.5–8.5pt` text.
   - Always keep each TikZ figure in its own file (`figures/figN_*.tex`) and include it via `\input{...}` for effortless Overleaf editing.

---

## 2. Orthogonal Zero-Crossing Arrow Routing Rules

To guarantee zero arrow–text or arrow–box collisions on the first try:
1. **Dedicated Outer Channels for Long Return/Offline Arrows:**
   - Route Offline → Server inputs along the **left outer corridor** (`-- ++(-8mm, 0) |- (target.west)`).
   - Route Server → Client return paths along the **right outer corridor** (`-- ++(8mm, 0) |- (target.east)`).
2. **Dedicated Horizontal Corridors for Optional/Feedback Loops:**
   - Leave `11–13 mm` vertical gap between adjacent rows inside a zone; route bidirectional feedback arrows cleanly down the middle of that corridor (`-- ++(0, -5.8mm) -| (boot.north)`).
3. **Zone Header Clearance Trick:**
   - If a vertical arrow enters a zone from the **top-left**, right-align that zone's title (`\node[zhead, anchor=east] at ([xshift=-6pt, yshift=-6pt]z_srv.north east)`) so the vertical shaft passes cleanly through open whitespace without touching a single character!
4. **Pure Vertical Drops:**
   - Use TikZ perpendicular intersections `(src.south) -- (src.south |- dst.north)` for perfectly vertical connectors (never slightly slanted diagonal lines!).

---

## 3. Mandatory Render → Visually Inspect → Fix Loop

After writing or editing any TikZ file:
1. Compile with `pdflatex` (0 errors, 0 `Overfull \hbox`).
2. Render the page via `pdftoppm -png -r 140 -f <page> -l <page> main.pdf /tmp/check_tikz`.
3. Open the rendered PNG with `view_file` and inspect:
   - Does ANY arrow shaft touch a zone header, node border, or rotated label?
   - Is every math symbol (`\llbracket`, `\widetilde{\text{Diag}}`, subscripts) crisp and unclipped?
   - Is text comfortably readable at normal page zoom?
4. Fix any millimeter-level collision, recompile, and re-inspect until 100% spotless.
