# Mandatory 12-Point Visual QA Checklist (Render → Inspect → Fix)

After rendering EVERY figure (both TikZ compiled in PDF and Matplotlib `.pdf` → `.png` via `pdftoppm`), open the rendered image with `view_file` and verify ALL 12 items:

| # | Check | Pass Condition |
| :---: | :--- | :--- |
| 1 | **100% English Text** | Zero non-English words inside any box, axis label, title, legend, or annotation. |
| 2 | **Zero Text Overlap** | No label touches or overlaps another label, bar, line, border, or tick mark. |
| 3 | **Zero Arrow Collisions** | In TikZ diagrams, no arrow cuts across a node, zone title, or another arrow. |
| 4 | **Anti-AI-Slop Palette** | Max 2–3 muted academic hues + slate/white; no saturated rainbow neon boxes. |
| 5 | **Concise Node Text** | Architecture boxes have at most 2–3 short lines (no dense paragraphs inside boxes). |
| 6 | **No Marketing Titles / `!`** | Zero exclamation marks (`!`) or promotional suptitles inside charts; neutral panel headers `(a), (b), ...`. |
| 7 | **Readable Print Font Size** | Every label, tick, legend, and subscript is comfortably legible at target column width (`sn-jnl` 119 mm). |
| 8 | **Legend Clearance** | Legends sit cleanly in whitespace or above/below axes without obscuring bars, curves, or data labels. |
| 9 | **Axis Headroom & Framing** | Top & right spines removed; grid subtle behind data; `ylim` gives 15–22% breathing room above tallest bar/annotation. |
| 10 | **Exact Numeric Consistency** | Every plotted value matches the manuscript tables and verified JSON experiment logs to the exact decimal. |
| 11 | **Grayscale & Colorblind Safe** | Series remain distinguishable in grayscale via distinct markers, linestyles, or subtle hatches. |
| 12 | **Vector Crispness** | Figures embedded as native LaTeX `TikZ` (`.tex`) or vector `.pdf` (no blurry low-DPI rasters). |

If ANY single item fails, fix the source code, re-render, and re-inspect with `view_file` until 12/12 pass.
