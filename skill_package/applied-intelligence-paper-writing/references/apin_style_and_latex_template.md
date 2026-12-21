# Applied Intelligence (Springer 10489) — Empirical Style Analysis & `sn-jnl` LaTeX Template

## 1. Empirical Structural Benchmarks (Measured from 7 Published 2023–2025 Articles)

Analyzed directly from 7 full-text Open Access / author-accepted papers published in *Applied Intelligence* (Springer Nature, ISSN 0924-669X / 1573-7497, archived in `papers/01_applied_intelligence_samples/`):

| Metric | Observed Range across 7 *Applied Intelligence* Papers | Target Standard for Our Manuscript |
| :--- | :---: | :---: |
| **Abstract Length** | `138 – 254` words (mean `~206` words, single unstructured paragraph) | **`180 – 230` words**, 1 paragraph, 0 citations |
| **Keywords** | `4 – 6` keywords | **`5 – 6`** concise keywords |
| **Manuscript Length (`sn-jnl`)** | `26 – 36` pages (standard full research paper) | **`24 – 32`** single-column `sn-jnl` pages |
| **Figures** | `6 – 14` figures (architecture, scaling curves, heatmaps, bar charts) | **`6 – 9`** crisp vector/high-DPI figures |
| **Tables** | `7 – 12` tables (related-work matrix, datasets, utility, XAI, security, runtime) | **`8 – 10`** structured `booktabs` tables |
| **References** | `36 – 57` references (mean `~49` refs) | **`37 – 55`** 100% API-verified references |
| **Declarations Block** | Present in **100%** of 2024–2025 accepted manuscripts | **Mandatory** full Springer Nature `Declarations` |

### Observed Published Samples in `papers/01_applied_intelligence_samples/`
1. `10.1007/s10489-025-06770-1` (2025, 33pp, 7 tables, 36 refs) — *PretopoMD: Pretopology-based Mixed Data Hierarchical Clustering* (`Applied Intelligence` 55(15), 973)
2. `10.1007/s10489-024-05808-0` (2024, 32pp, 6 figs, 7 tables) — *Explainable cognitive decline detection in free dialogues...*
3. `10.1007/s10489-024-05536-5` (2024, 36pp, 14 figs, 10 tables, 57 refs) — *Unveiling Hidden Factors: Explainable AI for Feature Boosting...*
4. `10.1007/s10489-024-05953-6` (2024, 12 tables, 46 refs) — *Privacy Constrained Fairness Estimation for Decision Trees*
5. `10.1007/s10489-025-06989-y` (2025, 26pp, 12 figs, 7 tables, 51 refs) — *Personalized Federated Learning with Exact Stochastic Gradient Descent* (`Applied Intelligence` 55, 1123)
6. `10.1007/s10489-022-03926-1` (2023) — *Protect the Intellectual Property of Dataset against Unauthorized Use*
7. `10.1007/s10489-022-04378-3` (2023, official Springer JATS XML `PMC9838479`, 12 figs, 9 tables, 57 refs) — *Cross-collection latent Beta-Liouville allocation model training with privacy protection...*

---

## 2. Official Springer Nature `sn-jnl` LaTeX Skeleton

Use Springer Nature's official class `sn-jnl.cls` with numbered math/CS bibliography style (`sn-mathphys-num`):

```latex
\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}

\usepackage{graphicx}
\usepackage{multirow}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{amsthm}
\usepackage{mathrsfs}
\usepackage{booktabs}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{xcolor}
\usepackage{hyperref}

\theoremstyle{thmstyleone}
\newtheorem{theorem}{Theorem}
\newtheorem{proposition}{Proposition}
\newtheorem{lemma}{Lemma}
\theoremstyle{thmstyletwo}
\newtheorem{remark}{Remark}
\theoremstyle{thmstylethree}
\newtheorem{definition}{Definition}

\begin{document}

\title[Short Running Title]{Full Descriptive Title of the Manuscript}

\author*[1]{\fnm{First} \sur{Author}}\email{first.author@university.edu}
\author[1]{\fnm{Second} \sur{Author}}\email{second.author@university.edu}

\affil*[1]{\orgdiv{Department}, \orgname{University}, \orgaddress{\city{City}, \country{Country}}}

\abstract{150--250 words unstructured paragraph. Zero citations. Include problem, method, multi-dataset quantitative wins, and impact.}

\keywords{Explainable artificial intelligence, Homomorphic encryption, Differential privacy, Hilbert--Schmidt independence criterion, CKKS bootstrapping}

\maketitle

\section{Introduction}\label{sec:intro}
% Motivation -> Concrete Gaps -> Numbered Contributions -> Organization

\section{Related work}\label{sec:related}
% Thematic subsections + Comparative Matrix Table (Table 1)

\section{Preliminaries}\label{sec:prelim}
% Notation Table + CKKS/IND-CPA^D + DP-SGD/RDP + HSIC/QFF

\section{Proposed framework}\label{sec:method}
% Threat model -> Architecture -> Theorems + Algorithms + Depth/Rotation Complexity

\section{Experiments and results}\label{sec:experiments}
% Datasets -> Setup -> Utility -> Faithfulness & Multi-m -> 4-Layer Security -> Live OpenFHE & Bootstrapping

\section{Discussion and limitations}\label{sec:discussion}

\section{Conclusion}\label{sec:conclusion}

\section*{Declarations}
\begin{itemize}
  \item \textbf{Funding:} ...
  \item \textbf{Competing interests:} The authors declare that they have no competing interests.
  \item \textbf{Ethics approval and consent to participate:} Not applicable (all experiments use publicly available, de-identified benchmark datasets).
  \item \textbf{Consent for publication:} Not applicable.
  \item \textbf{Data availability:} All benchmark datasets (MIMIC-IV, Leipzig ECG, UCI Adult, FICO HELOC) are publicly accessible via their cited repositories.
  \item \textbf{Code availability:} Complete reproducible code and OpenFHE scripts will be released upon publication.
  \item \textbf{Author contributions:} (CRediT roles per author).
\end{itemize}

\bibliography{references}
\end{document}
```

---

## 3. High-Impact Writing & Presentation Rules for *Applied Intelligence* Reviewers
1. **Contrastive Framing in Introduction:** Explicitly contrast legacy approaches (e.g., leveled TenSEAL $x^2$ networks without bootstrapping, local Gaussian perturbation, uncalibrated output noise) against rigorous cryptographic & statistical solutions — reviewers immediately appreciate honest flaw diagnosis.
2. **Table Discipline:** Use `\toprule`, `\midrule`, `\bottomrule` (`booktabs`); never use vertical rules (`|`); always include units, arrows (`$\uparrow$` / `$\downarrow$`), and `mean $\pm$ std`; bold the best and underline second-best values.
3. **Algorithm & Theorem Clarity:** Put every key mathematical claim (e.g., Binary-Mask Exact RBF Theorem, 0-Depth Fused Layer-1 Equivalence) in a formal `\begin{theorem}...\end{theorem}` + concise `\begin{proof}...\end{proof}` and summarize the encrypted protocol in an `\begin{algorithm}` block with exact multiplicative depth annotations.
4. **Honest Limitations:** Dedicated `Discussion and Limitations` subsection explicitly analyzing trade-offs (`RingDim=65536` vs `131072` IND-CPA$^D$, CPU 4-core vs 32-core/GPU scaling, low-variance negative ECG beats) dramatically reduces reviewer pushback.
