---
name: applied-intelligence-paper-writing
description: End-to-end academic paper writing, structuring, Springer Nature LaTeX (sn-jnl) formatting, and zero-hallucination citation verification workflow tailored specifically to Applied Intelligence (Springer Nature, Journal 10489, ISSN 0924-669X). Derived from empirical structural analysis of accepted 2023-2025 Applied Intelligence articles across XAI, Privacy-Preserving ML, Differential Privacy, and Tabular/Clinical AI. Use whenever drafting, structuring, revising, formatting, or verifying references for a manuscript targeting Applied Intelligence (Springer) or similar Q1/Q2 Springer Nature AI journals.
---

# Applied Intelligence (Springer 10489) Paper Writing & Verified Citation Workflow

Use this skill whenever preparing, drafting, revising, formatting, or verifying references for a journal manuscript targeting **Applied Intelligence** (Springer Nature, Journal 10489, `https://link.springer.com/journal/10489`).

Before writing a single paragraph of manuscript text, consult both bundled reference guides:
- [references/apin_style_and_latex_template.md](references/apin_style_and_latex_template.md) — Empirical anatomy of 7 accepted 2023–2025 *Applied Intelligence* papers, exact Springer Nature `sn-jnl` LaTeX template, section-by-section blueprint, figure/table standards, and mandatory `Declarations` block.
- [references/citation_verification_protocol.md](references/citation_verification_protocol.md) — Zero-hallucination citation vault protocol (`papers/`, `references.bib`, `PAPER_VAULT_INDEX.md`) and automated API verification via Crossref / arXiv / EuropePMC / DOI.org.

---

## Mandatory 7-Stage Manuscript Authoring Pipeline

### Stage 1 — Zero-Hallucination Citation Vault FIRST (Before Drafting)
1. **NEVER invent or guess a citation, author list, year, venue, DOI, or URL from memory.**
2. Before writing `Introduction` or `Related Work`, assemble a structured local `papers/` vault organized by topic (`01_applied_intelligence_samples/`, `02_...`, `03_...`, etc.), download all legally open-access PDFs/XMLs (arXiv, EuropePMC, PMLR, NeurIPS, OpenReview), and verify 100% of metadata programmatically via official APIs (`Crossref`, `DOI.org` CSL, `arXiv`, `EuropePMC`).
3. Maintain two synchronized files:
   - `papers/references.bib` — clean BibTeX compatible with `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}`, including verified `doi` and `url` fields on every entry.
   - `papers/PAPER_VAULT_INDEX.md` — human-readable table linking each BibTeX key to its local PDF, canonical `https://doi.org/...` / `https://arxiv.org/abs/...` URL, and exact role in the paper.
4. **Always include 2–4 relevant recent *Applied Intelligence* articles (2023–2025)** in `Related Work` to demonstrate clear topical fit with the journal's readership.

### Stage 2 — Title, Unstructured Abstract (150–250 Words) & Keywords (4–6)
- **Title:** Clear, specific, method + domain + key guarantee (avoid vague buzzwords).
- **Abstract (strictly 150–250 words, single unstructured paragraph):**
  1. 1–2 sentences: Practical problem & concrete gap in prior methods.
  2. 2–3 sentences: Proposed framework and core technical mechanisms.
  3. 2–3 sentences: Quantitative results across multiple datasets (exact AUROC/Faithfulness/Security/Latency numbers!).
  4. 1 sentence: Broad impact / deployability takeaway.
  - **Rules:** NO citations (`\cite{}`) in Abstract; define every acronym on first use; match all numbers 100% to experimental JSON telemetry.
- **Keywords:** 4–6 concise indexable terms (e.g., *Explainable artificial intelligence; Homomorphic encryption; Differential privacy; Hilbert–Schmidt independence criterion; CKKS bootstrapping; Tabular clinical data*).

### Stage 3 — Section-by-Section *Applied Intelligence* Blueprint
Follow the empirical 7-section structure observed across accepted 2024–2025 *Applied Intelligence* papers (typical length: 20–35 double-spaced `sn-jnl` pages, 7–12 tables, 6–14 figures, 40–60 verified references):
1. **`1 Introduction`:** High-stakes motivation → concrete limitations of existing approaches (backed by verified citations) → research questions / objectives → **numbered bulleted list of 4–5 concrete, falsifiable contributions** → brief roadmap paragraph ("The remainder of this paper is organized as follows...").
2. **`2 Related Work`:** Group cleanly by thematic sub-areas (e.g., *Encrypted Neural Network Inference*, *Privacy-Preserving XAI & HSIC*, *Differential Privacy & Attacks on Explanations*). **Include a Qualitative Comparison Matrix Table** contrasting prior works against the proposed method across key properties (`✓ / ✗ / Partial`).
3. **`3 Preliminaries`:** Crisp mathematical definitions and notation table (e.g., CKKS / IND-CPA$^D$, $(\varepsilon,\delta)$-DP & Mironov RDP, HSIC & QFF) so reviewers never guess symbols.
4. **`4 Proposed Method`:**
   - **System & Threat Model** (explicitly define Honest-but-Curious Server, Malicious Client / Decryption Oracle, and Protected Assets).
   - **End-to-End Architecture Diagram** (vector PDF/high-DPI PNG).
   - **Formal Theorems / Propositions** with clean proofs (e.g., Binary-Mask Exact RBF Theorem, 0-Depth Fused Layer-1 Equivalence, Post-Processing DP Guarantee).
   - **Algorithm Pseudocode** (`algorithmicx` / `algpseudocode`) + **Multiplicative Depth & Rotation Complexity Analysis Table**.
5. **`5 Experimental Evaluation`:**
   - **5.1 Datasets & Leak-Free Preprocessing Protocol** (summary table of all datasets: rows, features, class ratio, sensitive attributes, SIMD block size; explicitly state split-first anti-leakage protocol).
   - **5.2 Experimental Setup, Baselines & Metrics** (hardware specs, exact cryptographic parameters `RingDim`, `Scale/First`, `NumLargeDigits`, `HEStd_128_classic`, `mean ± std` across seeds/samples).
   - **5.3 Predictive Utility & Polynomial Approximation Fidelity** (multi-seed DP-SGD vs Non-DP vs Legacy baselines).
   - **5.4 XAI Faithfulness & Multi-$m$ Stability Scaling** (vs KernelSHAP, LIME, Exact RBF, Old Gaussian HSIC).
   - **5.5 4-Layer Adversarial Security Audit** (MIA, Attribute Inversion, IND-CPA$^D$, Model Extraction).
   - **5.6 Live Encrypted Runtime, Bandwidth & Bootstrapping Telemetry** (stage-by-stage breakdown + `O(1)` multi-$m$ scaling + multi-round bootstrapping).
6. **`6 Discussion and Limitations`:** Honest analysis of trade-offs (e.g., `RingDim=65536` vs `131072` IND-CPA$^D$, CPU vs multi-core/GPU scaling, low-variance negative samples in extreme-imbalance datasets, future extensions).
7. **`7 Conclusion`:** Concise synthesis of proven findings and concrete future directions (never introduce new claims or citations here).

### Stage 4 — Mandatory Springer Nature `Declarations` Block
Every *Applied Intelligence* submission MUST conclude (before `\bibliography{references}`) with a `Declarations` section containing ALL standard Springer Nature statements:
- `Funding`
- `Competing interests` / `Conflict of interest`
- `Ethics approval and consent to participate` (explicitly state public de-identified benchmark status for clinical datasets such as MIMIC-IV & ECG)
- `Consent for publication`
- `Data availability` (with exact dataset citations/links)
- `Code availability`
- `Author contributions` (CRediT taxonomy: Conceptualization, Methodology, Software, Validation, Formal analysis, Writing – original draft, Writing – review & editing, Supervision)

### Stage 5 — Writing Style & Claim-to-Evidence Rigor
- Write in clear, formal, concise academic prose (for Vietnamese draft-first workflows, keep all figures 100% in English via `tikz-architecture-pipelines` and `scientific-typography-and-layout` so converting to English submission requires editing only `.tex` prose).
- **Proposed Method Naming Rule:** NEVER append internal iteration suffixes (`v1`, `v2`, `final`) to a first-time proposed framework (e.g., write `Crypto-HSIC`, not `Crypto-HSIC v2`, unless a prior version was formally published).
- **Zero unverified numbers & zero exclamation marks (`!`):** Every metric in prose, tables, and captions MUST trace back directly to an archived experiment JSON report, with neutral academic tone (replace casual `!` with explanatory footnotes).
- **Bold** the best result and *underline* the second-best in every comparison table; always include direction arrows `(↑)` / `(↓)` and `mean ± std`.
- Every figure and table must be explicitly referenced and analyzed in the text ("As shown in Fig. 3...", "Table 5 reveals three key findings...") — and always verify that announced counts ("three key findings") match the exact number of bullets!

### Stage 6 — Pre-Submission Audit & Overleaf Packaging Checklist
Before finalizing any manuscript draft, verify:
- [ ] **Page-1 Fit:** Title, authors, affiliations, Abstract (150–250 words, 0 citations), and Keywords (4–6) all fit cleanly on Page 1.
- [ ] **Citation Integrity:** Every `\cite{key}` exists in `papers/references.bib`, has a verified DOI or official URL, and renders with zero duplicate DOI URLs (`sn-mathphys-num.bst`) and zero `[?]`/`??`.
- [ ] **Length & Layout:** Total length hits the empirical *Applied Intelligence* target (`24–36` single-column `sn-jnl` pages), `0` LaTeX errors, `0` `Overfull \hbox`.
- [ ] **Consistency:** Every symbol is defined in text or Notation Table; all `mean ± std`, `RingDim`, `Depth`, `epsilon`, and latency numbers match the JSON logs and figures 100%.
- [ ] **Mandatory Declarations:** All 7 Springer Nature `Declarations` subsections are present and complete.
- [ ] **Overleaf ZIP:** Package pure source + vector assets (`.tex`, `.bib`, `.cls`, `.bst`, `figures/*.tex`, `figures/*.pdf`) into a lean self-contained `.zip` tested with 4-pass `pdflatex -> bibtex -> pdflatex -> pdflatex`.
