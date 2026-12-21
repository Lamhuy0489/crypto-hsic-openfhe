# Zero-Hallucination Citation Vault & Verification Protocol

## 1. Golden Rule: ZERO Hallucinated Citations or Broken Links
- **NEVER** write a BibTeX entry, DOI, arXiv ID, author list, page range, or URL from memory alone.
- Every citation used in a manuscript MUST exist in the project's `papers/` vault and pass programmatic verification through at least one official scholarly registry:
  1. **Crossref API:** `https://api.crossref.org/works/<doi>?mailto=<email>` (for Springer, IEEE, ACM, Nature, Elsevier DOIs)
  2. **DOI.org Content Negotiation:** `https://doi.org/<doi>` with header `Accept: application/vnd.citationstyles.csl+json` (works for BOTH Crossref and DataCite DOIs such as UCI repository DOIs!)
  3. **arXiv Official API:** `https://export.arxiv.org/api/query?id_list=<id1>,<id2>` (batch query!) + `https://arxiv.org/pdf/<id>.pdf`
  4. **Europe PMC / PMC:** `https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML` (official Springer/Nature Open Access JATS XML — zero anti-bot gates!)
  5. **PMLR / NeurIPS Proceedings:** `https://proceedings.mlr.press/` and `https://proceedings.neurips.cc/`

> **Note on Publisher Anti-Bot Gates:** Do NOT scrape or attempt to bypass JS/PoW "Client Challenge" gates on publisher web pages (e.g., `link.springer.com` or `eprint.iacr.org` when returning 403/Client Challenge). Always fetch metadata via Crossref / DOI.org / OpenAlex / EuropePMC / arXiv and fetch legally open-access full texts from arXiv, EuropePMC, PMLR, or NeurIPS.

## 2. Standard `papers/` Folder Hierarchy
Organize downloaded papers and citation indices cleanly inside `papers/`:
```text
papers/
├── PAPER_VAULT_INDEX.md               # Master Markdown table: Key, Year, Title, Authors, Local PDF, Verified Link, Role
├── references.bib                     # 100% API-verified BibTeX for sn-jnl (every entry has doi and/or official url)
├── verified_metadata.json             # Machine-readable audit trail of verification source per entry
├── 01_applied_intelligence_samples/   # Published Applied Intelligence (10489) articles + style_analysis_summary.json
├── 02_he_ckks_openfhe/                # CKKS, Bootstrapping, IND-CPA^D, OpenFHE, BSGS, Encrypted NN
├── 03_hsic_xai_faithfulness/          # HSIC, HSIC-XAI, QFF, RFF, SHAP, LIME, ERASER, RISE
├── 04_dp_privacy_xai_attacks/         # DP-SGD, Mironov RDP, No-BN DP, MIA, Privacy Risks of XAI, Model Extraction
└── 05_datasets_benchmarks/            # MIMIC-IV, ECG/MIT-BIH, UCI Adult, FICO HELOC
```

## 3. Mandatory Verification Checks Before Citing
1. **PDF Integrity Check:** Every downloaded `.pdf` must verify `open(f, 'rb').read(5) == b'%PDF-'` (prevents accidentally saving HTML error/challenge pages as `.pdf`).
2. **Canonical Link Standard:**
   - If the paper has a verified DOI -> set `url = {https://doi.org/<doi>}` as primary link (canonical, permanent, required by Springer Nature!).
   - If arXiv-only -> set `url = {https://arxiv.org/abs/<id>}` + `eprint` + `archivePrefix = {arXiv}`.
   - If PMLR / NeurIPS without DOI -> set the exact official proceedings abstract URL.
3. **100% Key Audit:** Before compiling the manuscript, run a script verifying that:
   - Every `\cite{...}` in the `.tex` manuscript exists in `papers/references.bib`.
   - Zero entries in `references.bib` have empty `author`, `title`, `year`, or `url`.
   - Every factual claim attributed to a cited paper matches its actual downloaded PDF/XML in `papers/`.
