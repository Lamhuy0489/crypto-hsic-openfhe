# Crypto-HSIC: Privacy-Preserving Feature Attribution with 128-bit CKKS and DP-SGD

End-to-end **Privacy-Preserving Explainable AI (PP-XAI)** framework executing encrypted neural-network inference and nonlinear **Hilbert–Schmidt Independence Criterion (HSIC)** feature attribution directly on **OpenFHE v1.5.1** (`HEStd_128_classic` 128-bit security), evaluated across **four benchmark tabular/clinical datasets**: **MIMIC-IV (ICU Mortality)**, **Leipzig/MIT-BIH ECG**, **UCI Adult Census Income (48K)**, and **FICO HELOC**.

---

## Key Contributions

1. **Strictly No-BatchNorm DP-SGD with HE-Aware Activation Bounding:** Replaces `BatchNorm1d` with strictly per-sample vectorized DP-SGD (`torch.func.vmap(grad)`, Poisson subsampling, exact Mironov RDP accounting at $\delta = 10^{-5}$) plus soft domain penalties ($\tau_h = 3.5$, $\tau_y = 5.5$) keeping 100% of activations inside tight Chebyshev convergence domains (degree `(15, 15)` match rate **99.65%–99.98%**).
2. **Exact Binary-Coalition RBF Theorem & Even-Order Sym-QFF-RBF ($D = 4$):** Proves that binary coalition masks $B \in \{-1, +1\}^{m \times d}$ collapse the feature RBF Gram matrix $K_k$ into an exact rank-2 form (0% feature kernel approximation error), while even Gauss–Hermite symmetry ($M = 4 \to 2$ positive nodes, $D = 4$) cuts trigonometric evaluations by $4\times$ and absorbs HSIC scaling constants at **0 multiplicative depth**.
3. **Single-Ciphertext Upload (`32.5 MB`) & 0-Depth Layer-1 BSGS Diagonal Fusion:** Enforces single-point masking against client batch-stuffing, replicates $x_0$ into $m \in \{32, \dots, 512\}$ parallel coalitions via $\log_2(m)$ rotate-and-add operations (0 depth), and fuses coalition masks $\tilde{B}$ and baseline offsets $x_{\text{base}}$ directly into Layer-1 Halevi–Shoup BSGS plaintext diagonals (**0 extra multiplicative depth**, **$O(1)$ neural-network runtime in $m$**).
4. **4-Layer Empirical Security Defense, IND-CPA$^D$ & 2-Round Periodic Sparse Bootstrapping:** Combines training-set DP-SGD (Layer 1), 128-bit CKKS encryption (Layer 2), OpenFHE `NOISE_FLOODING_DECRYPT` against Li–Micciancio key recovery on $\text{RingDim} \in \{65536, 131072\}$ (Layer 3), and server-side $(m-1)$ coalition-probability erasure + optional output perturbation against model extraction (Layer 4), alongside **2-round Periodic Sparse Bootstrapping** enabling 4-hidden-layer deep networks ($\sim 36$–$38$ virtual levels within physical depth $26$).

---

## Summary of Audited Results (4 Datasets, 128-bit OpenFHE v1.5.1)

| Dataset | DP-SGD $\varepsilon$ ($\delta{=}10^{-5}$) | DP-SGD Test AUROC | Cheb `(15,15)` Match | Suff@5 ($\downarrow$): Crypto-HSIC / LIME / SHAP | Coalition MIA AUROC | Plaintext $\to$ CKKS Inversion Adv. | Live OpenFHE $m{=}512$ Latency (4-Core CPU) | Live Spearman $\rho$ [Top-5] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MIMIC-IV** ($d{=}40$) | $5.08$ | $0.9474 \pm 0.0046$ | **99.65%** | **0.0510** / 0.1317 / 0.0681 | 0.4742 | $10.4\% \to \mathbf{0.0\%}$ | 61.64 s ($N{=}1$) / 58.17 s ($m{=}64$) | **0.9905** [92% at $m{=}256$] |
| **Leipzig ECG** ($d{=}20$) | $5.25$ | $0.9488 \pm 0.0044$ | **99.98%** | **0.0431** / 0.0675 / 0.0525 | 0.4881 | $70.7\% \to \mathbf{0.0\%}$ | $54.87 \pm 0.36$ s | **0.994–0.996** [100%]* |
| **UCI Adult** ($d{=}41$) | $3.86$ | $0.8936 \pm 0.0034$ | **99.91%** | **0.0341** / 0.1311 / 0.0392 | 0.4871 | $90.6\% \to \mathbf{0.0\%}$ | $57.88 \pm 0.17$ s | **0.9916** [98%] |
| **FICO HELOC** ($d{=}23$) | $5.22$ | **$0.8028 \pm 0.0015$** | **99.77%** | 0.0837 / 0.1369 / **0.0660** | 0.5389 | $75.8\% \to \mathbf{0.0\%}$ | $54.33 \pm 0.24$ s | **0.9963** [98%] |

*\*On Leipzig ECG ($N=10$: 5 abnormal + 5 ultra-confident normal beats at $p \approx 0.005$), overall $\rho = 0.8423$ due to near-zero probability variance ($\sim 10^{-5}$) on normal beats, while clinically actionable abnormal arrhythmia beats achieve $\rho = 0.994$–$0.996$ and Top-5 $= 100\%$. Full IND-CPA$^D$ at $\text{RingDim}=131072$ achieves $\rho = 0.9850$ in $148.2\text{ s}$ (MIMIC-IV) and $\rho = 0.9950$ / Top-5 $= 100\%$ in $133.1\text{ s}$ (Adult). Deep 4-layer DP-SGD ($\varepsilon=5.08$, AUROC $= 0.9492$) completes 2-round Periodic Sparse Bootstrapping in $102.77\text{ s}$ with $\rho = 0.9859$ and Top-5 $= 100\%$.*

---

## Repository Structure

```text
crypto-hsic-openfhe/
├── README.md                          # Project overview, audited metrics & reproduction guide
├── data/
│   └── README.md                      # Official download links & DUA instructions (raw CSVs gitignored)
├── experiments/
│   ├── exp001_mimic_arch_search/      # 5-architecture × 5-seed search & Even-D QFF-RBF validation
│   ├── exp002_bounded_openfhe/        # HE-aware bounded training & Block-SIMD BSGS prototype
│   ├── exp003_security_attacks/       # Baseline security attacks on non-DP models
│   ├── exp004_xai_faithfulness/       # Binary Coalition HSIC vs Gauss HSIC, LIME & KernelSHAP (MIMIC-IV)
│   ├── exp005_unified_dp_openfhe/     # MIMIC-IV DP-SGD (eps=5.08), Sym-QFF, IND-CPA^D & 4-Layer Audit
│   ├── exp006_server_expand_multi_m/  # 1-Ct upload, 0-depth BSGS fusion & multi-m (32 -> 512) sweep
│   ├── exp007_ecg_complete/           # Leipzig ECG complete pipeline (DP-SGD eps=5.25, Audit, Live HE)
│   ├── exp008_kaggle_cpu_benchmark/   # Kaggle 4-Core: MIMIC-IV N=5, multi-m O(1) & 131K IND-CPA^D
│   ├── exp009_kaggle_bootstrapping/   # Kaggle 4-Core: 2-Round Periodic Sparse Bootstrapping (Deep 4L)
│   ├── exp010_adult_complete/         # UCI Adult 48K complete pipeline (DP-SGD eps=3.86, Unified Audit, HE)
│   ├── exp011_heloc_complete/         # FICO HELOC complete pipeline (DP-SGD eps=5.22, Unified Audit, HE)
│   ├── exp012_kaggle_all4_n10/        # Kaggle 4-Core unified N=10 benchmarks (ECG, Adult +131K, HELOC)
│   ├── generate_master_figures.py     # Publication figure generator from frozen JSON reports
│   └── master_figures/                # Generated overview plots
├── latex_manuscript_vi/               # Springer Nature sn-jnl manuscript (30-page PDF + LaTeX + TikZ)
│   ├── main.tex                       # Overleaf-ready Vietnamese manuscript (0 errors, 0 warnings)
│   ├── main.pdf                       # Compiled 30-page manuscript PDF
│   ├── references.bib                 # 39 API/Crossref-verified references
│   ├── sn-jnl.cls / sn-mathphys-num.bst
│   └── figures/                       # Native TikZ diagrams (Fig. 1–2) & vector PDF plots (Fig. 3–7)
├── papers/
│   ├── PAPER_VAULT_INDEX.md           # Catalog of 39 verified citations & DOIs (third-party PDFs gitignored)
│   ├── references.bib                 # Synced BibTeX library
│   └── verified_metadata.json         # Crossref / NeurIPS / PMLR / USENIX verified bibliographic metadata
├── docs/knowledge_graph/              # Interactive HTML/JSON Personal Knowledge Graph for study & review
├── knowledge/                         # Technical architecture notes & cryptographic checklists
└── skill_package/                     # Reusable engineering, paper-writing & figure-auditing skills
```

---

## Reproducing Experiments

### 1. Environment Requirements
- Python 3.12 with PyTorch (`>= 2.2`), `scikit-learn`, `scipy`, `numpy`, `shap`, `lime`, `matplotlib`
- **OpenFHE v1.5.1** (`openfhe-python` compiled with OpenMP multi-threading) for live 128-bit CKKS execution
- TeX Live (`pdflatex`, `bibtex`, `babel-vietnamese`, `tikz`) or Overleaf to compile `latex_manuscript_vi/main.tex`

### 2. Data Preparation
Download the four datasets from their official portals as detailed in [`data/README.md`](data/README.md) and place them inside `data/`.

### 3. Running Pipelines
```bash
# Example: UCI Adult 48K (Train DP-SGD -> Unified Faithfulness & 4-Layer Security Audit -> Live OpenFHE)
python3 experiments/exp010_adult_complete/exp010a_train_adult.py
python3 experiments/exp010_adult_complete/exp010b_faithfulness_and_attacks.py
python3 experiments/exp010_adult_complete/exp010c_openfhe_adult.py

# Example: FICO HELOC
python3 experiments/exp011_heloc_complete/exp011a_train_heloc.py
python3 experiments/exp011_heloc_complete/exp011b_faithfulness_and_attacks.py
python3 experiments/exp011_heloc_complete/exp011c_openfhe_heloc.py

# Compile LaTeX manuscript (4-pass)
cd latex_manuscript_vi && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## License & Citation
- Code and manuscript source are provided for academic research and reproducibility.
- Raw third-party datasets retain their original licenses and data use agreements (PhysioNet MIMIC-IV DUA, MIT-BIH, UCI, FICO).
