# Crypto-HSIC: Encrypted Feature Attribution for Tabular Neural Networks Trained with DP-SGD

End-to-end **Privacy-Preserving Explainable AI (PP-XAI)** framework that executes both neural-network inference and nonlinear **Hilbert–Schmidt Independence Criterion (HSIC)** feature attribution directly on **128-bit CKKS ciphertexts** using **OpenFHE** (`v1.5.1` benchmarked; compatible with `v1.5.1` and `v1.6.x` via `pip install openfhe`), paired with strictly no-BatchNorm **DP-SGD** training and **binarized scrambled Sobol** coalition masks.

Evaluated across four tabular/clinical benchmarks: **MIMIC-IV v2.2** (ICU mortality, $39{,}521$ unique patients, $d{=}42$), **Leipzig Heart Center ECG-Database v1.0.0** ($113{,}846$ beats across $39$ patients, patient-grouped splits, $d{=}18$), **UCI Adult** ($45{,}222$ rows, $d{=}41$), and **FICO HELOC** ($9{,}871$ rows, $d{=}23$).

---

## Key Technical Components

1. **CKKS-Native Rank-1 Binary HSIC with Plaintext Centering ($4\log_2 m$ Rotations):** Proves that binary coalition masks $S \in \{0,1\}^{m \times d}$ reduce the feature RBF Gram matrix to an exact rank-1 centered outer product (zero feature-kernel approximation error), pairs symmetric even-order Gauss–Hermite Quadrature Fourier Features ($D{=}4$, $2$ positive nodes) with pre-centered plaintext mask columns $\bar{s}_k = Hs_k$ to cut HSIC scoring rotations in half from $8\log_2 m$ to $4\log_2 m$ ($36$ rotations at $m{=}512$, total depth $29/30$).
2. **Zero-Extra-Depth Layer-1 BSGS Mask Fusion:** Packs a single encrypted record $x_0$ per query, replicates it to $m \in \{64, \dots, 512\}$ parallel coalitions via $\log_2 m$ rotate-and-add steps, and fuses the coalition masks $S$ and baseline offsets $x_{\text{base}}$ directly into the offline Halevi–Shoup BSGS plaintext diagonals of Layer 1 — saving $1$ multiplicative level ($30 \to 29$), $0.22\text{ GB}$ isolated peak RAM, and $0.11\text{ GB}$ evaluation keys.
3. **Binarized Scrambled Sobol Variance-Reduction Masks:** Generates $m = 2^r$ scrambled Sobol points binarized at $0.5$ with $s^{(0)}{=}\mathbf{1}, s^{(1)}{=}\mathbf{0}$, preserving exact marginal balance $\|\bar{s}_k\|_1 = m/2$ and zero column collisions for all $m \ge 128$ ($d \le 42$). Across all four datasets ($m{=}512$), pure Sobol raises pairwise rank stability $\rho$ from **$0.633 \to 0.934$** and fidelity against a $2^{15}$-sample reference from **$0.732 \to 0.909$** at zero encrypted overhead.
4. **Analytical Error Bound, Rank-Preservation Condition & Direct `KernelSHAP-CKKS` Baseline:** Establishes a four-component error bound ($E_{\text{quad}}, E_{\text{act}}, E_{\text{trig}}, E_{\text{CKKS}}$) and sufficient rank-preservation condition $h_k - h_l > 2E$, alongside a same-circuit **`KernelSHAP-CKKS`** baseline ($L{=}24/30$) quantifying the exact speed-vs-assumptions trade-off.
5. **No-BatchNorm DP-SGD & Explicit Security Scope:** Vectorized per-sample DP-SGD (`torch.func.vmap`, Poisson subsampling, Mironov RDP + Balle conversion at $\delta{=}10^{-5}$) with soft activation bounding $\mathcal{R}_{\text{bound}}$, optional OpenFHE `NOISE_FLOODING_DECRYPT` parameter-cost benchmark (`Flood`, $N{=}2^{17}$; see caveat below regarding OpenFHE v1.5.1), and 2-round periodic slot-level bootstrapping (`Deep`, 4 hidden layers, `SPARSE_ENCAPSULATED`).

---

## Summary of Final Audited Results (Pure Sobol, $m{=}512$, OpenFHE v1.5.1, 4-Core Xeon 2.20 GHz)

### 1. Predictive Utility, Plaintext Faithfulness & Stability (4 Datasets)

| Dataset | $d$ ($N_{\text{blk}}$) | DP-SGD $\varepsilon$ (RDP / Balle) | DP-SGD AUROC (Cheb. Match) | Comp@5 ($\uparrow$): HSIC / KS / BL / G-LIME | Suff@5 ($\downarrow$): HSIC / KS / BL / G-LIME | Stability $\rho$ (Bern $\to$ Sobol) | Ref. $\rho_{\text{ref}}$ ($m_{\text{ref}}{=}2^{15}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MIMIC-IV v2.2** | $42$ ($64$) | $3.88 / 3.40$ | $0.8144$ ($99.97\%$) | **0.0448** / 0.0439 / 0.0446 / 0.0374 | **0.0333** / 0.0355 / 0.0337 / 0.0437 | $0.646 \to \mathbf{0.955}$ | $0.960$ (Top-5 $94.4\%$) |
| **Leipzig ECG** (5-fold CV) | $18$ ($32$) | $2.13 / 1.79$* | $0.8668$ ($98.85\%$) | **0.3351** / 0.3246 / 0.3307 / 0.2723 | $0.0908$ / **0.0901** / $0.0910$ / $0.1522$ | $0.713 \to \mathbf{0.963}$ | $0.952$ (Top-5 $94.5\%$) |
| **UCI Adult** | $41$ ($64$) | $3.86 / 3.38$ | $0.8936$ ($99.91\%$) | **0.2175** / 0.2162 / 0.2174 / 0.1894 | **0.0528** / 0.0577 / 0.0533 / 0.1144 | $0.452 \to \mathbf{0.864}$ | $0.776$ (Top-5 $97.1\%$) |
| **FICO HELOC** | $23$ ($32$) | $5.22 / 4.61$ | $0.8028$ ($99.77\%$) | **0.3166** / 0.2954 / 0.3020 / 0.2390 | $0.0676$ / **0.0660** / $0.0676$ / $0.0959$ | $0.722 \to \mathbf{0.955}$ | $0.947$ (Top-5 $93.4\%$) |

*\*ECG holdout $27/6/6$ used for live encrypted models achieves $\varepsilon = 1.96/1.64$ (beat-level DP), AUROC $= 0.9574$ (match $99.76\%$). Plaintext faithfulness averaged over $5$ mask seeds ($n{=}500$; ECG $n{=}39$ patients / $585$ beats). BL = Binary-Mask LIME (Sobol), KS = linear KernelSHAP (no $L_1$ Lasso), G-LIME = Gaussian LIME. Paired 95\% CIs for Suff@5 difference between Crypto-HSIC and KernelSHAP fall within $\pm 0.005$ on MIMIC-IV, ECG, and HELOC, and within $\pm 0.010$ on UCI Adult (both $t$-TOST and Wilcoxon-TOST $< 5.4 \times 10^{-5}$ at $\Delta_{\text{eq}} = 0.010$ across all 4 datasets).*

### 2. Live 128-bit CKKS Encrypted Benchmarks (OpenFHE v1.5.1, Stratified 5-Quintile Queries)

| Configuration | Dataset | $n$ | Latency Mean $\pm$ SD (Med / P95) | Peak RAM (GB) | Ciphertext $\rho$ (Med) | Ciphertext Top-5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Base`** ($N{=}2^{16}, L{=}30$) | MIMIC-IV | $50$ | $61.56 \pm 0.99\text{ s}$ ($61.47 / 63.22$) | $7.28$ | $.976 \pm .014$ ($.981$) | $94.4\%$ |
| **`Base`** ($N{=}2^{16}, L{=}30$) | Leipzig ECG | $50$ | $48.28 \pm 0.62\text{ s}$ ($48.28 / 49.23$) | $5.57$ | $.985 \pm .010$ ($.986$) | $96.8\%$ |
| **`Base`** ($N{=}2^{16}, L{=}30$) | UCI Adult | $50$ | $61.11 \pm 0.51\text{ s}$ ($61.08 / 62.05$) | $7.29$ | $.925 \pm .127$ ($.993$) | $96.8\%$ |
| **`Base`** ($N{=}2^{16}, L{=}30$) | FICO HELOC | $50$ | $48.52 \pm 0.77\text{ s}$ ($48.35 / 49.89$) | $5.57$ | $.998 \pm .003$ ($.999$) | **$99.6\%$** |
| **`Flood`**\* ($N{=}2^{17}$, cost benchmark) | MIMIC-IV | $20$ | $127.39 \pm 0.86\text{ s}$ ($127.52 / 128.22$) | $15.05$ | $.982 \pm .008$ ($.983$) | $95.0\%$ |
| **`Flood`**\* ($N{=}2^{17}$, cost benchmark) | UCI Adult | $20$ | $127.72 \pm 0.83\text{ s}$ ($127.88 / 128.74$) | $15.04$ | $.989 \pm .018$ ($.996$) | **$99.0\%$** |
| **`Deep`** (4L, 2x Bootstrap) | MIMIC-IV | $20$ | $112.33 \pm 0.81\text{ s}$ ($112.38 / 113.41$) | $13.19$ | $.753 \pm .231$ ($.834$) | $82.0\%$ |
| **`KernelSHAP-CKKS`** ($L{=}24$, same circuit) | All 4 datasets | $20$/ds | $28.64$–$38.93\text{ s}$ (**$1.54\times$–$1.64\times$ faster**) | $4.46$–$5.85$ | $.969$–$.996$ ($.978$–$.997$) | $92.0\%$–$97.0\%$ |

*\*`Flood` (and `Lite`) benchmarks measure computational overhead of `NOISE_FLOODING_DECRYPT` parameters on OpenFHE v1.5.1. Because OpenFHE v1.5.1 has a pending-rescaling bug when decrypting ciphertexts with `noiseScaleDeg=2` (fixed in OpenFHE v1.6.1.1+), `Flood` results do **not** claim key-recovery protection on v1.5.1 and decrypted outputs must remain client-only.*

---

## Quickstart (Out-of-the-Box Verification — No Private Data Needed)

The repository includes a self-contained Python package [`src/crypto_hsic/`](src/crypto_hsic/) and a one-command verification script [`scripts/reproduce_demo.py`](scripts/reproduce_demo.py) that validates all algebraic theorems, pure-Sobol masks, XOR vs. AND nonlinear sensitivity, end-to-end DP-SGD training, and (if `openfhe` is installed) live 128-bit CKKS execution of both **Crypto-HSIC** ($L{=}30$) and **`KernelSHAP-CKKS`** ($L{=}24$) on scikit-learn Breast Cancer:

```bash
# 1. Install core dependencies
pip install -r requirements.txt

# 2. (Optional, for live 128-bit CKKS execution) Install OpenFHE Python wheel (v1.5.1 or v1.6.x)
pip install openfhe

# 3. Run the 5-part end-to-end verification demo
python3 scripts/reproduce_demo.py
```

Expected output (with `openfhe` installed):
- `[1/5]` Lemma 1 exact rank-1 binary RBF check (`max |K_exact - K_rank1| < 1e-15`) & pure Sobol exact marginal balance (`0.0`).
- `[2/5]` Theorem 1 analytical quadrature error bound (`|h_k - h_hat_k| <= bound`) verified.
- `[3/5]` Marginal HSIC diagnostic: symmetric XOR `[0.0, 0.0]` vs. asymmetric AND `[>0, >0]`.
- `[4/5]` No-BatchNorm DP-SGD (`torch.func.vmap`) + Chebyshev degree-15 match check on Breast Cancer ($\varepsilon_{\text{RDP}} = 4.00$ / Balle $3.52$).
- `[5/5]` Live 128-bit OpenFHE CKKS comparison: `Crypto-HSIC (L=30)` ($\rho > 0.99$) vs. `KernelSHAP-CKKS (L=24)` ($\rho > 0.99$).

---

## Repository Structure

```text
hsic-he-research/
├── README.md                          # Project overview, final audited metrics & quickstart
├── requirements.txt                   # Core Python dependencies (PyTorch, SciPy, scikit-learn, OpenFHE note)
├── src/crypto_hsic/                   # Clean reusable library package
│   ├── __init__.py
│   ├── masks.py                       # Binarized scrambled Sobol masks & collision/balance audits
│   ├── hsic.py                        # Exact rank-1 binary HSIC, Sym-QFF (D=4), Theorem 1 bound, KS matrix
│   ├── dp_training.py                 # Strictly no-BatchNorm DP-SGD (vmap) + Mironov RDP / Balle accounting
│   └── openfhe_engine.py              # OpenFHE v1.5.1 / v1.6.x 128-bit CKKS engine (Crypto-HSIC & KS-CKKS)
├── scripts/
│   └── reproduce_demo.py              # One-command 5-part verification demo (no private data required)
├── data/
│   └── README.md                      # Official download links & PhysioNet DUA instructions (CSVs gitignored)
├── experiments/
│   ├── exp016_round2_clean_datasets/  # Clean MIMIC-IV v2.2 & Leipzig ECG v1.0.0 extraction & DP training
│   ├── exp017_round3_audits/          # ECG 5-fold patient-grouped CV, N-Prex, & multi-attack security audits
│   ├── exp018_round5_kernelshap_audit/# Linear KernelSHAP plaintext & CKKS prototype
│   ├── exp019_major_revision/         # Major revision benchmarks (7-method XAI, ε-sweep, E2E DP, OpenFHE)
│   └── exp020_final_audit/            # Final pure-Sobol plaintext audits (020a–020d) & OpenFHE K1a/K1b/K2a/K2b
├── latex_manuscript_vi/               # Springer Nature sn-jnl manuscript (Overleaf-ready pdfLaTeX)
│   ├── main.tex                       # Source manuscript (0 errors, 0 warnings, 0 Overfull \hbox)
│   ├── main.pdf                       # Compiled manuscript PDF
│   ├── references.bib                 # 53 verified references (53/53 cited)
│   ├── sn-jnl.cls / sn-mathphys-num.bst
│   └── figures/                       # Native TikZ diagrams & vector PDF plots
└── papers/
    ├── PAPER_VAULT_INDEX.md           # Catalog of verified citations & DOIs (third-party PDFs gitignored)
    ├── references.bib                 # Synced BibTeX library
    └── verified_metadata.json         # Crossref / NeurIPS / PMLR / USENIX verified bibliographic metadata
```

---

## Reproducing Full Paper Experiments & Manuscript

1. **Datasets:** Follow [`data/README.md`](data/README.md) to obtain **MIMIC-IV v2.2** (PhysioNet DUA 1.5.0), **Leipzig Heart Center ECG-Database v1.0.0** (PhysioNet), **UCI Adult**, and **FICO HELOC**. Raw CSVs and `.npz` bundles are strictly excluded via `.gitignore` to comply with PhysioNet DUA requirements.
2. **Final Pure-Sobol Audits (`experiments/exp020_final_audit/`):**
   - `exp020a_b1_sobol_fair_comparison.py`: Mask sampling stability & $m_{\text{ref}}{=}2^{15}$ fidelity (Table 11, Fig. 3).
   - `exp020b_b2_multiseed_fair_xai_roar.py`: 5-seed 7-method fair XAI, paired CIs, Wilcoxon-TOST, and Global ROAR (Tables 8–10).
   - `exp020c_b3_a2_a7_rbound_selfcal_and_audits.py`: Theorem 1/Prop. 1 error decomposition & self-calibrated $\mathcal{R}_{\text{bound}}$ ablation (Tables 3, 18).
   - `exp020d_sobol_eps_sweep_and_e2e.py`: $\varepsilon \in \{0.5, 1, 2, 4, 8\}$ sweep & raw-CSV E2E DP pipeline (Tables 13–14, Fig. 6).
   - `kaggle_k1a_mc2_baselines/`, `kaggle_k1b_ablation_scale/`, `kaggle_k2a_base50/`, `kaggle_k2b_flood_deep/`: Live 128-bit OpenFHE v1.5.1 encrypted benchmarks (Tables 12, 19, 20, A3; Figs. 4–5).
3. **Compile Manuscript (4-pass `pdflatex`):**
   ```bash
   pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
   ```
   (Run inside `latex_manuscript_vi/` or upload directly to Overleaf with `pdfLaTeX`.)

---

## Data Governance & License
- All code and manuscript sources are released for academic research and reproducibility.
- No patient records or credentialed raw datasets are stored in this repository. Use of **MIMIC-IV v2.2** requires signing the PhysioNet Credentialed Health Data Use Agreement 1.5.0.
