# Security, DP-SGD Training & Rigorous Evaluation Checklist

## 1. Anti-Leakage Data Rules (Mandatory)
- **ALWAYS `train_test_split` FIRST** (`70/15/15` stratified across >=3 seeds, e.g. `[42, 102, 202]`).
- Fit `QuantileTransformer(output_distribution='normal')` (clipped to `[-4.5, 4.5]`) and `OneHotEncoder` **STRICTLY on `X_train` only**.
- **NEVER run SMOTE before splitting** (and avoid SMOTE entirely with DP-SGD; handle class imbalance like ECG's 3% minority class via per-sample `pos_weight` in `BCEWithLogitsLoss`, which preserves strict per-sample DP accounting!).

## 2. Strictly DP-Compliant HE-Aware Bounded Training
- **NO `BatchNorm1d` with DP-SGD!** `BatchNorm` mixes batch statistics across individuals and invalidates formal $(\varepsilon, \delta)$-DP. Use pure `Linear -> SiLU -> ... -> Linear` (input is already normal-standardized).
- **Vectorized Per-Sample Clipping (`torch.func.vmap(grad)`):** Clip each individual's global L2 gradient norm to `C = 1.0`, use Poisson subsampling (`q = B / N`), inject Gaussian noise `N(0, (z*C)^2 I)`, divide by expected `B`.
- **Exact RDP Accounting:** Use Mironov (2019) Subsampled Gaussian RDP across integer orders `2..64`, convert to tight $(\varepsilon, \delta=10^{-5})$-DP. Target `z = 1.35` -> `epsilon ≈ 5.0 - 5.3`.
- **HE-Aware Pre-Activation Bound Regularization:**
  $$\mathcal{L} = \mathcal{L}_{\text{BCE}} + 0.08 \sum_{\ell} \operatorname{ReLU}(|z_\ell| - 3.5)^2 + 0.03 \operatorname{ReLU}(|y| - 5.5)^2$$
  Keeps hidden pre-activations inside `[-12, 12]` and logits inside `[-15, 15]` so Chebyshev `deg=(15, 15)` achieves `>99.6%` exact label agreement (99.98% on ECG!).

## 3. Proper XAI Attribution & Faithfulness Evaluation
- **NEVER use symmetric local Gaussian perturbation (`x_0 + N(0, 0.5)`) for baseline faithfulness HSIC** — it only measures local sensitivity, not baseline attribution!
- **ALWAYS use Binary Coalition Masks ($B \in \{0, 1\}^{m \times d}$, $B[0] = \mathbf{1}$):** $Z = B \odot x_0 + (1-B) \odot \bar{x}$, keeping demographic immutable features (`age`, `gender`, `race`) fixed at 1.
- Benchmark on `N >= 30` balanced test instances against:
  - `Exact_RBF_HSIC` ($O(m^2)$ gold standard -> report `Spearman rho`, `Kendall tau`, `Top-5 Overlap`, `Abs Scale MAE`)
  - `KernelSHAP` and `LIME` -> report `Comprehensiveness@5 (↑)`, `Sufficiency Loss@5 (↓)`, `Deletion AUROC@5 (↓)`, `Insertion AUROC@5 (↑)`
  - Multi-$m$ scaling (`m in {32, 64, 128, 256, 512}`) including **3-run Ranking Stability**.

## 4. 4-Layer Adversarial Security Audit (Mandatory Terminology & Tests)
- **NEVER misname Output DP Noise as "LWE noise"!** Clearly distinguish:
  1. **Training Privacy (DP-SGD):** Formal $(\varepsilon, \delta)$-DP against **Membership Inference Attack (MIA)** -> report MIA AUROC (ideal `≈ 0.50`) vs `ExactGrad XAI`.
  2. **Input Cryptographic Privacy (IND-CPA 128-bit):** `HEStd_128_classic` -> `0.0%` leakage at Server. Also audit **Attribute Inversion** on returned XAI outputs vs Plaintext Server hidden layers.
  3. **CKKS Decryption-Oracle Key-Recovery Defense (IND-CPA$^D$, Li–Micciancio 2021):** Verify live with OpenFHE `NOISE_FLOODING_DECRYPT`.
  4. **Model IP Defense (Model Extraction):** Server-side deletion of $m-1$ coalition predictions + Enforced Single-Point Masking + Oblivious Server-side $B$ + Calibrated Normalized Server DP Noise -> compare Surrogate Agreement & AUROC at `Q = 50, 150, 300` against unprotected $m$-leaked API and SignedGrad API.
