---
name: crypto-hsic-openfhe
description: End-to-end engineering, cryptography, DP-SGD training, and Kaggle/local benchmarking workflow for Privacy-Preserving Explainable AI (Crypto-HSIC v2) using OpenFHE v1.5.1 (128-bit CKKS, IND-CPA^D Noise Flooding, Periodic Sparse Bootstrapping, Block-SIMD BSGS, 1-Ciphertext Upload + 0-Depth Fused Coalition Expansion, Binary-Coalition Sym-QFF-RBF HSIC, and 4-Layer Security Audits). Use whenever building, debugging, extending, or benchmarking encrypted neural-network inference + HSIC attribution on tabular/clinical datasets (e.g., MIMIC-IV, ECG) with OpenFHE or Kaggle.
---

# Crypto-HSIC v2 on OpenFHE v1.5.1 (PP-XAI Workflow)

Use this skill whenever designing, implementing, auditing, or benchmarking **Privacy-Preserving Neural Network Inference + HSIC Explainability** under **128-bit CKKS Homomorphic Encryption (OpenFHE v1.5.1)** with **Differential Privacy (DP-SGD + Calibrated Output DP)** and **4-Layer Adversarial Security Evaluation**.

Before writing code or choosing cryptographic parameters, consult the two bundled reference guides:
- [references/openfhe_recipes.md](references/openfhe_recipes.md) — Exact OpenFHE v1.5.1 `HEStd_128_classic` parameter ceilings, Kaggle Python 3.12 Docker pinning, Bootstrapping headroom rules, multi-context RAM cleanup, and Block-SIMD / 0-Depth Fused Layer-1 / Sym-QFF-RBF patterns.
- [references/security_and_dp_checklist.md](references/security_and_dp_checklist.md) — Leak-free splitting rules, Strictly No-BatchNorm DP-SGD (`torch.func.vmap`, Mironov 2019 RDP), HE-aware bound regularization, Binary Coalition Faithfulness vs SHAP/LIME, and 4-layer attack audits.

---

## Standard 6-Stage Execution Pipeline

### Stage 1 — Leak-Free Data & Strictly DP-Compliant Bounded Training
1. **Split FIRST (`70/15/15` stratified, >=3 seeds).** Fit `QuantileTransformer(output_distribution='normal')` (clipped to `[-4.5, 4.5]`) and `OneHotEncoder` strictly on `X_train`. Never apply SMOTE before splitting (and avoid SMOTE entirely with DP-SGD; use per-sample `pos_weight` in `BCEWithLogitsLoss` for imbalanced clinical data such as ECG).
2. **NO `BatchNorm1d` with DP-SGD.** Use pure `Linear -> SiLU -> ... -> Linear` with vectorized per-sample gradient clipping (`torch.func.vmap(grad)`, `C=1.0`), Poisson subsampling (`q = B / N`), Gaussian noise `z=1.35`, and exact Mironov (2019) RDP accounting (`epsilon ≈ 5.0–5.3, delta=1e-5`).
3. **HE-Aware Pre-Activation Bound Regularization:** Add `0.08 * relu(|pre| - 3.5)^2 + 0.03 * relu(|logit| - 5.5)^2` so hidden pre-activations stay inside `[-12, 12]` and logits inside `[-15, 15]`, ensuring Chebyshev `deg=(15, 15)` achieves `>= 99.6%` exact label agreement.

### Stage 2 — Binary Coalition Mask HSIC & Faithfulness Verification (Plaintext + Multi-$m$)
1. **Replace local Gaussian perturbation with Binary Coalition Masks** ($B \in \{0, 1\}^{m \times d}, B[0] = \mathbf{1}$): $Z = B \odot x_0 + (1 - B) \odot \bar{x}$, fixing demographic immutable attributes (`age`, `gender`, `race`) to `1`.
2. **Apply Binary-Mask Exact RBF Theorem + Even-$D$ Symmetric Gauss–Hermite QFF ($D=4$):**
   - Feature kernel $K_k = c_0\mathbf{1}\mathbf{1}^T + c_1 b_k b_k^T$ ($c_1 = \frac{1-e^{-2/\sigma_z^2}}{2}$) is **exact** on $b_k = 2 B_{\cdot, k} - 1 \in \{-1, +1\}^m$.
   - Output kernel $L_p$ uses **even $D=4$** with only $D/2 = 2$ positive Gauss–Hermite nodes and weights $\sqrt{2 w_r}$ (4x speedup; never use odd $D$, which wastes the $\omega=0$ node annihilated by centering $H'$).
   - Fold $\sqrt{c_1} / (m(m-1))$ into plaintext `pt_b_norm` so output HSIC scores are on the exact normalized empirical scale $[0, 1]$ at 0 depth.
3. Benchmark across `m in {32, 64, 128, 256, 512}` against `Exact_RBF_HSIC`, `KernelSHAP`, and `LIME` (`Comprehensiveness@5`, `Sufficiency@5`, `DelAUC@5`, `InsAUC@5`, and 3-run Ranking Stability).

### Stage 3 — 1-Ciphertext Protocol & Live 128-bit OpenFHE Execution
Choose the exact verified OpenFHE v1.5.1 mode from [references/openfhe_recipes.md](references/openfhe_recipes.md):
- **Mode A — Standard Leveled 128-bit (`HEStd_128_classic`, `RingDim=65536`, `Depth=30`, `Scale/First=38/48`, `NumLargeDigits=3`):**
  - Client uploads **1 ciphertext** (`32.5 MB`, ~1s) with `x_0[j]` placed ONLY at slot `j * m`.
  - Server applies **Enforced Single-Point Masking** (`ct_x0 * pt_slot0_mask`) + `log2(m)` 0-depth rotations + **0-Depth Fused Layer-1 Coalition Expansion** (folding `W_1 * B` into BSGS diagonals and `W_1((1-B)*baseline) + b_1` into Layer-1 bias).
  - Supports **ALL $m \in \{32, 64, 128, 256, 512\}$** in 1 ciphertext (`batch = N_BLK * m <= 32768`, `N_BLK=64` for MIMIC, `32` for ECG) with **$O(1)$ neural-network latency** (`45.0s` NN+Sigmoid flat across all 5 scales on 4-core Kaggle CPU; total `56.98s -> 61.64s`, only `+4.66s` / `+8.2%` for a 16x larger coalition, reaching `Spearman = 0.9905` at `m=512`!).
  - Server masks away the $m-1$ coalition predictions, packs `p_0` into slot `1` + HSIC into slots `j*m`, adds **calibrated normalized server DP noise** (`sigma_p=0.05`, `sigma_hsic=3e-4`), and returns **1 ciphertext** (`2.10 MB`).
- **Mode B — TRUE IND-CPA$^D$ (`NOISE_FLOODING_DECRYPT`, Li–Micciancio 2021):**
  - Set `SetNoiseEstimate(25.0)`, `SetDesiredPrecision(15)`, `SetStatisticalSecurity(30)`, `SetNumAdversarialQueries(1)`.
  - Fast compact mode: `Depth=20, RingDim=65536` (~33s total on 2 cores, Linear HSIC on `p`, `Rho = 0.953–0.977`).
  - Full Sym-QFF-RBF(`D=4`) mode: `Depth=30, RingDim=131072, NumLargeDigits=2` (verified on Kaggle 4-core / 30 GB RAM: `148.19s`, `Up=65.0 MB`, `Down=4.2 MB`, `Spearman = 0.9850`, `DP Spearman = 0.9209`, zero fidelity loss!).
- **Mode C — TRUE Multi-Round CKKS Bootstrapping (Deep >=4-Hidden-Layer Networks):**
  - `SPARSE_TERNARY`, `level_budget=[3,3]`, `Scale/First=46/54` (**mandatory `First - Scale <= 8`** to avoid OpenFHE `Degree > correctionFactor`), `total_depth = 26` (`bdepth=16 + after=10`), `RingDim=65536`.
  - Fold `1 / y_scale` into the output linear layer (0 extra depth) so logits lie in `[-1, 1]`.
  - Use **Periodic Sparse Bottleneck Bootstrapping (`boot_slots = M = 64`)**: because `ct_y` and `ct_p` are exact `M`-periodic across all `N_BLK` blocks, call `ct.SetSlots(M)` -> `cc.EvalBootstrap(ct)` -> `ct.SetSlots(BATCH)` (~20s/bootstrap on 4-core CPU, `RMSE ~ 5e-4`, `Spearman = 0.9859`, `Top-5 = 100%` after 2 bootstraps executing ~38 virtual levels!).

### Stage 4 — 4-Layer Adversarial Security Audit
Always run and report all 4 independent layers (never confuse Output DP noise with LWE noise):
1. **MIA (Membership Inference):** Attack DP-SGD model vs `ExactGrad XAI` -> target `MIA AUROC ≈ 0.50`.
2. **Attribute Inversion:** Compare Plaintext Server hidden-layer leakage (up to `70.7%` age / `65.4%` gender on ECG!) vs `0.0%` encrypted Server + returned masked HSIC leakage.
3. **IND-CPA$^D$ Key-Recovery Defense:** Verify live `NOISE_FLOODING_DECRYPT` execution.
4. **Model Extraction (`Q = 50, 150, 300`):** Verify Surrogate AUROC & Agreement drop from unprotected $m$-leaked API (`~0.96–0.99`) down to Enforced-Single-Point + Masked + Calibrated DP (`~0.71–0.83`).

### Stage 5 — Kaggle Remote Execution & Memory Hygiene
- Pin `"docker_image": "gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9"` in `kernel-metadata.json` to match the precompiled Python 3.12 wheel from `lamhuy8904/homomorphic-cryptographic-engine-compilation`.
- Match `title` cleanly to the `id` slug to prevent Kaggle `400 Bad Request`.
- When sweeping multiple `CryptoContext` configs in one script, **always** free OpenFHE's C++ global key caches between configs:
  ```python
  cc.ClearEvalAutomorphismKeys()
  ClearEvalMultKeys()
  ReleaseAllContexts()
  gc.collect()
  ```

### Stage 6 — Reporting & Reproducibility
- Archive every experiment's JSON telemetry, PNG plots, and Kaggle logs cleanly under `experiments/expNNN_<name>/`.
- Report `mean ± std` across seeds/patients, exact `RingDim`, `Depth`, `Final Level`, `Upload/Download MB`, `Clean & DP Spearman`, `Top-5 Overlap`, `Abs Scale MAE`, and formal `(\varepsilon, \delta)` privacy guarantees.
