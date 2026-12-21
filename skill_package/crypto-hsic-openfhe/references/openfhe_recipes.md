# OpenFHE v1.5.1 CKKS 128-bit Recipes & Verified Parameter Ceilings

## 1. Precompiled Wheel & Kaggle Python 3.12 Docker Pinning (CRITICAL)
- **Precompiled Wheel Kernel:** `lamhuy8904/homomorphic-cryptographic-engine-compilation`
  - Produces `openfhe-1.5.1.0-py3-none-any.whl` (6.6 MB, compiled for **Python 3.12**, Linux `x86_64`, OpenMP enabled).
- **CRITICAL KAGGLE GOTCHA:** Kaggle's latest default Docker image runs Python 3.13, which fails to load the `.cpython-312-x86_64-linux-gnu.so` binary (`ModuleNotFoundError: No module named 'openfhe.openfhe'`).
- **Mandatory Fix in `kernel-metadata.json`:** Pin the exact Python 3.12 Kaggle image:
  ```json
  "docker_image": "gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9"
  ```
- Install offline in ~3 seconds at top of Kaggle script:
  ```python
  wheels = glob.glob("/kaggle/input/**/openfhe-*.whl", recursive=True)
  subprocess.check_call([sys.executable, "-m", "pip", "install", wheels[0], "--no-deps", "-q"])
  ```

## 2. Verified `HEStd_128_classic` Parameter Ceilings (Zero Guesswork)

| Mode | `SecretKeyDist` | `ScalingMod / FirstMod` | `NumLargeDigits` | Max Depth at `RingDim=65536` | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Standard IND-CPA (Leveled Deep)** | `UNIFORM_TERNARY` | `38 / 48` | `3` | **`Depth = 30`** | Fits 1-Ct Enforced Single-Point Mask + 0-Depth Fused Expand + 2-Hidden SiLU(deg=15) + Sigmoid(deg=15) + Sym-QFF-RBF(D=4) + 1-Ct Pack + DP, up to `m = 512` (`batch = 32768`)! |
| **IND-CPA$^D$ (`NOISE_FLOODING_DECRYPT`)** | `UNIFORM_TERNARY` | `38 / 48` | `3` | **`Depth = 20`** | Requires `SetNoiseEstimate(25.0)`, `SetDesiredPrecision(15)`, `SetStatisticalSecurity(30)`, `SetNumAdversarialQueries(1)`. Above `Depth=20` jumps to `RingDim=131072` (needs 30 GB RAM on Kaggle). |
| **True CKKS Bootstrapping** | `SPARSE_TERNARY` | `46 / 54` (`diff <= 8`) | `3` | **`Depth = 26`** (`bdepth=16` + `after=10`, `level_budget=[3,3]`) | **CRITICAL:** Keep `FirstModSize - ScalingModSize <= 8` (`46/54`) to avoid OpenFHE `Degree > correctionFactor`! Fold `1/y_scale` into output layer (0 depth) so values lie in `[-1, 1]`. For `M`-periodic outputs (`ct_y`, `ct_p`), use **Periodic Sparse Bottleneck Bootstrapping**: `EvalBootstrapSetup([3,3],[0,0],M)` + `ct.SetSlots(M)` -> `EvalBootstrap` -> `ct.SetSlots(BATCH)` (5x faster, ~5e-4 RMSE across all 4096 slots!). |

## 3. Exact OpenFHE Level Consumption Rules (`FLEXIBLEAUTO`)
- `EvalChebyshevFunction` on a **fresh** ciphertext (`level=0`): `deg<=5 -> 3`, `deg<=13 -> 4`, `deg<=23 -> 5`.
- `EvalChebyshevFunction` on a **non-fresh** ciphertext (`level>=1`): adds `+1` level for affine domain mapping (`deg<=5 -> 4`, `deg<=13 -> 5`, `deg<=23 -> 6`).
- `EvalAdd(ct_a, ct_b)` needs at least 1 remaining level margin if towers differ; never let `ct` hit `level == total_depth` before final `EvalAdd`.
- **CRITICAL Multi-Context Memory Hygiene (Prevent 30 GB OOM):** OpenFHE stores eval keys in C++ global singletons. When sweeping multiple `CryptoContext` configs (e.g., multi-$m$ or `RingDim=131072`) in one Python process, ALWAYS call `cc.ClearEvalAutomorphismKeys(); ClearEvalMultKeys(); ReleaseAllContexts(); gc.collect()` after each run, and use `SetNumLargeDigits(2)` for `RingDim=131072`!

## 4. Core Block-SIMD + 0-Depth Fused Expansion + Binary-Coalition QFF-RBF Pattern
1. **Block-SIMD Packing:** Pack `N_BLK` (`64` for MIMIC $d=40$, `32` for ECG $d=20$) blocks of `m = 2^k` samples (`m in {32, 64, 128, 256, 512}`) into **1 single ciphertext** (`batch = N_BLK * m <= 32768`).
2. **1-Ciphertext Client Upload:** Client places `x_0[j]` ONLY at slot `j * m` (40 or 20 non-zero slots) -> **1 ciphertext upload (`32.5 MB`, ~1s)**.
3. **Enforced Single-Point Masking + 0-Depth Replication:**
   - Server multiplies `ct_x0` by `pt_slot0_mask` (1 at slots `j*m`, 0 elsewhere) to mathematically prevent malicious batch-stuffing.
   - Server runs `log2(m)` right-rotations (`-1, -2, ..., -m/2`) -> 0 depth!
4. **0-Depth Fused Layer-1 Coalition Expansion:**
   - Instead of computing `ct_Z = B*x_0 + (1-B)*baseline` separately (+1 depth), fold `B[s, j]` directly into Layer-1 BSGS diagonal weights `W_1[i, j] * B[s, j]` and absorb `W_1 @ ((1-B)*baseline) + b_1` into Layer-1 plaintext bias!
5. **Binary-Coalition Exact RBF Theorem + Symmetric Gauss-Hermite QFF (`even D = 4`):**
   - For binary coalition mask $b_k \in \{-1, +1\}^m$, $K_k = c_0\mathbf{1}\mathbf{1}^T + c_1 b_k b_k^T$ with $c_1 = \frac{1 - e^{-2/\sigma_z^2}}{2}$ is **EXACT** (0 approximation error on feature side!).
   - Fold $\sqrt{c_1} / (m(m-1))$ into plaintext `pt_b_norm` -> exact empirical normalized HSIC scale $[0, 1]$ at 0 depth!
   - Use **EVEN $D$** (never odd $D$, which wastes the $\omega=0$ node annihilated by $H'$) and **only $D/2$ positive Gauss-Hermite nodes with weight $\sqrt{2 w_r}$** (4x speedup, mathematically identical!).
   - Zero-depth centering on replicated `ct_fp`: `m * ct_fp` via `log2(m)` `EvalAdd` doublings minus `sum_slot0(ct_fp, m)`.
   - Dot product uses **Cipher x Plaintext** (`EvalMult(ct_vp, pt_b_norm)`) -> no relinearization!
6. **1-Ciphertext Output Packing + Calibrated Server DP:**
   - Keep slot `j*m` for HSIC scores, rotate masked `p_0` by `-1` into slot 1, add calibrated server DP noise (`sigma_p=0.05`, `sigma_hsic=3e-4` in normalized space) -> **1 downloaded ciphertext (`2.10 MB`)**!
