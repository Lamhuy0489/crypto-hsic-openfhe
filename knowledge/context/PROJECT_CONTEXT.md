# Project Context: Crypto-HSIC v2 on OpenFHE v1.5.1 (Full-Network PP-XAI)

*Cập nhật lần cuối: 2026-12-07*

## 1. Mục tiêu & Thành tựu Đã Hoàn Thành
Nâng cấp toàn diện **Crypto-HSIC** từ bản thử nghiệm cũ trên TenSEAL (mạng $x^2$ nông, chỉ Linear HSIC, lỗi data leakage SMOTE & sai thang DP) sang **Crypto-HSIC v2 trên OpenFHE v1.5.1** chuẩn mật mã học thuật trên cả 2 bộ dữ liệu lâm sàng (**MIMIC-IV** và **Leipzig Heart Center ECG**):

- **Mật mã chuẩn 128-bit (`HEStd_128_classic`):** Vận hành thực tế toàn chuỗi (NN + Sigmoid + Universal RBF HSIC + Output Packing + DP) ở `RingDim = 65536`, cộng thêm chế độ **TRUE IND-CPA$^D$ (`NOISE_FLOODING_DECRYPT`)** chống tấn công Li–Micciancio (2021) ở cả `RingDim = 65536` (`Depth=20`) và `RingDim = 131072` (`Depth=30`, Kaggle 30 GB RAM).
- **TRUE Multi-Round CKKS Bootstrapping (EXP-009):** Kiểm chứng trực tiếp **2 vòng Periodic Sparse Bottleneck Bootstrapping** (`slots=64`, `Scale/First=46/54`, `SPARSE_TERNARY`, `RingDim=65536`, `physical_depth=26`) thực thi **~38 virtual multiplicative levels** cho mạng sâu 4 tầng ẩn DP-SGD + Sigmoid + Sym-QFF-RBF(D=4) với `Top-5 = 100%`, `Spearman = 0.9859`, `20.3s/bootstrap` trên Kaggle CPU.
- **Đột phá XAI & Kiến trúc SIMD:**
  - **Binary Coalition Mask HSIC** + **Binary-Mask Exact RBF Theorem** + **Even-$D$ Symmetric Gauss–Hermite QFF** ($D=4$, chỉ cần $D/2=2$ nút dương).
  - **1-Ciphertext Client Upload (`32.5 MB`, ~1s) + Enforced Single-Point Masking + 0-Depth Fused Layer-1 Coalition Expansion -> 1-Ciphertext Download (`2.10 MB`)**, hỗ trợ mở rộng **Multi-$m \in \{32, 64, 128, 256, 512\}$** trong duy nhất 1 ciphertext (100% SIMD utilization tại $m=512$).
- **Bảo mật 4 lớp thực chứng:** Strictly No-BatchNorm DP-SGD ($\varepsilon \approx 5.08$ MIMIC / $5.25$ ECG, $\delta=10^{-5}$, `MIA AUROC ≈ 0.47–0.49`), IND-CPA 128-bit (`Attribute Inversion = 0.0%` so với `70.7%` age / `65.4%` gender trên plaintext server ECG), IND-CPA$^D$ Noise Flooding, và Model Extraction Defense (Server xóa $m-1$ bản sao + Enforced Single-Point Masking + Calibrated Normalized DP).

## 2. Hạ tầng & Tài nguyên
### Local VM (`/home/antigravity/hsic-he-research/`)
- **Python Env:** `.venv` (Python 3.12.16, 2 CPU cores, 7.8 GB RAM), `openfhe==1.5.1.0`, `tenseal==0.3.18`, `torch==2.15.0+cpu`, `shap`, `lime`, `kaggle==2.2.5`.
- **Datasets (Leak-Free Staged):**
  - `data/mimic_icu_mortality_cfe_12671.csv` (12,671 dòng × 38 cột -> 40 đặc trưng sau OHE, 41.95% positive).
  - `data/extracted_ecg_features_optimized_20.csv` (21,460 nhịp × 21 cột -> 20 đặc trưng, 3.00% positive).

### Kaggle Resources (`lamhuy8904`, 4-Core CPU, 30 GB RAM)
- **Precompiled OpenFHE Wheels:** `lamhuy8904/homomorphic-cryptographic-engine-compilation` (Python 3.12 wheel; yêu cầu pin `docker_image: gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9`).
- **Datasets:** `lamhuy8904/mimic-full`, `lamhuy8904/heart-ecg`.
- **Completed / Active Benchmark Kernels:**
  - `lamhuy8904/crypto-hsic-v2-kaggle-benchmark` (EXP-008: Multi-patient $N=10$, Multi-$m$ sweep `32..512`, và `RingDim=131072` IND-CPA$^D$).
  - `lamhuy8904/crypto-hsic-v2-openfhe-bootstrapping` (EXP-009: `COMPLETE` — 2-Round Periodic Sparse Bootstrapping cho mạng 4 tầng ẩn DP-SGD, `Spearman=0.9859`, `Top-5=100%`, `102.77s`).

### Google Drive (`HSIC/`, Folder ID: `1dYc0rP3hUnPC7IrTdISO_NT3UGqYtZBi`)
- Read-only archive nguồn gốc (`heart + HSIC.zip`, `kaggle.json`, `kaggle-shell-mcp/`).

## 3. Thư mục Thực nghiệm & Deliverables
- `experiments/exp001_mimic_arch_search/` — Architecture search (5 kiến trúc × 5 seeds) & QFF-RBF parity analysis.
- `experiments/exp002_bounded_openfhe/` — HE-Aware Bounded Training & Block-SIMD BSGS OpenFHE verification.
- `experiments/exp003_security_attacks/` — Baseline 3-attack audit trên mô hình Non-DP.
- `experiments/exp004_xai_faithfulness/` — Binary Coalition Mask HSIC vs SHAP & LIME (MIMIC-IV).
- `experiments/exp005_unified_dp_openfhe/` — DP-SGD ($\varepsilon=5.08$), Coalition QFF OpenFHE, Live IND-CPA$^D$, và Re-Audit 3 tấn công.
- `experiments/exp006_server_expand_multi_m/` — Multi-$m$ (`32..512`) & Live 1-Ct Upload / Server Expansion OpenFHE.
- `experiments/exp007_ecg_complete/` — Full pipeline trên Leipzig ECG (DP-SGD $\varepsilon=5.25$, Faithfulness, Multi-$m$, 3-Attack Audit, Live OpenFHE `N_BLK=32`).
- `experiments/exp008_kaggle_cpu_benchmark/` — Kaggle 4-Core Multi-Patient ($N=10$), Multi-$m$ Sweep & `RingDim=131072` IND-CPA$^D$.
- `experiments/exp009_kaggle_bootstrapping/` — Kaggle 4-Core True 2-Round OpenFHE Bootstrapping (Deep 4-Hidden-Layer DP-SGD).
- `experiments/exp010_adult_complete/` — Trọn bộ UCI Adult 48K (DP-SGD $\varepsilon=3.86$, Faithfulness, Audit & Live OpenFHE).
- `experiments/exp011_heloc_complete/` — Trọn bộ FICO HELOC 10K (DP-SGD $\varepsilon=5.22$, Faithfulness, Audit & Live OpenFHE).
- `experiments/exp012_kaggle_all4_n10/` — Kaggle 4-Core Live OpenFHE `N=10` đồng nhất cho ECG, Adult (`+RingDim=131072`) & HELOC.
- `experiments/master_figures/` — Biểu đồ tổng hợp 4 bộ dữ liệu (`master_4dataset_overview.png`...).
- `skill_package/crypto-hsic-openfhe/` — Reusable Agent Skill lưu vào tài khoản người dùng.
- `docs/knowledge_graph/` — Personal Living Knowledge Graph (`graph.json`, `KNOWLEDGE_GRAPH.md`, `QA_LOG.md`).

## 4. Learner Profile & Living Knowledge Graph Protocol
- **Nền tảng người học (Tier 0 Anchors):** Quen thuộc MLP/PyTorch, SHAP/LIME, trực giác HSIC, khái niệm tổng quan CKKS & DP.
- **Phong cách giảng dạy & ôn tập:** Mọi câu hỏi về khái niệm trong đồ thị đều trả lời theo 3 lớp: *(1) Neo từ nền tảng đã biết → (2) Trực giác + Công thức dễ đọc → (3) Số liệu thực chứng trong 4 bộ dữ liệu của dự án*.
- **Cập nhật sống:** Sau mỗi câu hỏi mới, ghi thêm mục `Q006+` vào `docs/knowledge_graph/QA_LOG.md` và cập nhật `qa_refs` / trạng thái `mastered` trong `docs/knowledge_graph/graph.json`.

