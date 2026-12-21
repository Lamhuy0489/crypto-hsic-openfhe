# Danh Sách Các Lỗ Hổng & Điểm Yếu Từ Phiên Bản Cũ Cần Khắc Phục

Tài liệu kiểm toán (Audit) các điểm chưa chuẩn trong mã nguồn cũ (`legacy_archive/`) để đảm bảo phiên bản nghiên cứu mới với **OpenFHE** không lặp lại bất kỳ lỗi nào.

## 1. Lỗi SIMD Slot Pollution trong phép Centering `enc_y.sum()`
- **Vị trí cũ:** `legacy_archive/benchmark_centering.py`, `legacy_archive/hert + hsic/explore_lwe_scales.py`.
- **Vấn đề:** Sau các lớp Linear cộng bias (`enc_val += b`), các slot từ $m$ đến $N/2 - 1$ chứa giá trị bias khác 0. Gọi `enc_y.sum()` trên TenSEAL cộng toàn bộ vector (hoặc toàn bộ slot) làm sai lệch tổng trung bình $\sum_{i=0}^{m-1} y_i$.
- **Cách sửa chuẩn trong OpenFHE:**
  - Chọn $m = 2^k$ (ví dụ $m = 64, 128, 256, 512$) và cấu hình `SetBatchSize(m)`.
  - Nếu $m$ không phải lũy thừa của 2, bắt buộc nhân plaintext mask `[1]*m + [0]*(B-m)` trước `EvalSum`.
  - Luôn viết unit-test đối chiếu `Decrypt(enc_v)[:m]` với `H' @ y_plain` với sai số `< 1e-4`.

## 2. Nhầm lẫn thuật ngữ "LWE Noise" vs "DP / Output Perturbation"
- **Vị trí cũ:** `Crypto_HSIC_Manuscript.md` (Section 4.4 & 6.4).
- **Vấn đề:** Cộng nhiễu Gaussian plaintext vào điểm HSIC đầu ra được gọi là "LWE-inspired noise". Trong mật mã học, LWE error bảo vệ bản mã khỏi giải mã trái phép (bảo mật khóa), còn nhiễu cộng vào đầu ra để chống Model Extraction thuộc lớp **Output Perturbation / Differential Privacy**. Hơn nữa, trong `explore_lwe_scales.py`, nhiễu được cộng sau khi giải mã trên plaintext để mô phỏng — cần thực hiện phép cộng nhiễu trực tiếp trên ciphertext ở Server trong thực nghiệm chuẩn.
- **Cách sửa chuẩn:**
  - Tách bạch: **IND-CPA$^D$ Noise Flooding** (OpenFHE `NOISE_FLOODING_DECRYPT`) để bảo mật mật mã, và **Server-side Encrypted Output Perturbation (DP-calibrated)** để phòng thủ Model Extraction.

## 3. Giới hạn của Linear HSIC so với Non-linear HSIC
- **Vị trí cũ:** Chỉ dùng Linear Kernel $K = z_k z_k^T$, $L = y y^T \implies \text{HSIC}_{\text{lin}}(z_k, y) \propto \text{Cov}(z_k, y)^2$.
- **Vấn đề:** Reviewer rất dễ phản biện: *"Linear HSIC thực chất chỉ là bình phương hiệp phương sai tuyến tính (Pearson covariance), không bắt được quan hệ phi tuyến kiểu hình chữ U (ví dụ giá trị sinh lý quá thấp HOẶC quá cao đều gây tử vong trong ICU/ECG)!"*
- **Cách sửa chuẩn với OpenFHE:**
  - Giữ Linear HSIC làm cấu hình nhanh nhất ($O(m)$, depth = 1).
  - Bổ sung **Polynomial Kernel HSIC (bậc 2: $k(u,v) = (u \cdot v + c)^2$)** với khai triển feature map tường minh $\phi(z) = [z^2, \sqrt{2c}\,z, c]$ — vẫn chạy độ phức tạp **$O(m)$** (chỉ cần thêm 1–2 depth cho bình phương $z_k^2$ và $y^2$), nhưng bắt được hoàn toàn các quan hệ bậc hai phi tuyến (U-shape, ngưỡng hai đầu)!
  - So sánh định lượng: Linear HSIC vs Poly-2 HSIC vs Plaintext RBF-HSIC vs SHAP/LIME trên cả ECG và MIMIC-IV.

## 4. Giới hạn kiến trúc mạng $x^2$ (Square MLP)
- **Vị trí cũ:** `HESquareMLP` chỉ có 2 lớp ẩn với hàm kích hoạt $f(x) = x^2$.
- **Vấn đề:** Hàm $x^2$ dễ gây bùng nổ gradient/activation khi mạng sâu hơn và kém chính xác hơn các mô hình lâm sàng chuẩn (ReLU/SiLU/GELU MLP hoặc ResNet tabular).
- **Cách sửa chuẩn với OpenFHE:**
  - Dùng `EvalChebyshevFunction` trong OpenFHE để xấp xỉ **SiLU / GELU / ReLU** trên mạng sâu (3–6+ tầng, có BatchNorm gập vào Linear và tùy chọn Residual connection).
  - Kết hợp **CKKS Bootstrapping** khi độ sâu mạng + HSIC vượt quá ngân sách depth leveled.

## 5. Khác biệt chia tập & rò rỉ dữ liệu tiền xử lý (Data Leakage)
- **Vị trí cũ:** Trong `ecg_tenseal_crypto_hsic.py` (dòng 20–31), `OneHotEncoder` và `QuantileTransformer` được `.fit_transform()` trên **toàn bộ `X_df` TRƯỚC khi `train_test_split`**!
- **Cách sửa chuẩn:** Luôn `train_test_split` (hoặc phân tách theo `patient_id` nếu có) **TRƯỚC**, sau đó chỉ `.fit()` scaler/encoder trên `X_train` và `.transform()` trên `X_val`, `X_test`.

## 6. Rò rỉ dữ liệu nghiêm trọng do chạy SMOTE trước khi `train_test_split` (Legacy MIMIC)
- **Vị trí cũ:** `legacy_archive/hsic +he + mimic/train_mimic_small.py` (dòng 27–29).
- **Vị trí lỗi:** Gọi `smote.fit_resample(X, y)` trên toàn bộ tập dữ liệu rồi mới `train_test_split(X_res, y_res)`. Điều này khiến mẫu nội suy của tập test lọt sang tập train, làm ảo hóa Accuracy/AUROC.
- **Cách sửa chuẩn:** Bộ MIMIC-IV hiện có tỷ lệ lớp khá cân bằng (`41.95%` dương tính, `58.05%` âm tính) nên **không cần SMOTE**; chỉ dùng stratified split sạch (`70/15/15`) và `BCEWithLogitsLoss` chuẩn (có kiểm soát trọng số lớp nếu cần).

