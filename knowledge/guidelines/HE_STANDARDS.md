# Chuẩn Mật Mã Homomorphic Encryption (OpenFHE CKKS Standards)

Tài liệu này quy định các tiêu chuẩn bắt buộc cho mọi thực nghiệm HE để đảm bảo công trình đạt chuẩn phản biện tại các hội nghị/tạp chí hàng đầu (IEEE TIFS, TDSC, NeurIPS, USENIX Security, PETS, MICCAI).

## 1. Mức độ bảo mật bắt buộc (Security Level)
- **Mặc định cho mọi benchmark báo cáo:** `SecurityLevel.HEStd_128_classic` (128-bit classical security theo chuẩn HomomorphicEncryption.org).
- **KHÔNG BAO GIỜ** dùng `HEStd_NotSet` với `RingDim` nhỏ (ví dụ $N=2^{12}=4096$) trong kết quả thực nghiệm chính thức! Chỉ cho phép dùng `HEStd_NotSet` trong unit-test nhanh (<5 giây) để kiểm tra logic mạch toán học, và phải ghi nhãn rõ `[TOY-UNIT-TEST]`.
- **Ghi log đầy đủ bộ tham số mật mã trong mọi lần chạy:**
  - `SecurityLevel` (ví dụ `HEStd_128_classic`)
  - `RingDimension` ($N$) và số slot tối đa ($N/2$)
  - `BatchSize` ($B$, phải là lũy thừa của 2 và $B \ge m$)
  - `ScalingModSize` ($\Delta$ bits, thường 50–59 bit cho 64-bit native int)
  - `FirstModSize` (thường 60 bit)
  - `ScalingTechnique` (`FLEXIBLEAUTO` hoặc `FLEXIBLEAUTOEXT`)
  - `SecretKeyDist` (`UNIFORM_TERNARY` cho 128-bit chuẩn; nếu dùng `SPARSE_TERNARY` cho bootstrapping phải báo cáo rõ theo chuẩn đánh giá bảo mật mới nhất)
  - `MultiplicativeDepth` tổng cộng và mức tiêu hao thực tế (`ct.GetLevel()` sau từng layer)
  - Tổng bit modulus $\log_2 Q$ (và $\log_2(PQ)$ khi tính Key-Switching).

## 2. Phòng thủ IND-CPA$^D$ cho CKKS (Li–Micciancio Attack)
- CKKS là mật mã xấp xỉ: nếu kẻ tấn công thấy kết quả giải mã nhiều lần, sai số xấp xỉ có thể làm lộ khóa bí mật (tấn công IND-CPA$^D$, Li & Micciancio EUROCRYPT 2021).
- **Bắt buộc trong OpenFHE:** Bật chế độ **Noise Flooding** chuẩn hóa của OpenFHE:
  ```python
  params.SetDecryptionNoiseMode(DecryptionNoiseMode.NOISE_FLOODING_DECRYPT)
  params.SetExecutionMode(ExecutionMode.EXEC_EVALUATION) # hoặc EXEC_NOISE_ESTIMATION khi đo biên nhiễu
  ```
- **Phân biệt rạch ròi 2 cơ chế nhiễu (tuyệt đối không đánh tráo khái niệm):**
  1. **Cryptographic Noise Flooding (IND-CPA$^D$):** Bảo vệ khóa bí mật CKKS khi trả kết quả giải mã về Client (xử lý bởi OpenFHE).
  2. **Output Perturbation / Differential Privacy (Model Extraction Defense):** Bảo vệ trọng số mô hình của Server trước Client độc hại thu thập điểm XAI/logits. Gọi đúng là **DP / Output Perturbation**, KHÔNG gọi là "LWE noise".

## 3. Quy tắc SIMD Packing & Masking (Tránh lỗi tràn Slot)
- Khi dùng **Column Packing** cho $m$ mẫu nhiễu trong một ciphertext có `batch_size` $= B \ge m$ (và $N/2$ slots):
  1. **Zero-padding bắt buộc:** Mọi slot từ chỉ số $m$ đến $B-1$ phải bằng $0$ lúc mã hóa.
  2. **Cảnh báo cực kỳ quan trọng về Bias:** Khi cộng bias $b$ ở lớp Linear (`EvalAdd(ct, b)`), OpenFHE cộng $b$ vào **TẤT CẢ các slots** (kể cả slots $\ge m$)!
  3. **Bắt buộc Mask trước khi tính tổng/Centering HSIC:**
     Trước khi tính $\sum_{i=0}^{m-1} y_i$ bằng `EvalSum(ct_y, batch_size)` hoặc tích vô hướng `EvalInnerProduct`, **PHẢI** nhân `ct_y` với plaintext mask $M_m = [\underbrace{1, \dots, 1}_{m}, \underbrace{0, \dots, 0}_{B-m}]$ (hoặc dùng `batch_size` đúng bằng $m$ nếu $m$ là lũy thừa của 2, ví dụ $m \in \{64, 128, 256, 512, 1024\}$!).
  - **Khuyến nghị vàng:** Chọn **$m = 2^k$** (ví dụ $m = 64, 128, 256, 512$) và đặt `SetBatchSize(m)`. Khi đó `EvalSum(ct, m)` xoay đúng $\log_2 m$ bước, tổng nằm chính xác trên đúng $m$ mẫu mà không bị ô nhiễm bởi các slot ngoài phạm vi!

## 4. Quy tắc CKKS Bootstrapping & Full Network Evaluation
- **Phạm vi đầu vào cho `EvalChebyshevFunction`:**
  - Mọi hàm xấp xỉ Chebyshev (ReLU, SiLU, GELU, Sigmoid, $\exp$) chỉ chính xác trong miền $[a, b]$ đã khai báo.
  - Phải kiểm tra phân phối pre-activation trên tập validation/train để chọn $[a, b]$ an toàn (hoặc chuẩn hóa bằng BatchNorm gập vào trọng số Linear, hoặc scale động) — nếu giá trị vượt ngoài $[a, b]$, đa thức Chebyshev sẽ bùng nổ!
- **Quản lý Depth & Bootstrapping:**
  - Theo dõi `remaining_levels = total_depth - ct.GetLevel()` sau mỗi tầng mạng.
  - Kích hoạt `cc.EvalBootstrap(ct)` trước khi cạn depth (khi còn đủ level cho bước nén/bootstrap) và kiểm tra sai số tuyệt đối/tương đối so với plaintext ngay sau mỗi lần bootstrap.
- **Độ chính xác số học (Numerical Fidelity):**
  - Mọi thực nghiệm HE phải báo cáo so sánh trực tiếp với Plaintext cùng mô hình:
    - `Max Absolute Error` và `RMSE` trên logits $y$
    - `Prediction Agreement (%)` (tỷ lệ nhãn trùng khớp Plaintext vs HE)
    - `Spearman ρ`, `Kendall τ`, và `Top-k Overlap` giữa ranking HSIC Plaintext vs HE.
