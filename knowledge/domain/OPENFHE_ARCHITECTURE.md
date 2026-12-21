# Kiến Trúc OpenFHE v1.5.1 cho Full Neural Network & Crypto-HSIC

## 1. Vì sao OpenFHE v1.5.1 giải quyết trọn vẹn bài toán Full-Network HE?
So với TenSEAL (dựa trên Microsoft SEAL), **OpenFHE v1.5.1** cung cấp đầy đủ công cụ cho mạng nơ-ron sâu trên bản mã CKKS-RNS:
1. **CKKS Bootstrapping (`FHECKKSRNS`):** Cho phép làm mới ciphertext khi cạn multiplicative depth, mở khóa mạng sâu nhiều tầng và tính toán HSIC nối tiếp mà không vỡ bản mã.
2. **Đánh giá đa thức Chebyshev (`EvalChebyshevFunction` / `EvalChebyshevSeries`):** Dùng thuật toán Paterson–Stockmeyer tối ưu độ sâu nhân ($\approx \lceil \log_2(d_{\text{poly}}) \rceil + 1$) để xấp xỉ mượt các hàm kích hoạt thật (`SiLU`, `GELU`, `ReLU`, `Sigmoid`, `Tanh`).
3. **Rescaling tự động thông minh (`FLEXIBLEAUTO` / `FLEXIBLEAUTOEXT`):** Giảm thiểu tối đa sai số xấp xỉ và lỗi lệch scale.
4. **Bảo mật IND-CPA$^D$ (`NOISE_FLOODING_DECRYPT`):** Tích hợp sẵn cơ chế chống tấn công giải mã CKKS (Li–Micciancio).
5. **Đa luồng OpenMP (`WITH_OPENMP=ON`):** Wheel `openfhe-1.5.1.0-py3-none-any.whl` đã biên dịch sẵn OpenMP, tự động tận dụng toàn bộ CPU cores trên cả Local VM và Kaggle node.

## 2. Thiết kế Mạng Nơ-ron Tối ưu cho OpenFHE (HE-Friendly Full Network)

### 2.1 Kiến trúc đề xuất
- Thay vì chỉ 2 lớp ẩn $x^2$, xây dựng **Full Tabular MLP / ResNet-MLP** (ví dụ 3–5 lớp ẩn với `BatchNorm1d` + `SiLU`/`GELU`/`ReLU`):
  - **BatchNorm Folding (Gập BatchNorm vào Linear):** Khi suy luận, gập hoàn toàn `BatchNorm1d` vào trọng số $W, b$ của lớp Linear liền trước → **tốn 0 depth, 0 thời gian chạy** và giữ phân phối pre-activation ổn định trong khoảng hẹp $[-B, B]$ (ví dụ $[-6, 6]$ hoặc $[-8, 8]$) cực kỳ lý tưởng cho Chebyshev!
  - **Column Packing (SIMD theo $m$ mẫu):**
    - Input có $d$ đặc trưng, mỗi đặc trưng $k$ là 1 ciphertext chứa $m$ mẫu nhiễu ($m = 2^k$, `batch_size = m`).
    - Lớp Linear $(n_{\text{in}} \to n_{\text{out}})$: mỗi neuron $i$ là tổ hợp tuyến tính $\sum_{j=1}^{n_{\text{in}}} W_{ij} \cdot \text{ct}_j + b_i$ → **0 phép rotation**, chỉ tốn **1 multiplicative depth** (Cipher-Plain multiply) và chạy song song cho toàn bộ $m$ mẫu cùng lúc!
  - **Hàm kích hoạt phi tuyến bằng Chebyshev:**
    - Chọn hàm trơn (`SiLU(x) = x * sigmoid(x)` hoặc `GELU(x)`) thay vì `ReLU` có điểm gãy tại 0: hàm trơn cần bậc Chebyshev thấp hơn nhiều (bậc 7–15) để đạt sai số $< 10^{-3}$ trên $[-8, 8]$!
    - Độ sâu tiêu thụ cho đa thức Chebyshev bậc $d_{\text{poly}}$:
      - Bậc 3: ~2 levels
      - Bậc 7: ~4 levels
      - Bậc 15: ~5 levels
      - Bậc 31: ~6 levels

### 2.2 Chiến lược Depth Budget: Leveled Deep vs Bootstrapped Full Network
1. **Chế độ A — Deep Leveled CKKS (128-bit, không cần Bootstrapping nếu tổng depth $\le 18\text{–}22$):**
   - Ví dụ mạng 3 lớp ẩn với Chebyshev bậc 7 (4 levels/activation):
     - 4 lớp Linear (4 levels) + 3 lớp Chebyshev-SiLU bậc 7 (12 levels) + Poly-2 HSIC (2 levels) = **18 levels**.
   - Với `HEStd_128_classic`, `ScalingModSize = 45`–`50`, `RingDim = 65536` xử lý gọn trong 1 mạch leveled cực nhanh, sai số cực nhỏ!
2. **Chế độ B — True Bootstrapped CKKS (cho mạng sâu hơn hoặc bật Chebyshev bậc cao / Sigmoid cuối + Poly-2 HSIC):**
   - Khi tổng depth vượt ngưỡng leveled hoặc muốn chứng minh khả năng chạy **arbitrary-depth full network** bằng OpenFHE Bootstrapping:
   - Cấu hình `level_budget = [4, 4]` (hoặc `[3, 3]` tùy `batch_size`), chèn `cc.EvalBootstrap(ct)` tại giữa mạng (ví dụ sau lớp ẩn thứ 2 hoặc thứ 3) để phục hồi `levels_available_after_bootstrap`.
   - *Lưu ý kỹ thuật OpenFHE:* Khi dùng `HEStd_128_classic` + Bootstrapping, `RingDim` thường là $65536$ hoặc $131072$ → cần kiểm tra RAM tiêu thụ trên CPU node (Kaggle CPU có ~30 GB RAM, rất dư dả cho $N=65536$!).

## 3. Quy chuẩn Centering & Inner Product trên OpenFHE
```python
# Giả sử batch_size = m = 2^k (ví dụ m = 64, 128, 256)
# 1. Nếu có nguy cơ slot >= m bị bẩn (khi batch_size > m), nhân mask trước:
#    ct_y = cc.EvalMult(ct_y, pt_mask_m)
# 2. Tính tổng đúng trên m slots (O(log2 m) rotations):
ct_sum_y = cc.EvalSum(ct_y, m)          # Mọi slot 0..m-1 chứa sum(y_0..y_{m-1})
# 3. Tính v = m * y - sum(y) (0 depth nếu scale hằng số chuẩn, hoặc 1 depth nếu EvalMult(ct_y, float(m))):
ct_v = cc.EvalSub(cc.EvalMult(ct_y, float(m)), ct_sum_y)
# 4. Tích vô hướng cho từng đặc trưng k:
ct_prod_k = cc.EvalMult(ct_v, ct_z[k])  # 1 depth
ct_score_k = cc.EvalSum(ct_prod_k, m)   # Slot 0 chứa z_k^T H' y
```
*Mẹo tối ưu Depth ở bước 3:* Nếu $m = 2^k$ (ví dụ $m = 64$), ta có thể tính $m \cdot \text{ct}_y$ bằng **đúng $k$ phép cộng lặp đôi** (`ct = cc.EvalAdd(ct, ct)` lặp $k$ lần) → **TIÊU THỤ CHÍNH XÁC 0 MULTIPLICATIVE DEPTH** và cực kỳ nhanh!
