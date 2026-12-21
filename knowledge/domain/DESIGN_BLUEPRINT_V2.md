# Thiết Kế Kiến Trúc Crypto-HSIC v2 trên OpenFHE (Unbounded Depth)

Tài liệu đặc tả kiến trúc mục tiêu khi không còn bị giới hạn multiplicative depth nhờ **OpenFHE v1.5.1 (CKKS-RNS + Bootstrapping + Chebyshev + IND-CPA$^D$)**.

## 1. Kiến trúc End-to-End 4 Trụ cột

```
[Client]
  x_0 (bệnh nhân) -> Sinh m=2^k mẫu nhiễu Z (m x d)
  Column Packing -> d Ciphertexts [Z_1..Z_d] (batch_size = m, HEStd_128_classic)
        │
        ▼ (Upload d ciphertexts)
[Server — OpenFHE v1.5.1]
  1. Full Deep Neural Network (BN-Folded + Chebyshev-SiLU/GELU + Residual Skip)
     - Mỗi lớp Linear: 0 rotations (SIMD song song m mẫu)
     - Bottleneck Bootstrapping: EvalBootstrap() tại lớp hẹp nhất và/hoặc trên 1 ciphertext [y]
  2. Chebyshev-Sigmoid -> [p] = sigma([y]) in (0, 1)   (1 ciphertext duy nhất)
  3. Nonlinear O(m) HSIC Engine:
     - Mode 1: Linear-HSIC       (D=1)
     - Mode 2: Poly-2 Exact HSIC (D=2, bắt quan hệ phi tuyến hình chữ U)
     - Mode 3: QFF-RBF HSIC      (Gauss-Hermite Quadrature D=5, tiệm cận Universal RBF-HSIC!)
     - Zero-Depth Centering: m*ct via k=log2(m) EvalAdd doublings - EvalSum(ct, m)
     - Server tự bình phương & tổng hợp năng lượng ||Phi_z^T H' Phi_p||_F^2
  4. Privacy & Output Packing:
     - Masking xóa m-1 dự đoán nhiễu ảo, giữ p_0
     - Tiêm nhiễu DP hiệu chuẩn trực tiếp trên ciphertext (chống Model Extraction)
     - Nén toàn bộ d điểm HSIC + p_0 vào 1 Ciphertext duy nhất trả về (giảm ~95% download)
        │
        ▼ (Download 1 ciphertext)
[Client]
  Giải mã (NOISE_FLOODING_DECRYPT bật sẵn bảo vệ IND-CPA^D) -> Đọc p_0 & Xếp hạng đặc trưng
```

## 2. Chứng minh Toán học QFF-RBF HSIC ở độ phức tạp $O(m)$
Với biến chuẩn hóa 1D $u, v$, Gaussian RBF Kernel:
$$\kappa_{\text{RBF}}(u, v) = \exp\!\left(-\frac{(u-v)^2}{2\sigma^2}\right) = \int_{-\infty}^{\infty} \frac{1}{\sqrt{2\pi}} e^{-\omega^2/2} \cos\!\left(\frac{\omega}{\sigma}(u-v)\right) d\omega$$
Áp dụng **Gauss-Hermite Quadrature** bậc $D$ (tất định, không phương sai ngẫu nhiên) với nút $x_r$ và trọng số $w_r$:
$$\omega_r = \frac{\sqrt{2}\, x_r}{\sigma}, \qquad \alpha_r = \sqrt{\frac{w_r}{\sqrt{\pi}}}$$
Ánh xạ đặc trưng $2D$-chiều:
$$\psi(u) = \big[\alpha_1 \cos(\omega_1 u), \dots, \alpha_D \cos(\omega_D u),\; \alpha_1 \sin(\omega_1 u), \dots, \alpha_D \sin(\omega_D u)\big]^T$$
Khi đó $\kappa_{\text{RBF}}(u, v) \approx \langle \psi(u), \psi(v) \rangle$, và điểm HSIC rút gọn chính xác về độ phức tạp **$O(m \cdot D^2)$**:
$$\operatorname{Tr}(K_k H' L H') \approx \|\Psi(z_k)^T H' \Psi(\hat{p})\|_F^2 = \sum_{a=1}^{2D} \sum_{b=1}^{2D} \left(\langle \psi_a(z_k),\; H' \psi_b(\hat{p}) \rangle\right)^2$$
Với $D = 5$, chỉ cần 10 hàm $\cos/\sin$ mượt đánh giá trên **đúng 1 ciphertext $[\hat{p}]$** bằng `EvalChebyshevFunction`.

## 3. Phân tầng Hạ tầng Thực thi (Hybrid CPU / Kaggle)
- **Local Devbox CPU (2 cores, 7.8 GB RAM):**
  - Training & chọn cấu hình mô hình tabular (MIMIC-IV, ECG) đa seed, lưu checkpoint, kiểm chứng BN-folding & Chebyshev plaintext twin.
  - Unit-test OpenFHE 128-bit Leveled (`RingDim=32768`).
- **Kaggle CPU Node (4 cores, ~30 GB RAM, pre-mounted OpenFHE wheel + datasets):**
  - Chạy OpenFHE 128-bit **True Bootstrapping (`RingDim=65536`)** và benchmark đa bệnh nhân ($N_{\text{test}} \ge 20\text{–}50$), quét $m \in \{64, 128, 256\}$.
- **Kaggle GPU Node (Dual T4):**
  - Chỉ dùng khi cần chạy baseline SHAP/LIME quy mô lớn hoặc huấn luyện mạng lớn hơn.
