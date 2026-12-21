# Lý Thuyết HSIC cho Privacy-Preserving XAI (HSIC Theory)

## 1. Định nghĩa HSIC Thực nghiệm (Gretton et al., 2005)
Cho tập mẫu cục bộ $Z = \{z^{(1)}, \dots, z^{(m)}\}$ xung quanh điểm cần giải thích $x_0$ và vector dự đoán $y = [f(z^{(1)}), \dots, f(z^{(m)})]^T$. Với đặc trưng thứ $k$ (vector cột $z_k \in \mathbb{R}^m$), ước lượng thực nghiệm (biased) của Hilbert-Schmidt Independence Criterion là:
$$\widehat{\text{HSIC}}_b(z_k, y) = \frac{1}{m^2} \operatorname{Tr}(K_k H L H)$$
hoặc chuẩn hóa $(m-1)^{-2}$, trong đó:
- $(K_k)_{ij} = \kappa_X(z_{k,i}, z_{k,j})$ là ma trận Gram của đặc trưng $k$.
- $L_{ij} = \kappa_Y(y_i, y_j)$ là ma trận Gram của đầu ra $y$.
- $H = I_m - \frac{1}{m} \mathbf{1}_m \mathbf{1}_m^T$ là ma trận centering ($H^T = H$, $H^2 = H$).

## 2. Phân cấp các Kernel tương thích Homomorphic Encryption ($O(m)$)

### Cấp độ 1: Linear Kernel HSIC (Depth cực thấp)
- $\kappa_X(u,v) = uv$, $\kappa_Y(a,b) = ab \implies K_k = z_k z_k^T$, $L = y y^T$.
- Biến đổi đại số (không phép chia): đặt $H' = m H = m I_m - \mathbf{1}\mathbf{1}^T$.
- Sử dụng tính chất vòng của Trace:
  $$\operatorname{Tr}(K_k H' L H') = (z_k^T H' y)^2 = \left(\langle z_k, m y - \mathbf{1}\sum_{i=1}^m y_i \rangle\right)^2$$
- **Độ phức tạp HE:** $O(m)$ (1 phép `EvalSum` $\log_2 m$ rotations cho toàn bộ $d$ đặc trưng + $d$ phép `EvalInnerProduct`, tốn đúng **1 multiplicative depth** trên server nếu bình phương cuối đẩy về client).
- **Hạn chế:** Chỉ đo tương quan bậc 1 (bình phương hiệp phương sai tuyến tính), bỏ sót tương tác hình chữ U (phi tuyến chẵn).

### Cấp độ 2: Polynomial Kernel bậc 2 (Poly-2 HSIC — Nâng cấp đề xuất cho OpenFHE)
- Xét kernel đa thức bậc 2:
  $$\kappa(u, v) = (uv + c)^2 = u^2 v^2 + 2c\,uv + c^2 = \langle \phi(u), \phi(v) \rangle$$
  với ánh xạ đặc trưng tường minh 2 chiều phi hằng $\tilde{\phi}(u) = [u^2, \sqrt{2c}\,u]^T$ (hằng số $c^2$ bị triệt tiêu hoàn toàn bởi phép centering $H$!).
- Đặt ma trận đặc trưng $\Phi_k = [z_k^{\odot 2},\; \sqrt{2c}\, z_k] \in \mathbb{R}^{m \times 2}$ và $\Psi_y = [y^{\odot 2},\; \sqrt{2c}\, y] \in \mathbb{R}^{m \times 2}$.
- Khi đó $K_k = \Phi_k \Phi_k^T + c^2 \mathbf{1}\mathbf{1}^T$ và $L = \Psi_y \Psi_y^T + c^2 \mathbf{1}\mathbf{1}^T$. Vì $H'\mathbf{1} = 0$, ta thu được công thức đóng **CHÍNH XÁC TUYỆT ĐỐI** với độ phức tạp vẫn là **$O(m)$**:
  $$\operatorname{Tr}(K_k H' L H') = \|\Phi_k^T H' \Psi_y\|_F^2 = \sum_{a \in \{1,2\}} \sum_{b \in \{1,2\}} \left( \phi_{k,a}^T H' \psi_{y,b} \right)^2$$
- **Ý nghĩa đột phá cho bài báo:**
  1. Không cần tạo ma trận $m \times m$ ($O(m^2)$)! Chỉ cần **4 tích vô hướng** giữa $\{z_k, z_k^2\}$ và $\{H'y, H'(y^2)\}$!
  2. Client có thể mã hóa sẵn $[z_k]$ và $[z_k^2]$ (hoặc server bình phương $[z_k]$ chỉ tốn 1 depth).
  3. Server tính $v_1 = H'y$ và $v_2 = H'(y^2)$ (chỉ thêm 1 phép bình phương trên $[y]$, tốn 1 depth).
  4. **Bắt được hoàn toàn tương tác phi tuyến bậc 2** (ví dụ: nhịp tim quá thấp hoặc quá cao, đường huyết hạ hoặc tăng vọt) mà vẫn giữ nguyên độ phức tạp $O(m)$ và chỉ tốn ~2 multiplicative depth!

### Cấp độ 3: RBF / Gaussian Kernel (Baseline Plaintext & Random Fourier / Taylor Reference)
- $\kappa_{\text{RBF}}(u, v) = \exp\left(-\frac{(u-v)^2}{2\sigma^2}\right)$ là chuẩn vàng (Universal Kernel) theo Gretton et al. (2005) và Novello et al. (2022).
- Trong thực nghiệm chuẩn, luôn đo **RBF-HSIC** trên Plaintext làm mốc chuẩn (Gold Standard) cùng với **SHAP** và **LIME** để chứng minh Poly-2 Crypto-HSIC tiệm cận sát RBF-HSIC hơn hẳn Linear Crypto-HSIC.

## 3. Chiến lược Sinh Mẫu Nhiễu (Perturbation Strategy)
- Chọn **$m = 2^k$** (ví dụ $m \in \{64, 128, 256, 512\}$) để khớp hoàn toàn với `batch_size` của CKKS SIMD (`EvalSum` chính xác trên đúng $m$ slots, không tràn slot).
- Giữ cố định các đặc trưng bất biến lâm sàng (`immutable_features`, ví dụ `age`, `gender`) hoặc đánh giá tách biệt cả chế độ có/không khóa biến nhân khẩu học.
- Chuẩn hóa đầu vào nhất quán với pipeline huấn luyện (chỉ fit scaler trên tập train!).
