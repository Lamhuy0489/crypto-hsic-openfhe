# Living Q&A Log — Crypto-HSIC v2 Study Notes

*Nhật ký hỏi-đáp sống, tổng hợp lại toàn bộ các câu hỏi cốt lõi bạn đã hỏi trong quá trình xây dựng & nghiên cứu Crypto-HSIC v2 để ôn tập nhanh.*

## Mục Lục Hỏi-Đáp

| ID | Ngày | Nút liên kết | Câu hỏi cốt lõi | Trạng thái |
| :---: | :---: | :---: | :--- | :---: |
| **Q001** | 2026-12-07 | `F02, F04, B04, D01, D04` | Hệ thống đã an toàn chưa? DP nên đặt ở đâu (lúc training hay lúc trả về) và có cần sửa HSIC lúc training không? | Đã giải đáp & kiểm chứng |
| **Q002** | 2026-12-07 | `F03, B02, C03` | Mỗi lần suy luận 1 bệnh nhân có phải gửi 64 bản sao lên Server không? | Đã giải đáp & nâng cấp 1-Ct |
| **Q003** | 2026-12-07 | `F03, B01, C05` | IND-CPA$^D$ là gì và bật nó có làm giảm/bất lợi gì không? | Đã giải đáp & chạy live |
| **Q004** | 2026-12-07 | `C03, C04, D01` | Client chỉ gửi 1 điểm lên, Server tự sinh 64–512 điểm có khả thi không và có thêm bảo mật không? | Đã chứng minh & kiểm chứng |
| **Q005** | 2026-12-10 | `B02, C04, D03` | Thời gian chạy thực tế 1 điểm dữ liệu của từng bộ (MIMIC-IV, ECG, Adult, HELOC) là bao lâu? | Đã đo live N=10 Kaggle |

---

## Chi Tiết Các Mục Ôn Tập

### Q001 — DP nên đặt ở đâu? Có cần sửa HSIC lúc training không?
- **Neo từ cái đã biết:** HE (CKKS) chỉ che giấu dữ liệu đầu vào $x_0$ khỏi Server. Ngay khi Client giải mã $(p_0, \text{HSIC})$, kẻ tấn công đóng vai Client vẫn có thể lợi dụng kết quả đó để đoán xem một bệnh nhân có nằm trong tập train hay không (**MIA**) hoặc đánh cắp mô hình (**Model Extraction**).
- **Trả lời cốt lõi:**
  1. **DP phải có ở HAI nơi bổ trợ nhau:**
     - **Lúc huấn luyện (DP-SGD không BatchNorm):** Đưa ra bảo chứng hình thức $(\varepsilon \in [3.86, 5.25], \delta=10^{-5})$-DP, kéo `MIA AUROC` về đúng ~`0.50` (ngẫu nhiên) trên cả 4 bộ dữ liệu.
     - **Lúc Server trả kết quả (Calibrated Normalized Output DP):** Cộng nhiễu đúng thang chuẩn hóa (`sigma_p = 0.05`, `sigma_hsic = 3e-4` sau khi đã gộp $1/(m(m-1))$) để làm nhiễu đường biên quyết định, chống Model Extraction.
  2. **Không cần đưa HSIC vào hàm mất mát lúc training:** HSIC ở đây là phương pháp **giải thích hậu kiểm (post-hoc XAI)** cho mô hình DP-SGD đã huấn luyện xong; nhờ tính chất **Post-Processing của DP**, mọi phép tính HSIC chạy trên mô hình đã đạt $(\varepsilon, \delta)$-DP đều **bảo toàn nguyên vẹn** bảo chứng DP mà không tốn thêm $\varepsilon$!
- **Ghi nhớ ngắn:** *DP-SGD bảo vệ tập train (chống MIA); HE 128-bit bảo vệ bệnh nhân (chống Server Inversion); Output DP + xóa $m-1$ bản sao bảo vệ bản quyền mô hình (chống Extraction).*

### Q002 — Có phải gửi 64 bản sao từ Client lên Server không?
- **Trả lời cốt lõi:** **KHÔNG!** Ở bản cũ, Client tự nhiễu hóa tạo 64 mẫu rồi gửi lên. Ở **Crypto-HSIC v2**, Client chỉ mã hóa **duy nhất 1 điểm dữ liệu $x_0$** vào các khe `j * m` của **1 ciphertext duy nhất (`32.5 MB`, ~`0.35s`)** rồi gửi lên Server.
- **Cơ chế:** Server tự nhân bản $m$ lần bằng $\log_2(m)$ phép xoay (0 multiplicative depth) và gộp mặt nạ liên minh $B$ vào thẳng Layer 1 (**0-Depth Fused Layer-1**).

### Q003 — IND-CPA$^D$ là gì và có bất lợi gì không?
- **Trả lời cốt lõi:**
  - Trong CKKS, kết quả giải mã có sai số xấp xỉ chứa phần dư nhiễu RLWE mang thông tin của khóa bí mật `sk`. Tấn công **Li–Micciancio (2021)** lợi dụng việc xem kết quả giải mã lặp lại để khôi phục `sk`.
  - **IND-CPA$^D$ (`NOISE_FLOODING_DECRYPT`)** thêm một lớp nhiễu "lũ" (noise flooding) khi giải mã để xóa sạch dấu vết của `sk`.
  - **Đánh đổi (trade-off):** Phần nhiễu flooding ăn bớt ngân sách mô-đun $Q$, nên tại `RingDim=65536` trần `Depth` giảm từ `30` xuống `20` (chạy rất nhanh `23–34s` với Linear HSIC trên `p`), còn muốn chạy đủ `Depth=30` (Full Sym-QFF-RBF `D=4`) thì phải tăng lên `RingDim=131072` (`133–148s`, tốn ~10 GB RAM, độ chính xác không hề suy hao: `Spearman = 0.985–0.995`!).

### Q004 — Client gửi 1 điểm để Server tự sinh $m$ điểm có thêm bảo mật không?
- **Trả lời cốt lõi:** **CÓ — tăng mạnh bảo mật ở 3 điểm thực chất!**
  1. **Chống gian lận nhồi batch (Enforced Single-Point Masking):** Nếu Client gửi 64 điểm, Client xấu có thể lén nhồi 64 bệnh nhân khác nhau trong 1 truy vấn để trộm mô hình nhanh gấp 64×. Khi Server ép mặt nạ `pt_slot0_mask` rồi tự nhân bản, **về mặt toán học Client chỉ được truy vấn đúng 1 điểm/lần**.
  2. **Bảo vệ thống kê tập train (`baseline` $\bar{x}$):** Client không bao giờ cần biết vector trung bình của tập huấn luyện.
  3. **Ẩn mặt nạ liên minh $B$ (Oblivious Server Mask):** Client không biết Server đã chọn tập con nào để tính HSIC và Server xóa sạch $m-1$ dự đoán phụ trước khi trả 1 ciphertext (`2.1 MB`) về, làm suy giảm mạnh tấn công Model Extraction.

### Q005 — Thời gian chạy thực tế 1 điểm dữ liệu của từng bộ là bao nhiêu?
- **Số liệu chuẩn hóa trên cùng phần cứng Kaggle 4-Core CPU (`OpenFHE v1.5.1, 128-bit`):**
  - **Phía Client:** Chỉ **~`0.55s`** (`0.31–0.37s` mã hóa 1 ct `32.5 MB` + `0.18–0.24s` giải mã 1 ct `2.1 MB`).
  - **Chế độ chuẩn Sym-QFF-RBF (`m=64 → m=512`, `RingDim=65536`):**
    - **FICO HELOC (`N_BLK=32`):** `51.47s` (`m=64`) → `54.33s` (`m=512`, `+2.86s`).
    - **Leipzig ECG (`N_BLK=32`):** `53.14s` (`m=64`) → `54.87s` (`m=512`, `+1.73s`).
    - **UCI Adult 48K (`N_BLK=64`):** `54.43s` (`m=64`) → `57.88s` (`m=512`, `+3.45s`).
    - **MIMIC-IV (`N_BLK=64`):** `58.17s` (`m=64`) → `61.64s` (`m=512`, `+3.47s`).
  - **Chế độ nhanh IND-CPA$^D$ (`Depth=20, 65K`):** `22.9s – 27.7s` (ECG/HELOC/Adult) và `33.9s` (MIMIC).
  - **Chế độ nâng cao:** Mạng sâu 4 tầng ẩn + 2× `EvalBootstrap` = `102.77s`; Full Sym-QFF-RBF + IND-CPA$^D$ (`RingDim=131072`) = `133.08s` (Adult) / `148.19s` (MIMIC).
