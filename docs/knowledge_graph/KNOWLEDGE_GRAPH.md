# Personal Living Knowledge Graph: Crypto-HSIC v2 (OpenFHE 128-bit PP-XAI)

*Cập nhật: 2026-12-10 · Dành cho việc ôn tập hệ thống từ gốc tới ngọn & chuẩn bị viết bài / bảo vệ khoa học.*

> **Phiên bản tương tác trực quan:** Mở artifact **`crypto_hsic_knowledge_graph.html`** (cũng đã lưu trên Google Drive tại `HSIC/Crypto-HSIC-v2_OpenFHE/08_learning_knowledge_graph/`) để bấm vào từng nút, lọc theo tầng, theo dõi lộ trình 6 bước, đánh dấu tiến độ ôn tập và tra cứu công thức + Q&A trực tiếp.

---

## 1. Sơ Đồ Tư Duy 4 Tầng (Mermaid Flowchart)

```mermaid
flowchart TD
    subgraph T0["Tier 0 — Nền Tảng Đã Biết (Anchors)"]
        F01["F01: MLP & XAI Cổ Điển (SHAP / LIME)"]
        F02["F02: HSIC & Nhân RBF Phi Tuyến"]
        F03["F03: Mã Hóa Đồng Cấu CKKS (128-bit)"]
        F04["F04: Differential Privacy (ε, δ)-DP"]
    end

    subgraph T1["Tier 1 — Khái Niệm Cầu Nối (OpenFHE & DP-SGD)"]
        B01["B01: Ngân Sách Depth & RingDim (65K vs 131K)"]
        B02["B02: Block-SIMD Packing & Nhân Ma Trận BSGS"]
        B03["B03: Đa Thức Chebyshev & HE-Aware Bounded Training"]
        B04["B04: Strictly No-BatchNorm DP-SGD & Mironov RDP"]
    end

    subgraph T2["Tier 2 — Đột Phá Cốt Lõi Crypto-HSIC v2"]
        C01["C01: Binary Coalition HSIC & Định Lý Exact RBF"]
        C02["C02: Even-D Symmetric Gauss-Hermite QFF-RBF (D=4)"]
        C03["C03: 1-Ct Upload + Single-Point Mask + 0-Depth Fused L1"]
        C04["C04: Mở Rộng Multi-m O(1) (m = 32 → 512)"]
        C05["C05: TRUE IND-CPA^D (Noise Flooding Decrypt)"]
        C06["C06: TRUE 2-Round Periodic Sparse Bootstrapping"]
    end

    subgraph T3["Tier 3 — Thực Chứng 4 Datasets, Bảo Mật & Bẫy Nghiên Cứu"]
        D01["D01: Kiểm Toán Bảo Mật 4 Lớp Thực Chứng"]
        D02["D02: Thực Chứng 4 Datasets (MIMIC · ECG · Adult · HELOC)"]
        D03["D03: Độ Trễ & Băng Thông 1 Điểm Dữ Liệu"]
        D04["D04: 6 Cạm Bẫy Nghiên Cứu & Kỹ Thuật Đã Sửa"]
    end

    F01 --> B03
    F01 --> C01
    F02 --> C01
    F02 --> C02
    F03 --> B01
    F03 --> B02
    F03 --> C05
    F04 --> B04
    F04 --> D01
    B01 --> C05
    B01 --> C06
    B02 --> C03
    B02 --> C04
    B03 --> C06
    B03 --> D02
    B04 --> D01
    B04 --> D04
    C01 --> C02
    C01 --> D02
    C02 --> D03
    C03 --> C04
    C03 --> D01
    C04 --> D02
    C04 --> D03
    C05 --> D01
    C06 --> D04
    D04 --> D03
```

---

## 2. Lộ Trình Ôn Tập 6 Bước (Từ Cơ Bản Đến Bảo Vệ Phản Biện)

| Bước | Chủ đề | Các nút cần nắm | Mục tiêu sau khi ôn | Câu hỏi tự kiểm tra nhanh |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **4 trụ cột nền tảng** | `F01, F02, F03, F04` | Phân biệt rõ vai trò của HE (bảo vệ dữ liệu đang tính) và DP (bảo vệ dữ liệu train & đầu ra). | Vì sao có HE 128-bit rồi vẫn cần DP-SGD? |
| **2** | **Động cơ OpenFHE 128-bit** | `B01, B02, B03` | Nắm chắc trần Depth=30/20 tại RingDim=65536, BSGS $O(\sqrt{N})$ và vì sao bỏ $x^2$ sang Bounded SiLU. | Vì sao mạng $x^2$ trên ECG bị bùng logit tới 201? |
| **3** | **DP-SGD chuẩn & 6 cạm bẫy** | `B04, D04` | Giải thích được vì sao cấm BatchNorm/SMOTE trong DP-SGD và nhớ 3 lỗi kỹ thuật OpenFHE/Kaggle. | Tại sao sai thang DP 60,000× ở bản cũ làm mất tác dụng DP? |
| **4** | **3 đột phá Crypto-HSIC v2** | `C01, C02, C03, C04` | Trình bày trơn tru Binary Exact RBF, Even-$D$ Sym-QFF, 1-Ct Fused L1 và $O(1)$ Multi-$m$. | Vì sao tăng $m$ gấp 16× (`32→512`) chỉ chậm thêm `+4.7s`? |
| **5** | **Phòng thủ sâu & Mạng sâu** | `C05, C06` | Phân biệt IND-CPA vs IND-CPA$^D$ (Li–Micciancio) và hiểu Periodic Sparse Bootstrapping (`slots=64`). | Tại sao Bootstrapping cần `FirstMod − ScaleMod ≤ 8`? |
| **6** | **Số liệu 4 bộ dữ liệu** | `D01, D02, D03` | Nắm chắc các mốc vàng: MIA≈0.50, Inversion 97%→0%, vượt LIME 4/4, Client 0.55s / Server 51–62s. | Nếu reviewer hỏi độ trễ thực tế 1 điểm dữ liệu, trả lời sao? |

---

## 3. Quy Tắc Cập Nhật Sống (Living Update Protocol)
Mỗi khi bạn đặt câu hỏi mới để ôn tập bất kỳ nút nào:
1. Agent sẽ trả lời theo đúng 3 lớp: **Neo từ nền tảng đã biết** → **Trực giác + Công thức dễ đọc** → **Số liệu thực nghiệm trong dự án**.
2. Ghi thêm mục mới (`Q007`, `Q008`, ...) vào [QA_LOG.md](file:///home/antigravity/hsic-he-research/docs/knowledge_graph/QA_LOG.md).
3. Cập nhật `qa_refs` / trạng thái `mastered` trong [graph.json](file:///home/antigravity/hsic-he-research/docs/knowledge_graph/graph.json) và làm mới đồ thị HTML nếu thêm nút mới.
