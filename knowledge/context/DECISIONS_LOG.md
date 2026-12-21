# Architecture Decision Records (ADR)

Ghi nhận các quyết định kỹ thuật trọng yếu, lý do chọn lựa và đánh đổi.

---

## ADR-001: Chuyển nền tảng HE chính từ TenSEAL sang OpenFHE v1.5.1
- **Ngày:** 2026-12-07
- **Trạng thái:** Accepted
- **Bối cảnh:** TenSEAL (Microsoft SEAL wrapper) chỉ hỗ trợ Leveled CKKS, không hỗ trợ Bootstrapping, không có `EvalChebyshevFunction` tích hợp, và không có `NOISE_FLOODING_DECRYPT` (IND-CPA$^D$). Điều này buộc bản cũ chỉ dùng mạng 3 lớp với kích hoạt $x^2$ và Linear HSIC.
- **Quyết định:** Sử dụng **OpenFHE v1.5.1** (wheel biên dịch sẵn từ `lamhuy8904/homomorphic-cryptographic-engine-compilation`) làm động cơ HE chính cho toàn bộ mạng nơ-ron và HSIC. Giữ TenSEAL chỉ để so sánh baseline nếu cần.
- **Hệ quả:**
  - Hỗ trợ đầy đủ CKKS Bootstrapping, đánh giá đa thức Chebyshev (ReLU/SiLU/GELU/Sigmoid/Exp), bảo mật chuẩn `HEStd_128_classic` và `NOISE_FLOODING_DECRYPT`.
  - Chi phí bộ nhớ/ring dimension lớn hơn ($N=32768$ hoặc $65536$ khi bật Bootstrapping ở 128-bit) → cần lập kế hoạch SIMD packing chặt chẽ.

---

## ADR-002: Thực thi trên Kaggle qua Kaggle Kernels API trước, chỉ dùng `kaggle-shell-mcp` khi cần terminal tương tác
- **Ngày:** 2026-12-07
- **Trạng thái:** Accepted
- **Bối cảnh:** Trong Drive có sẵn `kaggle-shell-mcp` (`kgsh`), đồng thời môi trường hiện tại đã kết nối trực tiếp Kaggle CLI (`kaggle kernels push/status/output`).
- **Quyết định:**
  - **Mặc định cho thực nghiệm chuẩn & tái lập (CPU và GPU):** Dùng `kaggle kernels push` gắn trực tiếp `kernel_sources: ["lamhuy8904/homomorphic-cryptographic-engine-compilation"]` + `dataset_sources: ["lamhuy8904/heart-ecg", "lamhuy8904/mimic-full"]`.
  - **Khi nào dùng `kaggle-shell-mcp` (`kgsh`):** Chỉ khi cần debug tương tác trực tiếp trong shell Kaggle dài hơi (nhiều giờ trên Dual-T4 GPU) hoặc chạy thử nhanh mà không muốn đẩy phiên bản kernel mới mỗi lần sửa 1 dòng.
- **Lý do:**
  - `kaggle kernels push` không phụ thuộc vào Cloudflared tunnel (dễ bị chặn/ngắt trong môi trường mạng giới hạn), tự động lưu log + output snapshot vào Kaggle, và đảm bảo tính tái lập cao cho bài báo.
  - Ở giai đoạn 1 (CPU), ta có thể prototype trực tiếp ngay trên VM này (OpenFHE v1.5.1 đã chạy ngon), sau đó push script sạch lên Kaggle CPU/GPU node để chạy benchmark đầy đủ.

---

## ADR-003: Tách biệt không gian nghiên cứu mới khỏi kho lưu trữ cũ
- **Ngày:** 2026-12-07
- **Trạng thái:** Accepted
- **Bối cảnh:** File zip giải nén (`heart + HSIC/`) chứa nhiều thư mục lồng nhau và file trùng lặp (`hert + hsic/`, `hsic +he + mimic/`), tên thư mục có dấu cách dễ gây lỗi script bash/cmake/python.
- **Quyết định:** Tạo workspace mới chuẩn hóa tại `/home/antigravity/hsic-he-research/` (không dấu cách), giữ `/home/antigravity/heart + HSIC/` làm `legacy_archive/` chỉ đọc để đối chiếu số liệu và lấy dữ liệu gốc.
