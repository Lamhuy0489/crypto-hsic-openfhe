# HSIC + OpenFHE Research Knowledge Base (INDEX)

> **Mục tiêu:** Hệ thống tri thức, đồ thị quan hệ, quy chuẩn mật mã và bối cảnh dự án để đảm bảo mọi thực nghiệm nghiên cứu **Crypto-HSIC trên OpenFHE (Full-Network CKKS + Bootstrapping)** luôn chặt chẽ, chuẩn học thuật và tái lập được 100%.

## 1. Điều hướng nhanh

| Nhóm | Tài liệu | Mục đích |
| :--- | :--- | :--- |
| **Bối cảnh (Context)** | [PROJECT_CONTEXT.md](./context/PROJECT_CONTEXT.md) | Trạng thái dự án, hạ tầng CPU/Kaggle, dataset, model, OpenFHE wheel |
| **Quyết định (ADR)** | [DECISIONS_LOG.md](./context/DECISIONS_LOG.md) | Lịch sử quyết định kiến trúc (TenSEAL → OpenFHE, Kaggle push vs MCP) |
| **Đồ thị Tri thức** | [knowledge_graph.json](./graph/knowledge_graph.json) & [knowledge_graph.mmd](./graph/knowledge_graph.mmd) | Đồ thị quan hệ giữa Lý thuyết, Mật mã, Dataset, Mô hình, Rủi ro & Thực nghiệm |
| **Công cụ Đồ thị** | [kg_tools.py](./graph/kg_tools.py) | CLI kiểm tra tính toàn vẹn đồ thị, truy vấn node/edge, tự sinh Mermaid |
| **Chuẩn Mật mã HE** | [HE_STANDARDS.md](./guidelines/HE_STANDARDS.md) | Quy chuẩn OpenFHE CKKS 128-bit (`HEStd_128_classic`), IND-CPA$^D$, Bootstrapping, SIMD masking |
| **Lỗi cần tránh** | [RESEARCH_PITFALLS.md](./guidelines/RESEARCH_PITFALLS.md) | Danh sách các lỗ hổng kỹ thuật & thuật ngữ từ phiên bản TenSEAL cũ cần khắc phục |
| **Quy trình Thực nghiệm** | [EXPERIMENT_PROTOCOL.md](./guidelines/EXPERIMENT_PROTOCOL.md) | Workflow chuẩn: Local CPU prototype → Kaggle CPU/GPU full run → Log & cập nhật KG |
| **Kiến thức HSIC** | [HSIC_THEORY.md](./domain/HSIC_THEORY.md) | Lý thuyết HSIC (Linear, Polynomial bậc 2, RBF Chebyshev) cho XAI bảo mật |
| **Kiến thức OpenFHE** | [OPENFHE_ARCHITECTURE.md](./domain/OPENFHE_ARCHITECTURE.md) | Kiến trúc OpenFHE v1.5.1, CKKS-RNS, `EvalChebyshevFunction`, Bootstrapping |
| **Bản vẽ Kiến trúc v2** | [DESIGN_BLUEPRINT_V2.md](./domain/DESIGN_BLUEPRINT_V2.md) | Kiến trúc Full-FHE Nonlinear HSIC (Bottleneck Bootstrapping + QFF-RBF $O(m)$ + Output Packing) |

## 2. Quy tắc vận hành (Knowledge Loop)

1. **Trước mỗi thực nghiệm:** Đọc [PROJECT_CONTEXT.md](./context/PROJECT_CONTEXT.md) và kiểm tra checklist trong [HE_STANDARDS.md](./guidelines/HE_STANDARDS.md) + [RESEARCH_PITFALLS.md](./guidelines/RESEARCH_PITFALLS.md).
2. **Khi thiết kế hoặc phát hiện insight mới:** Cập nhật [knowledge_graph.json](./graph/knowledge_graph.json) và ghi nhận quyết định vào [DECISIONS_LOG.md](./context/DECISIONS_LOG.md).
3. **Sau mỗi lần cập nhật đồ thị:** Chạy `.venv/bin/python knowledge/graph/kg_tools.py validate --render` để kiểm tra tính nhất quán và cập nhật tự động sơ đồ `knowledge_graph.mmd`.
