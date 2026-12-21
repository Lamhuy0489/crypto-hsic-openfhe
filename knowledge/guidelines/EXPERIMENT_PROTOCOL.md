# Quy Trình Thực Nghiệm Chuẩn (Experiment Protocol)

Quy trình từng bước để đảm bảo tốc độ thử nghiệm nhanh, kiểm soát lỗi chặt chẽ và 100% tái lập giữa **Local CPU**, **Kaggle CPU**, và **Kaggle GPU**.

## Giai đoạn 1: Thiết kế & Kiểm chứng Toán học (Local CPU)
1. **Plaintext Reference trước:** Mọi thuật toán (Full NN, Chebyshev activation approximation, Linear/Poly-2/RBF HSIC) phải chạy đúng trên Plaintext PyTorch/NumPy trước.
2. **Kiểm tra miền giá trị (Range Analysis):** Đo min/max (và phân vị 0.1%–99.9%) của pre-activation tại từng tầng mạng trên tập train/val để chọn miền Chebyshev $[a, b]$ an toàn.
3. **Unit-test OpenFHE nhanh:** Chạy trên Local CPU với `HEStd_128_classic` cho 1 mẫu đơn lẻ để xác minh:
   - `ct.GetLevel()` đúng với dự toán Multiplicative Depth.
   - Sai số tuyệt đối/tương đối `|HE - Plaintext|` đạt ngưỡng yêu cầu (`RMSE < 1e-3` cho logits, `Spearman ρ > 0.99` cho HSIC ranking).
   - Không có lỗi SIMD slot leakage.

## Giai đoạn 2: Benchmark Quy mô Đầy đủ trên Kaggle CPU
1. Đóng gói script/notebook sạch vào thư mục `experiments/<exp_name>/`.
2. Tạo `kernel-metadata.json` dựa trên `experiments/kaggle_template/kernel-metadata.json`:
   - `enable_gpu: false` (cho thực nghiệm CPU chuẩn, tiết kiệm quota GPU)
   - `kernel_sources: ["lamhuy8904/homomorphic-cryptographic-engine-compilation"]`
   - `dataset_sources: ["lamhuy8904/heart-ecg", "lamhuy8904/mimic-full"]`
3. Đầu notebook luôn cài wheel trong ~3 giây:
   ```bash
   pip install /kaggle/input/homomorphic-cryptographic-engine-compilation/openfhe-1.5.1.0-py3-none-any.whl --no-deps
   ```
4. Đẩy chạy bằng Kaggle CLI:
   ```bash
   kaggle kernels push -p experiments/<exp_name>
   kaggle kernels status lamhuy8904/<kernel-slug>
   kaggle kernels output lamhuy8904/<kernel-slug> -p results/<exp_name>
   ```

## Giai đoạn 3: Huấn luyện Mạng sâu & Benchmark Mở rộng trên Kaggle GPU
- Dùng node GPU (`enable_gpu: true`, hoặc `kaggle-shell-mcp` nếu cần debug tương tác lâu) khi cần:
  - Huấn luyện các kiến trúc mạng sâu / hyperparameter sweep / ensemble trên PyTorch GPU.
  - Chạy baseline SHAP / LIME trên số lượng lớn bệnh nhân ($N_{\text{test}} \ge 100$).
  - Lưu ý: OpenFHE v1.5.1 vẫn thực thi phần mật mã trên CPU OpenMP của node Kaggle.

## Tiêu chuẩn Logging & Artifacts cho mỗi Thực nghiệm
Mỗi thực nghiệm phải xuất tối thiểu 2 file kết quả có cấu trúc:
1. `config_and_crypto_params.json`: Seed, split info, kiến trúc mạng, đầy đủ tham số OpenFHE (`security_level`, `ring_dim`, `batch_size`, `depth`, `scaling_mod_size`, `bootstrapping_used`, `noise_flooding`).
2. `metrics_summary.json`:
   - **Predictive:** Accuracy, AUROC, F1 (Plaintext vs HE), Logit RMSE / Max Error.
   - **XAI Faithfulness:** Deletion AUC, Insertion/Sufficiency AUC (Linear HSIC vs Poly-2 HSIC vs RBF HSIC vs SHAP vs LIME).
   - **HE Fidelity:** Spearman $\rho$, Kendall $\tau$, Top-5/Top-10 overlap (HE vs Plaintext).
   - **Systems:** Client Encrypt time, Server Inference time, Server Bootstrapping time (nếu có), Server HSIC time, Client Decrypt time, Upload/Download Ciphertext MB, Peak RAM.

## Cập nhật Tri thức sau Thực nghiệm
- Thêm node `Experiment` mới và kết quả vào [knowledge_graph.json](../graph/knowledge_graph.json).
- Chạy `.venv/bin/python knowledge/graph/kg_tools.py validate --render`.
