# Pre-Submission Final Checklist (`academic-paper-edit`)

## 1. Liêm chính & Khóa số liệu (Evidence Lock)
- [ ] Mọi số liệu trong Abstract, Introduction, Results, Tables, Figures và Conclusion khớp 100% với tệp kết quả đã đóng băng (`facts.md` / JSON thực nghiệm).
- [ ] Không tự ý thay đổi hướng kiểm định (`one-sided` vs `two-sided`) hoặc làm mạnh hóa kết luận không có ý nghĩa thống kê.
- [ ] Mọi tên phương pháp (ví dụ `Crypto-HSIC`, không gắn `v1/v2` khi mới đề xuất lần đầu) nhất quán từ đầu đến cuối bài.
- [ ] Không bịa trích dẫn; 100% `\cite{}` tồn tại trong `.bib` và đã xác minh DOI/URL chính thức.

## 2. Mạch lạc vĩ mô & Độ rõ ràng vi mô (Gopen–Swan & Sainani)
- [ ] Cầu nối mượt giữa các mục: `Intro -> Related Work -> Preliminaries -> Threat Model & Method -> Experiments -> Discussion -> Conclusion`.
- [ ] Không còn khối tường chữ (> 14 dòng) trộn nhiều chủ đề trong một đoạn.
- [ ] Mọi quyết định thiết kế quan trọng đều có lý do "tại sao".
- [ ] Mọi từ viết tắt và ký hiệu toán học được định nghĩa ngay lần xuất hiện đầu tiên.
- [ ] Câu văn tuân thủ luồng cũ -> mới (Topic -> Stress), không lặp đầu câu quá 25–30%, nhịp câu ngắn/dài đa dạng, không có từ sáo rỗng AI (`delve`, `pivotal`, `leverage`, `seamless`, ...).

## 3. Kiểm tĩnh LaTeX, Biểu đồ & Đóng gói
- [ ] Chạy `audit_paper.py --prose-stats --check-cliches --fail-on-error` trả về **0 lỗi cứng**.
- [ ] Chạy `--compare-zip` xác nhận **không thất thoát số liệu khóa cứng**.
- [ ] Biên dịch 4 lượt (`pdflatex -> bibtex -> pdflatex -> pdflatex`) đạt **0 lỗi**, **0 `[?]`/`??`**, **0 `Overfull \hbox`**.
- [ ] Thứ tự tác giả, email, đơn vị công tác khớp giữa PDF, R2R, hệ thống nộp bài và kho mã nguồn.
- [ ] Xóa toàn bộ `\todo`, `TODO`, file rác `.DS_Store`, `__pycache__` trước khi nén `.zip` nộp hoặc đưa lên Overleaf.
