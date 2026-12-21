---
name: academic-paper-edit
description: >-
  Viết, biên tập và kiểm tra bài báo khoa học CS/AI/Security (đặc biệt LaTeX Springer LNCS và thư trả lời
  phản biện R2R) theo chuẩn học thuật. Chẩn đoán mạch lạc, độ rõ ràng, bố cục, đối chiếu số liệu khóa cứng,
  kiểm tra tĩnh LaTeX/bảng/hình/trích dẫn và lập khung viết lại cho tác giả. Không bịa kết quả, không sửa
  sai số liệu đã chốt và không dùng để lách công cụ phát hiện AI.
---

# Academic Paper Edit & Audit

Skill thống nhất cho hai việc: **(1) viết / biên tập mạch lạc** và **(2) kiểm tra tĩnh tự động** đối với bài báo học thuật (LaTeX, đặc biệt Springer LNCS) và thư trả lời phản biện (Response to Reviewers, R2R).

Tổng hợp từ:
- George Gopen & Judith Swan, *The Science of Scientific Writing* (vị trí chủ đề / vị trí nhấn mạnh, luồng cũ -> mới).
- Kristin Sainani, Stanford *Writing in the Sciences* (cắt từ thừa, động từ mạnh, hạn chế bị động/danh từ hóa cứng).
- Quy chuẩn Springer LNCS (`llncs.cls` 2.26, `samplepaper.tex`: tóm tắt 150--250 từ, 3--6 từ khóa, `12--15` trang, email gộp `\email{\{a,b\}@domain}`).
- Quy trình phản biện nhiều lượt khóa bằng chứng (`WenyuChiou/academic-writing-skills`, `labarba/sciwrite`, `KalarisLabs/research-agent-skills`).

## Nguyên tắc liêm chính bắt buộc

1. **Khóa số liệu và bằng chứng.** Mọi con số, giá trị p, giả định, kích thước mẫu và phạm vi kết luận phải khớp nguồn sự thật của bài (ví dụ `facts.md` hoặc file kết quả đã đóng băng). Không đổi độ mạnh của kết luận (ví dụ không biến kiểm định một phía `at most 5 points below` thành hai phía `within 5 points`, không biến kết quả không có ý nghĩa thống kê thành có ý nghĩa).
2. **Bảo vệ dữ liệu niêm phong.** Không mở thư mục `data/`, `results/`, `private/` hay trích nội dung payload tấn công / tập Test khi có quy tắc cách ly held-out.
3. **Không lách bộ dò AI.** Không dùng hoặc gợi ý công cụ "humanizer", quay chữ đồng nghĩa, xóa lịch sử Git để che giấu việc dùng AI, hay viết lời phủ nhận sai sự thật trong R2R. Khi hội nghị/tạp chí yêu cầu kiểm tra AI-writing (ví dụ Turnitin AI `< 20%`), không sinh bản viết lại thay toàn bộ bài; thay vào đó xuất **chẩn đoán + dữ kiện khóa + khung ý tiếng Việt/gạch đầu dòng** để chính tác giả tự viết bằng giọng văn của mình.
4. **Không bịa trích dẫn và không chỉnh ngoài phạm vi.** Chỉ sửa các file được phép; không đụng tệp đã niêm phong (như `pyproject.toml`, `seal.json`).

---

## Khi nào dùng skill này

- Soạn dàn ý, viết nháp cấu trúc hoặc viết lại từng mục của bài báo nghiên cứu (Abstract, Introduction, Related Work, Threat Model, Method, Formal Model, Protocol, Results, Discussion, Conclusion).
- Sửa bài theo phản biện (Major/Minor Revision, camera-ready) và soạn `Response to Reviewers` (R2R).
- Cắt gọn bài để vừa trần trang (ví dụ 15 trang LNCS) mà không bỏ sót kết quả.
- Rà soát câu khó hiểu, đứt mạch, ngữ pháp, lỗi LaTeX, thứ tự bảng/hình, số liệu lệch và từ ngữ sáo rỗng trước khi biên dịch/nộp.

---

## Quy trình 5 bước (Viết, Biên tập và Kiểm tra)

### Bước 1: Quét định lượng và kiểm tĩnh (chỉ đọc)

Chạy script kèm theo skill (chỉ dùng thư viện chuẩn Python 3.11+, không cần mạng hay GPU):

```bash
python3 ~/.gemini/skills/academic-paper-edit/scripts/audit_paper.py \
  --latex-dir path/to/latex_en \
  --r2r path/to/R2R.tex \
  --spelling uk \
  --vietnamese-macro vi \
  --prose-stats \
  --check-cliches
```

Tùy chọn hữu ích:
- `--compare-zip path/to/previous.zip`: so sánh chênh lệch ký tự, ước lượng số dòng tiết kiệm được và **kiểm tra bảo toàn toàn bộ token số** so với bản zip trước.
- `--no-first-person`: cảnh báo nếu còn `we`/`our`/`us` (chỉ bật khi tác giả yêu cầu văn phong vô nhân xưng).
- `--no-semicolons`: cảnh báo dấu `;` trong lời văn.
- `--spelling uk|us|none`: kiểm tra nhất quán chính tả Anh-Anh hoặc Anh-Mỹ (mặc định `none`).
- `--abstract-min 150 --abstract-max 250`: giới hạn số từ tóm tắt (mặc định chuẩn LNCS 2.26).
- `--fail-on-error`: trả mã thoát `1` nếu có lỗi cứng (ngoặc, môi trường, `\ref`/`\cite`, `.bib` thừa, `\todo`, khoảng trắng macro, ký tự ngoài ASCII).

Nếu có 1--3 bài báo chuẩn đã công bố cùng lĩnh vực, trích **text thuần** (không render ảnh) 2--3 trang đầu để so sánh TB từ/câu, độ lệch chuẩn (SD), hệ số biến thiên (CV), tỉ lệ câu bị động và từ mở đầu phổ biến.

### Bước 2: Soát mạch lạc vĩ mô (Macro Coherence)

Đọc tuần tự từ Abstract đến Conclusion và R2R:
- **Cầu nối giữa các mục:** Introduction nêu khoảng trống -> Related Work phân nhóm theo cơ chế/ranh giới (không chỉ liệt kê) -> Threat Model định nghĩa hệ thống, kẻ tấn công, tác hại -> Method đi đúng theo sơ đồ kiến trúc -> Formal Model tách rõ giả định và chứng minh -> Protocol mô tả dữ liệu/mô hình/chỉ số/giả thuyết -> Results bám sát bảng và giả thuyết -> Discussion giải thích nguyên nhân gốc, đánh đổi và hạn chế -> Conclusion rút ra bài học và hướng tiếp theo.
- **Một đoạn một ý:** Tách các khối tường chữ (> 12--14 dòng) trộn nhiều chủ đề (ví dụ mô hình + baseline + chính sách chạy lại, hoặc hạn chế + hướng phát triển tương lai). Tránh nhồi quá nhiều con số thô vào một đoạn duy nhất.
- **Giải thích "tại sao":** Bắt mọi quyết định thiết kế thiếu lý do (ví dụ vì sao tách hai nhãn, vì sao gộp tập test cũ vào Dev, vì sao một kiểm tra chỉ so sự xuất hiện).
- **Nhất quán nội bộ:** Đối chiếu tổng ca trong lời văn với bảng (ví dụ `4 + 4 + 1 = 9`, `25 + 5 + 10 = 40`), nhất quán tên phương pháp giữa Abstract/Intro/Table/Conclusion, nhất quán hướng kiểm định (`one-sided` vs `two-sided`) giữa Protocol, Results, Discussion và script.

### Bước 3: Soát độ rõ ràng và câu chữ vi mô (Micro Clarity)

- **Luồng cũ -> mới (Topic -> Stress):** Đặt bối cảnh quen thuộc hoặc cầu nối lùi ở đầu câu; đặt kết luận/thông tin mới quan trọng ở cuối câu. Không chôn ý chính dưới điều kiện phụ hoặc trích dẫn ở cuối câu.
- **Chủ động và nhịp câu tự nhiên:** Trong CS/Security hiện đại (LNCS, USENIX, CCS, SaTML), dùng `we`/`our` có kiểm soát tự nhiên và rõ hơn ép `30--45%` câu bị động. Đan xen câu ngắn nhấn mạnh (`<= 12` từ) với câu giải thích (`20--30` từ); tránh lặp `The`/`A` ở đầu quá `25--30%` số câu.
- **Định nghĩa trước khi dùng:** Giới thiệu mọi thuật ngữ chuyên ngành, từ viết tắt và ký hiệu ngay lần đầu xuất hiện (không dùng ở Mục 1 rồi mới định nghĩa ở Mục 2).
- **Bỏ lỗi ngữ pháp và khung câu khuôn mẫu:** Soát thiếu liên từ (`reads X, determines Y`), lặp từ nối (`but ... whereas ... but`), cụm lặp trong vài dòng (`not confirmed` 3 lần), tham chiếu mơ hồ (`the first set` thay vì `the first adaptive set`), từ khẩu ngữ (`works out`, `is suspicious of`), và từ sáo rỗng (`delve`, `pivotal`, `underscore`, `leverage`, `crucial`, `seamless`, `comprehensive`, `landscape`, `holistic`, `nuanced`).
- **Tỉa trang bằng dòng mồ côi:** Khi lố trần trang `0.2--0.6` trang, ưu tiên rút các dòng cuối đoạn chỉ có `1--4` từ trước khi cắt bất kỳ nội dung hay kết quả khoa học nào.

### Bước 4: Lập khung viết lại cho tác giả (hoặc sửa cục bộ)

- **Khi hội nghị có kiểm tra AI-writing (ví dụ Turnitin AI `< 20%`):**
  - Chỉ sửa trực tiếp các lỗi cơ học/kỹ thuật rõ ràng (ngữ pháp, thiếu từ, `\ref`/`\cite`, thứ tự bảng, định dạng tác giả/email, lỗi tọa độ hình TikZ, tỉa dòng mồ côi khi được yêu cầu) và nói thẳng phần văn xuôi vẫn do tác giả tự viết lại để đảm bảo giọng văn riêng.
  - Với các đoạn cần viết lại, xuất ra bảng/mục theo cấu trúc 4 phần:
    1. **File & dòng** + trích câu gốc.
    2. **Vấn đề** (đứt mạch, bị động nặng, lặp đầu câu, thiếu lý do, sai sắc thái).
    3. **Dữ kiện khóa** (số liệu, macro, `\ref`, `\cite`, điều kiện bắt buộc giữ nguyên).
    4. **Khung ý** (gạch đầu dòng ý nghĩa bằng tiếng Việt + gợi ý cấu trúc) để tác giả tự diễn đạt thành tiếng Anh.
- **Khi tác giả tự viết xong:** Chỉ rà số liệu, thuật ngữ, ngữ pháp và tính nhất quán; **giữ nguyên** giọng văn tự nhiên của tác giả.

### Bước 5: Kiểm tra lại và đóng gói

1. Chạy lại `audit_paper.py --compare-zip ... --fail-on-error` xác nhận `0` lỗi và không lệch số liệu.
2. Kiểm tra danh mục cuối trong [references/checklist.md](references/checklist.md) (bao gồm thứ tự tác giả trên PDF, R2R, CMT và repo artifact, tên file nộp, xóa `\todo`).
3. Đối chiếu từng câu sau khi rút gọn để chắc chắn không làm lệch nghĩa (ví dụ `mostly trained on English` vs `detect mostly in English`, `families` vs `cases`, `at most 5 points below` vs `within 5 points`).
4. Đóng gói `.zip` (nếu cần), xác nhận khớp byte-identical với thư mục LaTeX và loại trừ `.DS_Store` / `__pycache__`.
