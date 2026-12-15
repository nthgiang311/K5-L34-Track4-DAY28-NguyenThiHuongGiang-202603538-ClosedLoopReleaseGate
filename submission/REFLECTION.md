# Phản tư và khai báo sử dụng AI · Lab Day 28 (Buổi 13)

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (Claude Opus 5.5) chạy trong VS Code.
- Mục đích sử dụng: Đọc tài liệu và test, gợi ý cài đặt các hàm `starter/`, phát hiện 4 lỗi B1–B4, dựng bộ stress-test tự viết cho thử thách mở `safe_policy_action` (đường ướt, trễ 0,3 s, nhiễu 0,25 m, rớt khung 50 %, người dừng đột ngột, hành lang dài) và quét tham số, hỗ trợ soạn nháp báo cáo từ số đo trong `results/`. Mọi số liệu trong báo cáo lấy từ `results/*.json` do `python run.py all` sinh ra, không nhập tay.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc quy tắc cổng bạn đã tự kiểm chứng bằng số đo / kiểm thử đơn vị (nếu AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): (1) Tự tính lại Wilson cho 51/60 bằng công thức: p̂ = 0,85, z = 1,96 → [0,739; 0,919], khớp `results/cp4_diagnosis.json`; tương tự `p_max(30) = 1 − 0,05^(1/30) = 0,0950`. (2) Kiểm tra B1 bằng tay: `[20, 22, 24, 42]` có trung bình 27 ms nhưng 1/4 khung > 33,3 ms → 0,25 (bản lỗi cho ra 0). (3) Bộ pytest công khai 26/26 đạt và `python evaluate.py` cho 70/70 trên P1, P2. (4) Điểm AI ban đầu đoán sai: dự đoán #5 (DAgger làm L2 vòng hở tăng) bị số đo bác bỏ, vì ADE `PercMLP_plus` 0,535 m < `PercMLP` 0,818 m; tôi giữ nguyên dự đoán và giải thích chỗ lệch ở mục 6 của báo cáo. (5) Bản đầu của `safe_policy_action` bị "rung phanh" khi có nhiễu đo (541 lần hard brake trên 180 lượt); phát hiện nhờ stress-test riêng và sửa bằng bộ lọc khoảng hở, giảm còn khoảng 60 lần, không va chạm.
