# Kế hoạch triển khai Kepler Vetting and Habitability

Mục tiêu là bàn giao một quy trình tái lập được từ cùng một bản KOI. Phần 1 đo chất lượng sàng lọc và chi phí của việc gắn nhầm cờ cho tín hiệu thật. Phần 2 kiểm tra danh sách mục tiêu vùng ở được thay đổi thế nào theo sai số và theo nguồn thông số hành tinh.

## Đã làm xong

- [x] Lưu bản KOI gốc, cố định tập test và 5 fold phát triển theo `kepid`.
- [x] Kiểm toán cột và kiểm tra tín hiệu dự đoán từ metadata, giá trị thiếu và cờ thiếu.
- [x] Chạy 29 cấu hình của 5 mô hình, so sánh 5 tổ hợp đặc trưng và thử sàng lọc trên nhóm SNR thấp.
- [x] Dùng XGBoost và hai ngưỡng để lập danh sách ưu tiên cho 1.977 tín hiệu `CANDIDATE`.
- [x] Tính vùng ở được bảo thủ và lạc quan, mô phỏng sai số, kiểm tra độ nhạy theo bán kính và đối chiếu thông số danh nghĩa của 12 hành tinh với Planetary Systems Composite Data.
- [x] Nối hai phần thành một bảng kết quả theo `kepoi_name`.

## Ưu tiên 1 — Chốt và đánh giá Phần 1

1. Chốt bộ đặc trưng, cấu hình XGBoost, quy tắc hiệu chỉnh hai ngưỡng và các chỉ số bằng dữ liệu phát triển. So sánh thêm chế độ đầy đủ với chế độ trước khi có chẩn đoán điểm ảnh.
2. Đánh giá tập test đã lưu một lần sau khi chốt quy trình. Báo F1, AP, ma trận nhầm lẫn nhị phân, bảng quyết định ba mức, tỷ lệ xem thủ công và số tín hiệu `CONFIRMED` bị gắn cờ. Ước lượng khoảng tin cậy theo bootstrap `kepid`.
3. Phân tích lỗi theo SNR và nhóm cờ xác minh của NASA. Báo cả tử số và mẫu số từng nhóm. Chọn vài trường hợp đại diện để đối chiếu đặc trưng với hồ sơ Kepler.

**Mốc bàn giao** gồm một bảng test, biểu đồ precision–recall, bảng phân tích lỗi và phần diễn giải hiệu quả theo từng loại tín hiệu.

## Ưu tiên 2 — Làm chắc Phần 2

1. Vẽ bức xạ nhận được theo nhiệt độ sao chủ, kèm biên vùng ở được và đánh dấu các đối tượng trong danh sách. Thêm hình sai số bán kính và bức xạ cho các ca gần ngưỡng.
2. Báo danh sách thay đổi thế nào với ngưỡng 1,5, 1,6 và 2,0 R⊕. Ghi rõ số hành tinh rơi ngoài miền nhiệt độ, bị loại theo `logg`, hoặc thiếu số liệu. Diễn giải tỷ lệ lượt mô phỏng đạt tiêu chí theo giả định sai số độc lập.
3. Đối chiếu hai danh mục và phân tích các ca đổi kết quả, ví dụ Kepler-452 b. Ghi rõ phép đối chiếu hiện tại bao phủ 12 đối tượng từ danh sách KOI. Nếu muốn đánh giá ảnh hưởng của việc đổi danh mục trên toàn bộ mẫu, mở rộng phép ghép tới mọi hành tinh `CONFIRMED` có định danh phù hợp.

**Mốc bàn giao** gồm bản đồ vùng ở được, bảng độ nhạy và danh sách mục tiêu kèm lý do chọn hoặc lý do cần thêm dữ liệu.

## Mở rộng tùy thời gian — Gaia DR3

Thử ghép các sao lân cận trong Gaia DR3 theo vị trí, kiểm tra độ phủ và các ca ghép mơ hồ rồi so sánh Kepler với Kepler + Gaia trên chính các fold phát triển. Chỉ số chính cho mở rộng này là mức cải thiện khi phát hiện tín hiệu giả do lệch vị trí nguồn sáng, kèm mức thay đổi tỷ lệ giữ lại tín hiệu đã xác nhận. Kết quả hiện tại của hai phần đã chạy được độc lập với phần mở rộng này.

## Bàn giao repo và báo cáo

- [ ] Tạo commit đầu tiên cho [repo GitHub](https://github.com/sou1406-ver/kepler-vetting-habitability) với README, kế hoạch, mã nguồn, tệp chia dữ liệu và các bảng kết quả được README dẫn tới. Giữ tệp KOI gốc cùng bản phát hành để có thể đối chiếu mã băm và tái lập kết quả.
- [ ] Kiểm tra danh sách tệp trước khi commit. `.gitignore` đã loại môi trường Python cục bộ, cache, tệp tải dở và danh sách tọa độ Gaia sinh từ KOI.
- [ ] Tái lập các bảng từ một môi trường Python mới và xác nhận mã băm dữ liệu, số mẫu, split và các số liệu dùng trong báo cáo.
- [ ] Ghi nguồn, ngày tải, giả định vật lý và trạng thái của các thực nghiệm trong README và báo cáo.
- [ ] Hoàn thiện hình, chú thích và slide cho luồng từ tín hiệu KOI đến danh sách mục tiêu nghiên cứu tiếp.
