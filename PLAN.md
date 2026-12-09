# Kế hoạch triển khai Kepler Vetting and Habitability

Hai phần dùng chung bản Kepler KOI ngày 25/11/2026 và TESS TOI ngày 09/12/2026. Phần 1 đo khả năng gắn cờ tín hiệu giả và chi phí gắn nhầm. Phần 2 dùng trạng thái danh mục để chọn hành tinh đánh giá vùng ở được và nghiên cứu khí quyển tiếp.

| Bước | Mốc hoàn thành |
|---|---|
| A | Ghim Python và phụ thuộc. Tái lập CV và số lượng ứng viên từng nhóm trong môi trường sạch. |
| B | Chuyển bản baseline và CSV gốc cũ vào `legacy/`. |
| C | Lưu TOI từ NASA TAP, SHA-256 và số dòng từng trạng thái. |
| D | Xác minh tám đặc trưng chung theo ý nghĩa và đơn vị. |
| E | Khóa mô hình đầy đủ và ngưỡng OOF vào tệp. Chấm tập test Kepler một lần, báo bootstrap theo sao và phân tích SNR/cờ NASA. Chấm TOI bằng mô hình đặc trưng chung huấn luyện trên Kepler. |
| F | Chạy vùng ở được và mô phỏng cho KOI CONFIRMED và TOI CP/KP. So sánh các cụm sau khi fit trên train Kepler. Chuyển đối chiếu PSCompPars cũ vào `legacy/`. |
| G | Tạo bảng nghiệm thu và kiểm tra đủ khóa, nhãn, SHA-256 và lý do cho các ô trống. |
| H | Cập nhật tài liệu với thông số, số liệu, giới hạn và lệnh tái lập. |

## Nghiệm thu chung

- Bảng có đúng 9.564 dòng Kepler và 8.175 dòng TESS. Mỗi cặp `mission` và `object_id` xuất hiện một lần, với trạng thái danh mục và SHA-256 tương ứng.
- Kết quả sàng lọc ghi nguồn là CV, test, ứng viên hoặc chuyển mô hình sang TOI. Cột `status_reason` giải thích khi chưa chấm test, thiếu nhãn, chưa xác nhận, thiếu thông số hoặc đối tượng ngoài phạm vi đánh giá.
- Đánh giá vùng ở được nhận toàn bộ KOI `CONFIRMED` và TOI `CP/KP`. Báo riêng số đủ dữ liệu, số có sai số mô phỏng và số vào danh sách ưu tiên quan sát khí quyển.
- Báo bốn ca Kepler-452 b, Kepler-441 b, Kepler-186 f và Kepler-1649 b ở vùng xem thủ công cùng ngưỡng theo fold, chu kỳ và SNR.
- Kết quả Kepler → TESS báo chính trên TOI có nhãn không nằm trên sao KOI (ghép tọa độ 5″, [tess_kepler_overlap.csv](results/tess_kepler_overlap.csv)), kèm kết quả trên toàn bộ TOI có nhãn để đối chiếu.
- Tập test Kepler 1.519 tín hiệu có bản ghi đánh giá một lần gắn với SHA-256 của chính sách đã khóa. Các lần kiểm tra bàn giao đọc kết quả đã lưu.

## Mở rộng

Có thể phân tích riêng các ứng viên được ưu tiên theo dõi khi có thêm xác nhận hoặc thông số vật lý. Kết quả chính hiện dùng hai snapshot KOI và TOI. Các thí nghiệm Gaia trước đó vẫn có mã nguồn để tham khảo.
