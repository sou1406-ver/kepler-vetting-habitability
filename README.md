# Kepler Vetting and Habitability

Dự án dùng cùng một bản danh mục **Kepler Objects of Interest (KOI)** cho hai bài toán. XGBoost hỗ trợ sàng lọc tín hiệu dương tính giả. Mô hình vùng ở được của Kopparapu và mô phỏng sai số giúp chọn các hành tinh đã xác nhận để nghiên cứu khí quyển tiếp.

```mermaid
flowchart LR
    KOI[Kepler KOI Cumulative] --> Labels[Tín hiệu đã có kết luận]
    Labels --> Model[Huấn luyện XGBoost theo nhóm sao]
    KOI --> Candidates[Ứng viên chưa có kết luận]
    Model --> Queue[Ưu tiên theo dõi, xem thủ công hoặc gắn cờ nghi giả]
    Candidates --> Queue
    Labels --> Confirmed[Hành tinh đã xác nhận]
    Confirmed --> Physics[Vùng ở được và độ bất định]
    Queue --> Catalog[Bảng kết quả theo mã KOI]
    Physics --> Catalog
```

## Kết quả hiện tại

| Hạng mục | Kết quả |
|---|---|
| Bản KOI ngày 25/11/2026 | 9.564 tín hiệu, gồm 2.748 `CONFIRMED`, 4.839 `FALSE POSITIVE` và 1.977 `CANDIDATE` |
| So sánh 5 mô hình | XGBoost đạt F1 **0,9824 ± 0,0031** và AP **0,9968** trên 5 fold theo `kepid` của tập train |
| Vai trò của đặc trưng | F1 của XGBoost tăng từ **0,9347** với thông số quá cảnh lên **0,9518** khi thêm thông số sao và hành tinh, rồi lên **0,9824** khi thêm chẩn đoán điểm ảnh |
| Sàng lọc có vùng xem thủ công | Trên CV, gắn cờ đúng 3.538/3.870 tín hiệu giả và gắn nhầm cờ cho 17/2.198 tín hiệu đã xác nhận |
| Ưu tiên 1.977 ứng viên | 453 ưu tiên theo dõi, 629 xem thủ công, 895 gắn cờ nghi dương tính giả |
| Kiểm tra vùng ở được | 9 hành tinh có bán kính danh nghĩa ≤ 1,6 R⊕ và nằm trong vùng ở được bảo thủ theo KOI. Trong 12 đối tượng được xem xét, **Kepler-62 f, Kepler-442 b và Kepler-1652 b** đạt cả hai tiêu chí trong cả KOI lẫn Planetary Systems Composite Data |

Kết quả phân loại trên đây là kết quả CV phát triển. Tập test chính thức gồm **1.519 tín hiệu từ 1.335 sao** được dành cho lần đánh giá sau khi chốt phương pháp. [Các bước còn lại](PLAN.md)

## Phương pháp

**Phần 1 — Sàng lọc tín hiệu.** Dùng `koi_disposition` làm nhãn, với `FALSE POSITIVE = 1` và `CONFIRMED = 0`. Chia theo `kepid` để giữ tín hiệu từ cùng một sao trong cùng một tập. Kiểm toán các cột đầu vào trên train và loại các trường kết luận, cờ xác minh, định danh và metadata xử lý khỏi đặc trưng. XGBoost đưa ra một điểm sàng lọc. Hai ngưỡng hiệu chỉnh bằng CV tạo vùng xem thủ công giữa hai nhóm ưu tiên. Các hành động này giữ nguyên nhãn `CANDIDATE` trong danh mục. [Định nghĩa cột KOI](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html)

**Phần 2 — Đánh giá điều kiện vật lý.** Áp dụng biên vùng ở được bảo thủ và lạc quan theo nhiệt độ hiệu dụng của sao chủ. Phân tích độ nhạy theo ngưỡng bán kính 1,5, 1,6 và 2,0 R⊕. Mô phỏng 4.096 lượt cho mỗi hành tinh có đủ thanh sai số, với giả định nhiễu độc lập cho bán kính, bức xạ và nhiệt độ. Kết quả là mức độ phù hợp với các tiêu chí vật lý để ưu tiên quan sát. Việc tìm dấu hiệu sinh học cần thêm dữ liệu khí quyển. [Kopparapu và cộng sự](https://doi.org/10.1088/2041-8205/787/2/L29) · [Ngưỡng bán kính tham khảo](https://arxiv.org/abs/1407.4457) · [NASA về quan sát dấu hiệu sinh học](https://science.nasa.gov/blogs/webb/2024/06/05/reconnaissance-of-potentially-habitable-worlds-with-nasas-webb/)

## Chạy dự án

Môi trường chạy lại là Python **3.14.7** trên Windows x64 với các phiên bản trong `requirements.txt`. Kết quả CV và phân nhóm ứng viên trong bảng trên khớp lần chạy trong môi trường mới. Chạy các lệnh sau từ thư mục gốc của dự án.

```bash
python -m pip install -r requirements.txt
python src/run_kepler_stages.py
```

Lệnh trên dùng bản KOI, tệp chia dữ liệu và các kết quả kiểm toán, chọn mô hình đã lưu. Để tính lại các bước phát triển từ bản KOI hiện có, chạy theo thứ tự sau.

```bash
python src/create_splits.py data/raw/koi_cumulative_2026-11-25.csv
python src/audit_columns.py
python src/compare_models.py
python src/compare_feature_groups.py
python src/run_kepler_stages.py
```

Để tái lập đúng các số liệu hiện tại, dùng tệp gốc `data/raw/koi_cumulative_2026-11-25.csv` có SHA-256 `a85348f20082d24fb14d4a05a9a44c644b801998fad7cec36f8980eb1f0a69ab`. Nếu tải bản mới, lưu thành snapshot mới và sinh lại các fold trong một lần chạy riêng. Các chỉ số dòng trong tệp chia dữ liệu dựa trên thứ tự của CSV gốc. [Bảng nguồn NASA KOI Cumulative](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_KOI_docs.html)

## Tệp cần xem

| Tệp | Nội dung |
|---|---|
| [Bảng kết quả hai phần](results/kepler_two_stage_catalog.csv) | Trạng thái danh mục, kết quả sàng lọc và đánh giá vật lý theo mã KOI |
| [Chia dữ liệu](data/splits/cv_folds.json) | Tập test, 5 fold theo sao và mã băm của bản dữ liệu |
| [Kiểm toán cột](results/column_audit.csv) | Tỷ lệ thiếu, AUC từng đặc trưng quan sát được và lý do giữ hoặc loại |
| [So sánh mô hình](results/experiment_a_models.csv) và [nhóm đặc trưng](results/experiment_b_features.csv) | Kết quả CV và mức đóng góp của các nhóm dữ liệu |
| [Thực nghiệm SNR thấp](results/low_snr_screening.csv) | Tỷ lệ giữ lại tín hiệu đã xác nhận và phát hiện tín hiệu giả theo từng fold |
| [Danh sách ưu tiên vùng ở được](results/kepler_habitable_zone_shortlist.csv) và [đối chiếu danh mục](results/kepler_shortlist_catalog_check.csv) | Độ nhạy với sai số và sự nhất quán giữa các thông số danh mục |
| [Kế hoạch triển khai](PLAN.md) | Các bước đánh giá cuối, kiểm tra độ bền và hoàn thiện báo cáo |

Các phép đối chiếu Gaia đang ở giai đoạn thử nghiệm. Kết quả đã báo cáo dùng dữ liệu Kepler và các thông số trong danh mục KOI.
