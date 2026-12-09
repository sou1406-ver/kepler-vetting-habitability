# Kepler Vetting and Habitability

Dự án dùng cùng hai bản dữ liệu từ NASA Exoplanet Archive để sàng lọc tín hiệu quá cảnh và chọn mục tiêu nghiên cứu khí quyển. Kepler KOI là bộ huấn luyện. TESS TOI dùng để đánh giá khả năng chuyển mô hình sang kính khác. Phần vùng ở được áp dụng cùng quy tắc vật lý cho hai danh mục.

```mermaid
flowchart LR
    KOI[Kepler KOI] --> Train[Huấn luyện XGBoost theo kepid]
    Train --> KOITest[Test Kepler đã cố định]
    Train --> Shared[Mô hình 8 đặc trưng chung]
    Shared --> TOITest[Đánh giá trên TESS TOI]
    KOI --> Confirmed[KOI CONFIRMED]
    TOI[TESS TOI] --> Known[TOI CP hoặc KP]
    Confirmed --> HZ[Vùng ở được và phân cụm]
    Known --> HZ
    KOITest --> Catalog[Bảng nghiệm thu]
    TOITest --> Catalog
    HZ --> Catalog
```

## Dữ liệu

| Bản dữ liệu | Số dòng | Nhãn gốc |
|---|---:|---|
| [Kepler KOI, 25/11/2026](data/raw/koi_cumulative_2026-11-25.csv) | 9.564 | CONFIRMED 2.748, FALSE POSITIVE 4.839, CANDIDATE 1.977 |
| [TESS TOI, 09/12/2026](data/raw/toi_2026-12-09.csv) | 8.175 | CP 822, KP 609, FP 1.322, FA 98, PC 4.828, APC 494, chưa có nhãn 2 |

Nhãn 0 gồm KOI `CONFIRMED` và TOI `CP/KP`. Nhãn 1 gồm KOI `FALSE POSITIVE` và TOI `FP/FA`. Gộp `FA` vào lớp 1 để đo khả năng gắn cờ cả báo động giả lẫn dương tính giả. `PC/APC` là ứng viên. Hai TOI thiếu nhãn được giữ trong bảng nghiệm thu và được chấm điểm sàng lọc, nằm ngoài mẫu tính chỉ số. Xem [SHA-256 của KOI và split](data/splits/cv_folds.json) và [SHA-256 của TOI](data/raw/toi_snapshot.json).

### Đặc trưng chung

| Kepler KOI | TESS TOI | Đơn vị chung |
|---|---|---|
| `koi_period` | `pl_orbper` | ngày |
| `koi_duration` | `pl_trandurh` | giờ |
| `koi_depth` | `pl_trandep` | ppm |
| `koi_prad` | `pl_rade` | bán kính Trái Đất |
| `koi_insol` | `pl_insol` | thông lượng Trái Đất |
| `koi_steff` | `st_teff` | K |
| `koi_slogg` | `st_logg` | log₁₀(cm/s²) |
| `koi_srad` | `st_rad` | bán kính Mặt Trời |

Các đơn vị khớp trực tiếp. Bộ chung loại chẩn đoán điểm ảnh G4, độ sáng theo dải riêng của từng kính và nhiệt độ cân bằng. Với các dòng có đủ `T_eq` và bức xạ dương, phân vị 10/50/90 của tỷ số `T_eq / S^¼` là 254,8/255,0/255,2 K ở KOI và 255,0/278,4/278,6 K ở TOI. Điều này cho thấy hai cột nhiệt độ cân bằng áp dụng các giả định khác nhau. [Định nghĩa KOI của NASA](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html) · [Định nghĩa TOI của NASA](https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html)

## Phần 1 — Sàng lọc tín hiệu

| Đánh giá | Số dòng | F1 | AP |
|---|---:|---:|---:|
| CV Kepler, đầy đủ G1–G4 | 6.068 | 0,9824 ± 0,0031 | 0,9968 |
| CV Kepler, G1–G3 | 6.068 | 0,9518 | 0,9889 |
| CV Kepler, 8 đặc trưng chung | 6.068 | 0,9226 | 0,9778 |
| Test Kepler, đầy đủ G1–G4 | 1.519 | 0,9825 | 0,9977 |
| Kepler → TESS, 8 đặc trưng chung | 2.851 | 0,7313 | 0,8158 |

Các hàng CV trung bình theo 5 fold giữ các tín hiệu cùng `kepid` trong một fold. Tiền xử lý fit trong fold. Mô hình đầy đủ và ngưỡng được khóa trong [frozen_policy.json](results/frozen_policy.json) trước lần đánh giá test. Hai ngưỡng hành động là 0,0831671953201294 và 0,9855985045433044. F1 và ma trận nhầm lẫn nhị phân dùng ngưỡng 0,5. [Kết quả so sánh đặc trưng](results/experiment_b_features.csv)

Test gồm 1.519 tín hiệu từ 1.335 sao. Ma trận nhị phân có hàng là nhãn thật, cột là dự đoán, theo thứ tự `CONFIRMED`, `FALSE POSITIVE`. Bootstrap 2.000 lần theo `kepid` cho khoảng tin cậy 95% của F1 **0,9759–0,9882** và AP **0,9962–0,9989**.

| Nhãn thật trên test | Dự đoán 0 | Dự đoán 1 | Ưu tiên theo dõi | Xem thủ công | Gắn cờ nghi giả |
|---|---:|---:|---:|---:|---:|
| CONFIRMED | 530 | 20 | 517 | 26 | 7 |
| FALSE POSITIVE | 14 | 955 | 9 | 51 | 909 |

Tỷ lệ xem thủ công là **77/1.519 (5,07%)**. Tỷ lệ hành tinh đã xác nhận bị gắn cờ là **7/550 (1,27%)**. Ở nhóm SNR ≤ 15,4, hệ thống gắn nhầm 3/76 tín hiệu xác nhận, so với 4/474 ở nhóm SNR cao hơn. JSON chi tiết có tử số và mẫu số của cả bốn cờ `koi_fpflag_*`. Một tín hiệu có thể mang nhiều cờ. [Kết quả test và bootstrap](results/kepler_test_metrics.json)

Chạy lại trong môi trường sạch tái lập kết quả phát triển Kepler. CV gắn cờ đúng 3.538/3.870 tín hiệu giả và gắn nhầm 17/2.198 tín hiệu xác nhận. Trong 1.977 ứng viên, 453 được ưu tiên theo dõi, 629 cần xem thủ công và 895 bị gắn cờ. Mô hình chuyển sang TESS dùng cặp ngưỡng riêng lấy từ OOF Kepler của 8 đặc trưng chung. Trên 2.851 TOI có nhãn, mô hình gắn cờ 276/1.420 tín hiệu lớp 1, gắn nhầm 18/1.431 tín hiệu lớp 0 và đưa **2.128/2.851 (74,64%)** vào diện xem thủ công. Đây là kết quả trên toàn bộ TOI có nhãn, gồm cả các hành tinh đã biết `KP`. Hai danh mục có thể chứa cùng mục tiêu thiên văn. [Kết quả chuyển mô hình](results/kepler_tess_transfer.json)

Bốn hành tinh nhỏ thuộc danh sách ưu tiên quan sát khí quyển rơi vào vùng xem thủ công trong CV Kepler.

| Hành tinh | Chu kỳ (ngày) | SNR | Fold | Điểm | Ngưỡng dưới / trên trong fold |
|---|---:|---:|---:|---:|---:|
| Kepler-452 b | 384,85 | 12,30 | 1 | 0,98828 | 0,03930 / 0,99370 |
| Kepler-441 b | 207,25 | 13,20 | 2 | 0,06081 | 0,06023 / 0,98847 |
| Kepler-186 f | 129,95 | 13,10 | 3 | 0,26121 | 0,07556 / 0,98528 |
| Kepler-1649 b | 8,69 | 9,60 | 1 | 0,30054 | 0,03930 / 0,99370 |

## Phần 2 — Danh sách ưu tiên quan sát khí quyển

Đầu vào là KOI `CONFIRMED` và TOI `CP/KP`, theo trạng thái của danh mục. Cả hai dùng biên Kopparapu, miền nhiệt độ sao 2.600–7.200 K và điều kiện `logg ≥ 4`. Danh sách ưu tiên gồm hành tinh có bán kính danh nghĩa ≤ 1,6 R⊕ trong vùng lạc quan hoặc có ít nhất 50% lượt mô phỏng hợp lệ đạt cả vùng bảo thủ và ngưỡng bán kính đó. Tìm dấu hiệu sinh học cần dữ liệu quan sát khí quyển. [Kopparapu và cộng sự](https://doi.org/10.1088/2041-8205/787/2/L29) · [NASA về quan sát khí quyển](https://science.nasa.gov/blogs/webb/2024/06/05/reconnaissance-of-potentially-habitable-worlds-with-nasas-webb/)

| Chỉ số | Kepler | TESS |
|---|---:|---:|
| Đã xác nhận theo danh mục | 2.748 | 1.431 |
| Đủ điều kiện đánh giá vật lý | 2.618 | 1.285 |
| Có ước lượng sai số | 2.603 | 970 |
| Bán kính ≤ 1,6 R⊕ và trong vùng bảo thủ theo giá trị danh nghĩa | 9 | 1 |
| Danh sách ưu tiên quan sát khí quyển | 12 | 2 |

Mỗi mô phỏng dùng 4.096 lượt với các thanh sai số bất đối xứng. TOI hiện thiếu thanh sai số `pl_insol` trong toàn bộ snapshot. Khi đủ thanh sai số cho bán kính hành tinh, nhiệt độ sao, bán kính sao, `logg` và chu kỳ, bức xạ được lan truyền quanh giá trị TOI theo `S ∝ T_eff^4 R_star^(2/3) g^(-2/3) P^(-4/3)`. Các đầu vào được nhiễu độc lập, và cùng lượt nhiệt độ được dùng để tính biên vùng ở được. Tỷ lệ TESS là ước lượng theo giả định này. Hai mục tiêu TESS `700.02` và `700.04` vào danh sách bằng thông số danh nghĩa và thiếu thanh sai số cần thiết cho mô phỏng. [Kết quả vật lý chi tiết](results/habitability_comparison.json) · [Danh sách mục tiêu](results/atmospheric_targets.csv)

### PCA và KMeans

Log và chuẩn hóa bán kính, bức xạ, nhiệt độ sao. StandardScaler, PCA và KMeans fit trên 2.102 hành tinh `CONFIRMED` đủ điều kiện thuộc train Kepler, sau đó áp dụng cùng phép biến đổi cho cả hai danh mục. K = 2 cho silhouette cao nhất **0,3878** trong K = 2–5. Hai thành phần PCA giải thích **85,48%** phương sai trên tập fit.

| Cụm | Kepler | TESS | Bán kính trung vị Kepler / TESS (R⊕) | Bức xạ trung vị Kepler / TESS (S⊕) | Nhiệt độ sao trung vị Kepler / TESS (K) |
|---|---:|---:|---:|---:|---:|
| 0 | 2.143 | 932 | 2,19 / 10,71 | 115,29 / 342,21 | 5.739 / 5.724 |
| 1 | 475 | 353 | 1,87 / 2,43 | 10,10 / 21,88 | 4.406 / 3.695 |

Cụm 0 nhận bức xạ trung vị lớn hơn và quanh sao nóng hơn. Trong cả hai cụm, TOI có bán kính và bức xạ trung vị lớn hơn KOI. Các con số mô tả mẫu danh mục đã được chọn quan sát. [Tọa độ PCA và cụm](results/habitability_clusters.csv) · [Biểu đồ PCA](results/habitability_pca.png)

## Chạy lại và nghiệm thu

Môi trường xác minh là **Python 3.14.7, Windows x64**, với các phiên bản ghim trong `requirements.txt`. Cả hai snapshot và hai manifest đã lưu trong repo. Chạy từ thư mục gốc.

```bash
python -m pip install -r requirements.txt
python src/create_splits.py data/raw/koi_cumulative_2026-11-25.csv
python src/audit_columns.py
python src/compare_models.py
python src/compare_feature_groups.py
python src/run_kepler_stages.py
python src/evaluate_screening.py transfer
python src/compare_habitability.py
python src/acceptance_catalog.py
python src/acceptance_catalog.py --check
```

Lần đánh giá chính thức đã lưu `frozen_policy.json` bằng lệnh `python src/evaluate_screening.py freeze`, rồi chạy `python src/evaluate_screening.py test` một lần. Lệnh test từ chối ghi đè bản ghi đánh giá hiện có.

[Bảng nghiệm thu](results/acceptance_catalog.csv) có **17.739 dòng**, một dòng cho mỗi cặp `mission` và `object_id`, gồm trạng thái gốc, SHA-256, điểm và nguồn điểm sàng lọc, đánh giá vật lý, cụm và `status_reason`. Lệnh `--check` đối chiếu toàn bộ khóa, nhãn và SHA-256 với hai snapshot, kiểm tra phạm vi đánh giá theo nhãn danh mục và lý do cho các ô trống. [Kế hoạch bàn giao](PLAN.md)
