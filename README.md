# Phát hiện tín hiệu ngoại hành tinh giả trong dữ liệu Kepler

Khi một ngôi sao mờ đi theo chu kỳ, tín hiệu có thể đến từ hành tinh đi qua trước sao, một hệ sao đôi hoặc nhiễu. Đề tài đánh giá hai cách sàng lọc tín hiệu Kepler. Phần 1 dùng các thông số NASA đã trích xuất. Phần 2 dùng hình dạng đường cong ánh sáng.

| Bài toán | Mô hình và đầu vào | Lớp dương | Số tín hiệu | F1 | AP |
|---|---|---|---:|---:|---:|
| [Phần 1 · Kepler KOI](#koi) | XGBoost, 29 đặc trưng dạng bảng | Tín hiệu giả | 1.519 | 0,9825 | 0,9977 |
| [Phần 2 · Kepler DR24](#dr24) | LightGBM, 2.242 đặc trưng đường cong | Ứng viên hành tinh | 2.285 | 0,8804 | 0,9391 |
| [Chuyển từ Kepler sang TESS](#tess) | 8 đặc trưng chung, đã loại sao trùng | FP hoặc FA | 2.738 | 0,7368 | 0,8240 |

**Đọc các điểm số này thế nào?** Khi bỏ nhóm tâm sáng G4, vốn gần với tiêu chí gán nhãn của NASA, F1 kiểm định chéo của phần 1 giảm từ 0,9824 xuống **0,9518** ([chi tiết](#g4)). Trên TESS, quy tắc gán mọi tín hiệu là giả đã đạt F1 **0,6808**, nên mức 0,7368 chỉ hơn mốc này khoảng 0,06 ([chi tiết](#tess-baseline)). Khi huấn luyện lại phần 1 trên Linux, F1 test là 0,9810, vì vậy nên đọc kết quả này là khoảng 0,98.

**Vì sao hai điểm F1 của Kepler khác nhau?** Mỗi phần dùng một danh mục, tập test và lớp dương riêng. Khi [đối chiếu trên cùng 1.084 KOI riêng biệt](#doi-chieu) với tín hiệu giả là lớp dương, mô hình bảng đạt F1 **0,9783** và mô hình đường cong đạt **0,8993**.

Trong phần 1, chính sách sàng lọc gắn cờ 909/969 tín hiệu giả, gắn cờ nhầm 7/550 hành tinh đã xác nhận và chuyển 77 ca cho người đánh giá.

[Kiểm tra kết quả đã lưu](#kiem-tra) · [Rủi ro rò rỉ nhãn](#g4) · [Ghép hai danh mục](#doi-chieu) · [Giải thích phần 2](#dr24-report) · [Chạy trên Modal](#modal) · [Chạy cục bộ](#local) · [Phụ lục khí quyển](#phu-luc)

<a id="koi"></a>

## Phần 1 · Sàng lọc bằng thông số Kepler KOI

### Dữ liệu và nhãn

Mỗi dòng là một tín hiệu. Một sao có thể có nhiều tín hiệu, nên nhóm chia tập theo mã sao `kepid`. Chỉ các dòng KOI có nhãn 0 hoặc 1 được dùng để huấn luyện và đánh giá. Nhóm chấm điểm riêng cho 1.977 ứng viên chưa có kết luận. TESS chỉ dùng để kiểm tra khả năng chuyển mô hình sang kính khác.

| Nhóm sàng lọc | [Kepler KOI](data/raw/koi_cumulative_2026-11-25.csv) · 25/11/2026 | Số dòng | [TESS TOI](data/raw/toi_2026-12-09.csv) · 09/12/2026 | Số dòng |
|---|---|---:|---|---:|
| **0** · Đã xác nhận | `CONFIRMED` | 2.748 | `CP` 822 · `KP` 609 | 1.431 |
| **1** · Tín hiệu giả | `FALSE POSITIVE` | 4.839 | `FP` 1.322 · `FA` 98 | 1.420 |
| Ứng viên | `CANDIDATE` | 1.977 | `PC` 4.828 · `APC` 494 | 5.322 |
| Chưa có nhãn | — | 0 | — | 2 |
| **Tổng cộng** | | **9.564** | | **8.175** |

Hai TOI thiếu nhãn vẫn có điểm trong bảng nghiệm thu và được loại khỏi phép tính chỉ số. Có thể đối chiếu nguồn dữ liệu qua [mã SHA-256 và cách chia KOI](data/splits/cv_folds.json) cùng [thông tin bản TOI](data/raw/toi_snapshot.json).

### Chọn mô hình

`StratifiedGroupKFold` với seed 42 tách 6.068 tín hiệu để phát triển mô hình và 1.519 tín hiệu để kiểm tra cuối cùng. Trong 5 lượt kiểm định chéo, mọi tín hiệu cùng sao ở chung một fold. Mỗi lượt chỉ học cách tiền xử lý từ phần huấn luyện của lượt đó.

| Mô hình | F1 trung bình | AP trung bình |
|---|---:|---:|
| XGBoost | 0,9824 | 0,9968 |
| Random Forest | 0,9767 | 0,9954 |
| SVM | 0,9757 | 0,9957 |
| Logistic Regression | 0,9604 | 0,9917 |
| Dummy | 0,7788 | 0,6378 |

F1 cân bằng độ chính xác của các dự đoán dương và tỷ lệ phát hiện lớp dương. AP (Average Precision) đánh giá cách mô hình xếp hạng tín hiệu qua nhiều ngưỡng. XGBoost có F1 cao nhất. Nhóm khóa cấu hình 800 cây, độ sâu tối đa 6 và tốc độ học 0,1 trước khi đánh giá tập test.

[Xem 5 fold của từng mô hình](results/experiment_a_models.csv) · [Cấu hình và ngưỡng đã khóa](results/frozen_policy.json)

### Độ ổn định khi chia lại dữ liệu

[Script](src/robustness.py) giữ nguyên siêu tham số đã chọn và chia lại 7.587 tín hiệu theo sao với 5 seed × 5 fold, tổng cộng 25 lượt. Chênh lệch F1 được kiểm định theo cặp bằng kiểm định t hiệu chỉnh của Nadeau và Bengio, vì các lượt dùng chung dữ liệu huấn luyện.

| Mô hình | F1 (TB ± ĐLC) | AP trung bình | XGBoost hơn (KTC 95%) | Số lượt hơn |
|---|---:|---:|---:|---:|
| XGBoost | 0,9810 ± 0,0031 | 0,9968 | | |
| Random Forest | 0,9784 ± 0,0025 | 0,9961 | 0,0026 (0,0003–0,0049) | 22/25 |
| SVM RBF | 0,9757 ± 0,0034 | 0,9953 | 0,0053 (0,0021–0,0085) | 25/25 |
| Hồi quy logistic | 0,9614 ± 0,0045 | 0,9919 | 0,0197 (0,0144–0,0250) | 25/25 |
| XGBoost, bỏ nhóm G4 | 0,9532 ± 0,0043 | 0,9894 | 0,0278 (0,0231–0,0326) | 25/25 |

XGBoost và Random Forest gần như tương đương. Trên tập test, chênh lệch là 0,0036 với khoảng tin cậy còn chứa 0 (−0,0005 đến 0,0079). Siêu tham số được chọn trên một phần của chính dữ liệu này, nên các điểm có thể hơi lạc quan. Đường học trong `results/robustness.json` cho thấy từ 60% dữ liệu trở đi F1 chỉ tăng thêm khoảng 0,003.

```powershell
python src/robustness.py
```

### Hiệu chuẩn xác suất

[Script](src/calibration.py) chỉ đọc điểm đã lưu. ECE trên test là 0,0156 ở phần 1 và 0,0391 ở phần 2: cả hai mô hình quá tự tin. Phép hiệu chỉnh Platt khớp trên điểm out-of-fold giảm ECE của phần 1 xuống 0,0076. Phần 2 không lưu điểm validation nên chưa hiệu chỉnh được.

![Biểu đồ hiệu chuẩn](results/report/figures/calibration.png)

```powershell
python src/calibration.py
```

### Một điểm số, hai cách ra quyết định

**Phân loại nhị phân.** Điểm `screening_score` lớn hơn 0,5 được tính là tín hiệu giả. Ma trận dưới đây dùng hàng cho nhãn gốc, cột cho dự đoán.

| Nhãn gốc | Dự đoán đã xác nhận | Dự đoán giả |
|---|---:|---:|
| CONFIRMED | 530 | 20 |
| FALSE POSITIVE | 14 | 955 |

Tập test gồm 1.335 sao. Khi lấy mẫu lại theo sao 2.000 lần, khoảng tin cậy 95% của F1 là **0,9759–0,9882** và của AP là **0,9962–0,9989**. [Chỉ số và khoảng tin cậy](results/kepler_test_metrics.json) · [Điểm từng KOI](results/kepler_test_predictions.csv)

**Sàng lọc để theo dõi.** Nhóm chọn hai ngưỡng trên điểm ngoài fold của tập train, với mục tiêu giữ 99% mỗi lớp khỏi hành động đối nghịch. Điểm dưới 0,0831671953201294 được ưu tiên theo dõi. Điểm trên 0,9855985045433044 bị gắn cờ nghi giả. Khoảng giữa, kể cả hai đầu mút, được chuyển cho người đánh giá.

| Nhóm tín hiệu | Ưu tiên theo dõi | Xem thủ công | Gắn cờ nghi giả |
|---|---:|---:|---:|
| CONFIRMED · test | 517 | 26 | 7 |
| FALSE POSITIVE · test | 9 | 51 | 909 |
| CANDIDATE · chưa có nhãn kết luận | 453 | 629 | 895 |

Vì ngưỡng gắn cờ cao hơn 0,5, chỉ **7 trong 20** hành tinh bị phân loại sai nhận cờ nghi giả. Tỷ lệ xem thủ công trên test là **77/1.519 (5,07%)**. Các hành động với ứng viên chưa có nhãn chỉ thể hiện thứ tự ưu tiên quan sát. [Danh sách ứng viên và kết quả ngoài fold](results/kepler_two_stage_summary.json)

![Số tín hiệu Kepler theo nhãn gốc và ba hành động sàng lọc](results/report/figures/action_breakdown_test.png)

<a id="tess"></a>

### Chuyển mô hình từ Kepler sang TESS

**Khoảng ba phần tư tín hiệu TESS cần xem thủ công** khi áp dụng các ngưỡng học trên Kepler. Để hiểu mức giảm hiệu năng, trước tiên có thể so sánh các bộ đặc trưng trên cùng tập Kepler, sau đó so sánh hai kính với cùng 8 đặc trưng.

| Đánh giá | Số dòng | F1 | AP |
|---|---:|---:|---:|
| CV Kepler, đầy đủ G1–G4 | 6.068 | 0,9824 ± 0,0031 | 0,9968 |
| CV Kepler, G1–G3 | 6.068 | 0,9518 | 0,9889 |
| CV Kepler, 8 đặc trưng chung | 6.068 | 0,9226 | 0,9778 |
| Test Kepler, đầy đủ G1–G4 | 1.519 | 0,9825 | 0,9977 |
| Kepler → TESS, 8 đặc trưng chung, mọi TOI có nhãn | 2.851 | 0,7313 | 0,8158 |
| Kepler → TESS, bỏ 113 TOI nằm trên sao KOI | 2.738 | 0,7368 | 0,8240 |

Từ 29 xuống 8 đặc trưng, tỷ lệ xem thủ công trong kiểm định chéo Kepler tăng từ 432/6.068 (7,12%) lên 2.770/6.068 (45,65%). Trên TESS sau khi loại sao trùng, tỷ lệ này là **2.041/2.738 (74,54%)** và chỉ 275/1.413 tín hiệu giả bị gắn cờ. Muốn áp dụng trên TESS cần đánh giá lại ngưỡng bằng dữ liệu TESS có nhãn.

<a id="tess-baseline"></a>

**So với mốc đơn giản và khi chỉnh ngưỡng trên TESS.** Bảng dưới dùng 2.738 TOI có nhãn sau khi loại sao trùng, trong đó 51,61% là lớp dương. [Script](src/tess_baseline.py) chỉ đọc điểm đã lưu, không huấn luyện lại mô hình. Ngưỡng TESS được chọn trên 4 phần và chấm trên phần còn lại, chia theo sao (`tid`), nên không TOI nào tự chọn ngưỡng cho mình.

| Cách dự đoán | F1 | Tỷ lệ xem thủ công |
|---|---:|---:|
| Gán mọi tín hiệu là giả | 0,6808 | — |
| Ngưỡng Kepler | 0,7368 | 74,54% |
| Ngưỡng chỉnh trên TESS, kiểm định chéo | 0,7560 | 88,24% |

Mức tăng F1 của ngưỡng Kepler so với mốc có khoảng tin cậy 95% là 0,034–0,077. Chỉnh ngưỡng trên TESS tăng thêm 0,006–0,032. Khi vẫn đòi giữ 99% mỗi lớp, tỷ lệ xem thủ công lại tăng lên 88,24%. Chỉnh ngưỡng vì thế chưa đủ. AP 0,8240 không đổi theo ngưỡng, nên muốn sàng lọc tốt hơn cần huấn luyện có dữ liệu TESS hoặc thêm đặc trưng. [Kết quả đầy đủ](results/tess_baseline.json)

```bash
python src/tess_baseline.py
```

<details>
<summary>8 đặc trưng chung, cách loại sao trùng và kết quả trên toàn bộ TESS</summary>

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

[Đối chiếu tọa độ](results/tess_kepler_overlap.csv) trong bán kính 5″ cho thấy 123 TOI nằm trên sao của KOI, trong đó 113 TOI có nhãn. Có 105 trường hợp khớp cả chu kỳ trong sai số 1%. Nhóm dùng mẫu đã loại 113 TOI có nhãn làm kết quả chuyển miền chính.

Mô hình 8 đặc trưng có cặp ngưỡng riêng học trên Kepler. Khi tính cả sao trùng, mô hình gắn cờ 276/1.420 ca lớp 1, gắn nhầm 18/1.431 ca lớp 0 và chuyển 2.128/2.851 ca (74,64%) sang xem thủ công. [Kết quả chuyển miền](results/kepler_tess_transfer.json)

</details>

### Giải thích mô hình và phân tích lỗi

Bán kính hành tinh (`koi_prad`) đứng đầu cả theo SHAP và mức giảm AP khi hoán vị. Hai trong bốn đặc trưng đứng đầu là phép đo độ lệch tâm sáng. SHAP mô tả đóng góp vào dự đoán của mô hình, chưa đủ để xác định nguyên nhân vật lý của một tín hiệu.

| Nhóm | Đặc trưng | Số cột | Tỷ trọng SHAP |
|---|---|---:|---:|
| G1 | Quá cảnh | 9 | 31,8% |
| G2 | Ngôi sao | 6 | 11,0% |
| G3 | Hành tinh suy ra từ quan sát | 7 | 26,7% |
| G4 | Tâm sáng và điểm ảnh | 7 | 30,5% |

Tỷ trọng bằng tổng giá trị SHAP tuyệt đối trung bình trong nhóm chia cho tổng của cả 29 cột. [Danh sách đặc trưng](src/config.py) · [Tỷ trọng gốc](results/report/group_importance.csv)

<details>
<summary>10 đặc trưng đứng đầu theo TreeSHAP và mức giảm AP khi hoán vị</summary>

TreeSHAP dùng cả 29 cột sau bước lọc và biến đổi `log1p` của pipeline. XGBoost xử lý trực tiếp giá trị thiếu. SHAP dương đẩy log-odds về lớp giả, SHAP âm đẩy về lớp đã xác nhận. Bảng xếp theo trung bình trị tuyệt đối trên tập kiểm tra. Cột cuối đo mức giảm AP trung bình khi hoán vị từng cột đầu vào 20 lần với seed 42. [Đủ 29 cột và độ lệch chuẩn](results/report/feature_importance.csv)

| Đặc trưng | Nhóm | Trung bình trị tuyệt đối SHAP | Mức giảm AP |
|---|---|---:|---:|
| `koi_prad` | G3 | 1.9744439878941829 | 0.009732540281660318 |
| `koi_dikco_msky` | G4 | 1.8148269419612915 | 0.005935293560381694 |
| `koi_max_mult_ev` | G1 | 1.1638486211574708 | 0.003461101494693852 |
| `koi_dicco_msky` | G4 | 1.1427717517639575 | 0.0010820312628488649 |
| `koi_ror` | G1 | 0.8393874120738521 | 0.0012632285551495482 |
| `koi_dor` | G3 | 0.655513305096857 | 0.0010402708886352585 |
| `koi_max_sngle_ev` | G1 | 0.6452921124843793 | 0.0007545568964996474 |
| `koi_model_snr` | G1 | 0.6350786949140329 | 0.000612421281220471 |
| `koi_smet` | G2 | 0.6294619042045143 | 6.643345233827702e-05 |
| `koi_srho` | G3 | 0.6080189260347287 | 0.0005562694536081214 |

</details>

<a id="g4"></a>

#### Nguy cơ rò rỉ nhãn gián tiếp từ G4 và dữ liệu thiếu

**Mô hình có thể học lại một phần quy trình sàng lọc của Kepler.** [Pipeline](src/pipeline.py) sử dụng giá trị đo và giữ lại các ô thiếu cho XGBoost xử lý. Nhóm đã loại `koi_score`, `koi_pdisposition`, `koi_fpflag_*`, tên hành tinh và metadata xử lý. Tuy nhiên, [quy trình kiểm tra tâm sáng của Kepler](https://exoplanetarchive.ipac.caltech.edu/docs/KSCI-19115-001.pdf#page=14) cũng dựa vào độ lệch tâm sáng và độ bất định của phép đo.

Trên tập train, tần suất thiếu dữ liệu khác nhau rõ rệt giữa hai lớp. Trong 232 ca thiếu cả G4, **224 ca (96,55%) là tín hiệu giả**.

| Tình trạng G4 trên tập train | CONFIRMED (2.198) | FALSE POSITIVE (3.870) |
|---|---:|---:|
| Thiếu ít nhất một cột | 117 (5,32%) | 789 (20,39%) |
| Thiếu cả bảy cột | 8 (0,36%) | 224 (5,79%) |

Khi thêm G4, F1 trung bình qua 5 fold tăng từ 0,9518 lên 0,9824. [Thí nghiệm này](results/experiment_b_features.csv) chưa tách được phần cải thiện nhờ giá trị đo và phần nhờ dấu vết xử lý. [Danh mục tích lũy của NASA](https://exoplanetarchive.ipac.caltech.edu/docs/PurposeOfKOITable.html) có thể lấy nhãn và thông số từ các đợt khác nhau. Chưa có đủ dữ liệu về thời điểm từng phép đo sẵn sàng để khẳng định hoặc loại trừ rò rỉ nhãn.

<details>
<summary>Đối chiếu với cờ tâm sáng trên 6.068 dòng train</summary>

**Mối liên hệ với cờ lệch tâm sáng.** Phân tích chỉ dùng 6.068 dòng thuộc `train_indices` trong [split cố định](data/splits/cv_folds.json). Trong 3.870 ca `FALSE POSITIVE`, có 1.507 ca (38,94%) mang cờ `koi_fpflag_co`. Trong đó, 410 ca chỉ có cờ này trong bốn cờ `koi_fpflag_*`. Không có ca nào trong 2.198 ca `CONFIRMED` mang cờ này.

Để kiểm tra mức liên hệ, nhóm dùng trực tiếp từng độ lệch làm điểm xếp hạng, bỏ các dòng thiếu phép đo tương ứng. Hai cột dưới đây trả lời hai câu hỏi khác nhau và không cần huấn luyện thêm mô hình.

| Đặc trưng | AUC phân biệt có và không có cờ tâm sáng trong các ca giả | AUC phân biệt giả và thật khi chỉ xét các ca không có cờ tâm sáng |
|---|---:|---:|
| `koi_dikco_msky` | 0,9092 (3.505 ca) | 0,5106 (4.310 ca) |
| `koi_dicco_msky` | 0,8772 (3.491 ca) | 0,5243 (4.301 ca) |

Hai độ lệch phân biệt khá rõ các ca giả có cờ tâm sáng. Khi chỉ xét những ca không có cờ này, AUC của từng độ lệch gần 0,5. Kết quả cho thấy hai phép đo liên hệ chặt với một tiêu chí sàng lọc cụ thể. Các AUC này không đo hiệu năng của XGBoost.

Trong 232 ca thiếu cả G4, 221 ca cũng thiếu mã đợt xử lý `koi_tce_delivname`. Khi chỉ xét `q1_q17_dr25_tce`, ít nhất một cột G4 bị thiếu ở 17,01% tín hiệu giả và 4,99% hành tinh đã xác nhận.

</details>

#### Những tín hiệu cần xem lại

Ở nhóm có tỷ số tín hiệu trên nhiễu (SNR) ≤ 15,4, mô hình gắn cờ nhầm 3/76 hành tinh đã xác nhận. Ở nhóm SNR cao hơn, con số này là 4/474. Hai trong ba ca SNR thấp bị gắn nhầm thiếu toàn bộ G4.

Trong 5 tín hiệu giả được ưu tiên có điểm thấp nhất, `koi_dikco_msky` đều có đóng góp âm mạnh nhất. Độ lệch nhỏ chưa đủ để xác nhận tín hiệu xuất phát từ sao mục tiêu.

<details>
<summary>15 KOI và ba đặc trưng ảnh hưởng mạnh nhất theo mỗi chiều</summary>

Bảng gồm 7 ca gắn cờ nhầm, 5 trong 9 ca giả được ưu tiên và 3 trong 77 ca xem thủ công có điểm gần 0,5 nhất. Dấu “—” cho biết không có quy tắc ghi chú nào khớp.

| KOI và nhãn gốc | Điểm và hành động | Đẩy về phía giả (top 3) | Đẩy về phía thật (top 3) | Ghi chú |
|---|---|---|---|---|
| K00846.01<br>CONFIRMED | 0.994782<br>Gắn cờ | koi_ror (+2.69);<br>koi_smet (+2.07);<br>koi_max_sngle_ev (+1.95) | koi_dikco_msky (-1.29);<br>koi_srho (-1.05);<br>koi_model_snr (-0.73) | — |
| K01102.03<br>CONFIRMED | 0.997658<br>Gắn cờ | koi_prad (+5.54);<br>koi_ror (+1.84);<br>koi_fwm_prao (+1.00) | koi_dikco_msky (-0.68);<br>koi_max_mult_ev (-0.67);<br>koi_max_sngle_ev (-0.66) | Bán kính > 15 R⊕ |
| K01800.01<br>CONFIRMED | 0.998084<br>Gắn cờ | koi_prad (+3.64);<br>koi_ror (+2.06);<br>koi_impact (+1.47) | koi_dicco_msky (-1.01);<br>koi_model_snr (-0.69);<br>koi_max_mult_ev (-0.65) | Bán kính > 15 R⊕ |
| K04772.02<br>CONFIRMED | 0.999886<br>Gắn cờ | koi_model_snr (+2.48);<br>koi_smet (+2.19);<br>koi_dikco_msky (+1.72) | koi_prad (-0.84);<br>koi_fwm_stat_sig (-0.45);<br>koi_depth (-0.31) | SNR ≤ 15.4, Thiếu 7 cột G4 |
| K00279.03<br>CONFIRMED | 0.988388<br>Gắn cờ | koi_max_mult_ev (+6.17);<br>koi_model_snr (+2.49);<br>koi_smass (+0.77) | koi_smet (-1.13);<br>koi_prad (-0.94);<br>koi_max_sngle_ev (-0.75) | SNR ≤ 15.4 |
| K01681.02<br>CONFIRMED | 0.998431<br>Gắn cờ | koi_dor (+2.48);<br>koi_dicco_msky (+1.69);<br>koi_dikco_msky (+1.47) | koi_max_sngle_ev (-0.48);<br>koi_insol (-0.44);<br>koi_slogg (-0.40) | — |
| K03184.02<br>CONFIRMED | 0.998123<br>Gắn cờ | koi_model_snr (+2.53);<br>koi_max_mult_ev (+1.66);<br>koi_dikco_msky (+1.53) | koi_prad (-0.90);<br>koi_fwm_stat_sig (-0.39);<br>koi_incl (-0.39) | SNR ≤ 15.4, Thiếu 7 cột G4 |
| K01390.01<br>FALSE POSITIVE | 0.0007702<br>Theo dõi | koi_depth (+0.54);<br>koi_max_sngle_ev (+0.43);<br>koi_period (+0.42) | koi_dikco_msky (-1.64);<br>koi_smet (-1.56);<br>koi_srho (-1.06) | — |
| K00242.01<br>FALSE POSITIVE | 0.00129204<br>Theo dõi | koi_fwm_prao (+0.53);<br>koi_kepmag (+0.51);<br>koi_fwm_stat_sig (+0.50) | koi_dikco_msky (-2.00);<br>koi_smet (-1.59);<br>koi_model_snr (-1.27) | — |
| K00081.01<br>FALSE POSITIVE | 0.00186011<br>Theo dõi | koi_steff (+1.41);<br>koi_smass (+0.82);<br>koi_fwm_sdeco (+0.63) | koi_dikco_msky (-1.47);<br>koi_smet (-1.43);<br>koi_model_snr (-1.30) | — |
| K02306.01<br>FALSE POSITIVE | 0.00786969<br>Theo dõi | koi_dor (+1.28);<br>koi_period (+1.02);<br>koi_kepmag (+0.55) | koi_dikco_msky (-1.80);<br>koi_prad (-1.58);<br>koi_srho (-1.12) | — |
| K05361.01<br>FALSE POSITIVE | 0.00907222<br>Theo dõi | koi_max_mult_ev (+1.86);<br>koi_steff (+1.33);<br>koi_smass (+1.11) | koi_dikco_msky (-1.42);<br>koi_prad (-1.37);<br>koi_max_sngle_ev (-1.06) | SNR ≤ 15.4, Thiếu 2 cột G4 |
| K03230.01<br>FALSE POSITIVE | 0.500817<br>Xem thủ công | koi_dor (+3.87);<br>koi_duration (+2.09);<br>koi_srho (+0.92) | koi_prad (-1.05);<br>koi_max_mult_ev (-0.96);<br>koi_dikco_msky (-0.76) | Thiếu 2 cột G4 |
| K07362.01<br>FALSE POSITIVE | 0.508999<br>Xem thủ công | koi_dor (+3.09);<br>koi_insol (+1.28);<br>koi_steff (+1.17) | koi_dikco_msky (-1.58);<br>koi_smet (-1.08);<br>koi_max_mult_ev (-1.01) | — |
| K00961.03<br>CONFIRMED | 0.482767<br>Xem thủ công | koi_dikco_msky (+3.92);<br>koi_smet (+1.36);<br>koi_period (+0.47) | koi_prad (-1.42);<br>koi_max_mult_ev (-1.11);<br>koi_dicco_msky (-1.02) | — |

[Bảng SHAP hai chiều](results/report/error_cases.md) · [CSV gồm ba đóng góp mạnh nhất mỗi chiều, giá trị gốc và cả bảy cột G4](results/report/error_cases.csv)

</details>

<details>
<summary>10 hình báo cáo và cách tạo lại phần giải thích</summary>

- Phân loại nhị phân tại Kepler — [Precision–Recall](results/report/figures/pr_curve_test.png), [ROC](results/report/figures/roc_curve_test.png), [ma trận nhầm lẫn](results/report/figures/confusion_test.png).
- Sàng lọc theo hai ngưỡng — [ba hành động](results/report/figures/action_breakdown_test.png), [phân bố điểm](results/report/figures/score_hist_test.png).
- Kiểm định chéo — [năm mô hình](results/report/figures/model_comparison.png), [các tổ hợp đặc trưng](results/report/figures/feature_group_ablation.png).
- Giải thích — [15 đặc trưng theo SHAP](results/report/figures/shap_summary.png), [tỷ trọng bốn nhóm](results/report/figures/group_importance.png).
- Chuyển miền — [Kepler và hai mẫu TESS](results/report/figures/tess_transfer.png). Cần lưu ý cả số đặc trưng và kính quan sát đều thay đổi giữa Kepler và TESS.

Các lệnh sau ghi lại tệp báo cáo. Chỉ chạy trên một bản sao dùng cho tái lập nếu cần tạo lại hình. Để kiểm tra dữ liệu đã lưu, dùng [lệnh nghiệm thu](#kiem-tra).

```bash
python src/explain_model.py
python src/error_cases.py
python src/make_figures.py
```

Script đầu fit lại XGBoost trên 6.068 dòng train với cấu hình đã khóa và một luồng. Trên Windows, Python 3.14.10, sai số tuyệt đối tối đa so với 1.519 điểm đã lưu là **0.0** (dung sai 1e-6). Trên Linux x64, Python 3.14.6 với cùng phiên bản thư viện, điểm không trùng hoàn toàn: sai số lớn nhất là 0,44, có 5/1.519 tín hiệu đổi nhãn ở ngưỡng 0,5, F1 là 0,9810 và AP là 0,9979. Nguyên nhân chưa được xác định. Script chỉ lưu dữ liệu giải thích. Hai script sau đọc lại [giá trị SHAP theo KOI](results/report/shap_test.npz), điểm và hành động đã công bố. [Thông số và phiên bản thư viện](results/report/explain_summary.json)

</details>

<a id="dr24"></a>

## Phần 2 · Phân loại TCE bằng đường cong ánh sáng

Một TCE (*Threshold Crossing Event*) là tín hiệu vượt ngưỡng phát hiện của Kepler. Mục tiêu là nhận ra tín hiệu có hình dạng phù hợp với một ứng viên hành tinh. Nhãn `PC` chỉ thể hiện trạng thái ứng viên, chưa đủ để xác nhận hành tinh.

### Kết quả test

**LightGBM nhận ra 578 trong 653 ứng viên** trên tập test gồm 2.285 tín hiệu của 1.465 sao. Mô hình bỏ sót 75 ứng viên và chọn nhầm 82 tín hiệu khác. F1 của lớp PC đạt **0,8804**, với khoảng tin cậy 95% từ 0,8585 đến 0,8996.

| Chỉ số | Validation | Test |
|---|---:|---:|
| F1 lớp PC | 0,9140 | 0,8804 |
| Precision | 0,8974 | 0,8758 |
| Recall | 0,9313 | 0,8851 |
| Accuracy | 0,9632 | 0,9313 |
| Balanced accuracy | 0,9515 | 0,9175 |
| AP | 0,9505 | 0,9391 |
| ROC-AUC | 0,9850 | 0,9789 |

[Chỉ số test và khoảng tin cậy](results/lightcurve/test_metrics.json) · [Cấu hình và điểm validation](results/lightcurve/frozen_policy.json) · [Dự đoán từng tín hiệu](results/lightcurve/test_predictions.csv)

### Mô hình nhầm ở đâu?

Bảng dưới tách lớp âm thành hai nhóm theo [nhãn gốc DR24](https://exoplanetarchive.ipac.caltech.edu/docs/API_tce_columns.html). Mô hình chỉ dự đoán hai lớp, với `PC = 1` và `AFP/NTP = 0`.

| Nhãn gốc trên test | Dự đoán PC | Dự đoán AFP/NTP | Tổng |
|---|---:|---:|---:|
| PC · Ứng viên hành tinh | 578 | 75 | 653 |
| AFP · Tín hiệu giả có nguồn gốc thiên văn | 80 | 1.282 | 1.362 |
| NTP · Hiện tượng không phải quá cảnh | 2 | 268 | 270 |
| **Tổng** | **660** | **1.625** | **2.285** |

Trong 82 tín hiệu bị nhận nhầm là ứng viên, **80 thuộc nhóm AFP**. Ngay cả khi tính theo số mẫu từng nhóm, tỷ lệ bị nhận nhầm ở AFP vẫn cao hơn NTP (5,9% so với 0,7%).

### Dữ liệu và cách chia tập

Nhóm ghép thời điểm quá cảnh từ [bảng NASA Q1–Q17 DR24](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html) (`q1_q17_dr24_tce`) với chuỗi độ sáng từ [MAST](https://archive.stsci.edu/missions/kepler/lightcurves/). Trong 20.367 TCE, có 4.630 dòng `UNK` không dùng để học hoặc đánh giá.

[Nhật ký xử lý](results/lightcurve/manifest.json) ghi nhận đủ 15.737 tín hiệu có nhãn trên 9.865 sao đầu vào. Trong lần chạy đã khóa, lỗi kích thước mảng khi xử lý đường cong khiến 194 tín hiệu trên 92 sao bị loại, gồm 186 AFP, 7 NTP và 1 PC. Các mẫu bị loại tập trung ở nhóm AFP nên kết quả có thể chịu ảnh hưởng của thiên lệch chọn mẫu.

| Tập | TCE | Sao | PC | Tỷ lệ PC |
|---|---:|---:|---:|---:|
| Train | 11.871 | 7.428 | 2.655 | 22,37% |
| Validation | 1.387 | 880 | 291 | 20,98% |
| Test | 2.285 | 1.465 | 653 | 28,58% |
| **Tổng** | **15.543** | **9.773** | **3.599** | **23,16%** |

[Chương trình chia tập](src/lightcurve/make_split.py) giữ mọi tín hiệu của cùng một sao trong một tập duy nhất, với seed 123. Sao thuộc test phần 1 đi vào test phần 2. Sao thuộc train phần 1 được chia 90/10 cho train và validation. Các sao còn lại được chia 80/10/10 cho train, validation và test.

Hai notebook cũ từng dùng 15.532 và 15.737 mẫu. Lần chạy này dùng duy nhất một NPZ chứa 15.543 mẫu. [Bước gộp](src/lightcurve/merge.py) đối chiếu chu kỳ với CSV và lưu `tce_period`. Các tệp kết quả ghi SHA-256 để đối chiếu với NPZ và [bản chia tập](data/splits/lightcurve_split.json) đã [lưu mã băm](data/splits/lightcurve_split.sha256).

<a id="transit"></a>

### Thử thêm độ sâu, chu kỳ và thời lượng quá cảnh

Các bảng khác của phần 2 trong README này đến từ lần chạy đã khóa với 2.242 đặc trưng. Code hiện tại có thêm hai thay đổi, được đo riêng trên dữ liệu tải lại từ MAST.

- **Thêm ba đặc trưng quá cảnh.** Mỗi chuỗi được chia cho độ sâu của ô thấp nhất, nên mô hình cũ không biết quá cảnh sâu bao nhiêu. Tiền xử lý nay lưu `transit_depth` (ppm). Mô hình mới nhận thêm log₁₀ của độ sâu, chu kỳ và thời lượng, tổng cộng 2.245 đặc trưng.
- **Xử lý lỗi kích thước mảng.** Lỗi `could not broadcast input array` của `pydl` ở một khoảng nút spline từng loại cả ngôi sao. Code nay chỉ bỏ khoảng nút đó và thử các khoảng còn lại. Nhờ vậy cả **15.737 tín hiệu trên 9.865 sao** đều được giữ, gồm 194 tín hiệu từng bị loại.

Bảng dưới so bốn phiên bản trên cùng 2.285 tín hiệu test đã công bố. Cấu hình LightGBM giữ nguyên, ngưỡng chọn trên validation. Mỗi phiên bản được huấn luyện 5 lần với seed khác nhau.

| Đầu vào | Tín hiệu train | F1 trung bình | F1 thấp nhất–cao nhất | AP trung bình | Recall trung bình |
|---|---:|---:|---:|---:|---:|
| Chỉ đường cong | 11.871 | 0,8818 | 0,8771–0,8849 | 0,9418 | 0,9087 |
| Đường cong và quá cảnh | 11.871 | **0,8900** | 0,8846–0,8935 | 0,9452 | 0,9271 |
| Chỉ đường cong, thêm sao được cứu lại | 12.026 | 0,8794 | 0,8755–0,8842 | 0,9411 | 0,9047 |
| Đường cong và quá cảnh, thêm sao được cứu lại | 12.026 | 0,8883 | 0,8823–0,8914 | 0,9461 | 0,9078 |

**Ba đặc trưng mới giúp tăng nhẹ, nhưng chưa đủ để kết luận chắc chắn.** F1 trung bình tăng khoảng 0,008. Ở lần huấn luyện đầu tiên, khoảng tin cậy 95% của mức tăng F1 khi lấy mẫu lại theo sao là −0,004 đến 0,019, nên vẫn chứa 0. Thêm 155 tín hiệu được cứu lại vào train không cải thiện F1. Mức F1 0,8818 của phiên bản chỉ dùng đường cong gần với 0,8804 đã công bố, dù điểm từng tín hiệu không trùng hoàn toàn.

Tập test này đã được chấm trước đó, nên bảng chỉ dùng để so các phiên bản. Kết quả chính thức của phần 2 vẫn là F1 0,8804. [Kết quả đầy đủ](results/lightcurve/compare_transit.json) · [Script](src/lightcurve/compare_transit.py)

```bash
python src/lightcurve/compare_transit.py --npz .deps/transit/views.npz --results-dir .deps/transit/results
```

NPZ cho lần đo này được tạo từ các tệp FITS trên kho AWS công khai của MAST (`s3://stpubdata/kepler/public/lightcurves/`). Các vòng lặp Python của `pydl` được thay bằng bản biên dịch để chạy nhanh hơn. Trên 24 sao thử, hai cách cho chuỗi lệch nhau tối đa 6e-8.

NPZ cũ không có `transit_depth` vẫn chạy với 2.242 đặc trưng. Khi tạo NPZ mới, dùng `--work-dir`, `--npz` và `--results-dir` mới. Trên Modal cần một Volume mới.

Bước làm phẳng vẫn chưa che các điểm trong quá cảnh khi khớp spline, nên có thể làm nông các quá cảnh dài. Mức ảnh hưởng chưa được đo.

### Từ đường cong đến mô hình đã khóa

1. [Tiền xử lý](src/lightcurve/preprocess.py) đọc `TIME` và `PDCSAP_FLUX` từ FITS, loại xu hướng bằng spline, gấp chuỗi theo chu kỳ và tính trung vị theo từng ô.
2. [Trích đặc trưng](src/lightcurve/features.py) giữ 2.001 điểm toàn chu kỳ, 201 điểm quanh quá cảnh và thêm 40 thống kê. Mỗi mẫu có 2.242 đặc trưng. Chỉ tập train được bổ sung bản đảo chiều của hai chuỗi, tăng lên 23.742 mẫu.
3. [LazyPredict](results/lightcurve/lazypredict_models.csv) thử 32 mô hình trên train và validation. Có 24 mô hình trả đủ chỉ số, 5 mô hình lỗi khi huấn luyện, 2 mô hình trả điểm không hữu hạn và 1 mô hình thiếu điểm liên tục. F1 được tính riêng cho PC.
4. [FLAML](src/lightcurve/select_model.py) thử XGBoost, LightGBM, Ridge, RidgeCV và LDA trên 8 lõi CPU trong ngân sách 10.800 giây. Trong [527 lượt thử](results/lightcurve/validation_leaderboard.csv), LightGBM đạt F1 validation cao nhất với ngưỡng 0,486814 (làm tròn). Nếu nhiều ngưỡng cùng điểm, chương trình ưu tiên ngưỡng gần 0,5 nhất rồi ngưỡng lớn hơn.
5. [Đánh giá](src/lightcurve/evaluate_test.py) kiểm tra phiên bản và mã băm, huấn luyện lại cấu hình đã khóa chỉ trên train đã tăng cường rồi chấm test một lần. Khoảng tin cậy của cả phần test và đối chiếu dùng 1.000 lần lấy mẫu bootstrap theo sao, seed 123.

<a id="doi-chieu"></a>

### Đối chiếu hai phần trên cùng tín hiệu

[Chương trình đối chiếu](src/lightcurve/compare_part1.py) đọc dự đoán đã lưu của hai tập test. Cả hai mô hình được đánh giá theo nhãn KOI với **FALSE POSITIVE là lớp dương**. Điểm phần 1 là `screening_score`, điểm phần 2 là `1 − p_planet`. Cả hai dùng quy tắc điểm lớn hơn 0,5 thì dự đoán giả.

| Mô hình | F1 tín hiệu giả | Khoảng tin cậy 95% của F1 | AP | ROC-AUC |
|---|---:|---:|---:|---:|
| Phần 1 · XGBoost dạng bảng | 0,9783 | 0,9691–0,9858 | 0,9970 | 0,9966 |
| Phần 2 · LightGBM đường cong | 0,8993 | 0,8798–0,9160 | 0,9689 | 0,9652 |

[Bảng đối chiếu](results/lightcurve/compare_part1.csv) có **1.084 KOI riêng biệt trên 933 sao**, gồm 551 tín hiệu giả (50,83%) và 533 hành tinh đã xác nhận. Hai mô hình [bất đồng ở 118 KOI](results/lightcurve/compare_part1.json). Trong số đó, mô hình bảng khớp nhãn KOI ở 101 trường hợp và mô hình đường cong khớp ở 17 trường hợp. Phần 2 học từ nhãn DR24 nên chênh lệch có thể phản ánh cả nhãn huấn luyện lẫn dữ liệu đầu vào.

**Mỗi KOI chỉ được tính một lần.** Hai tín hiệu phải cùng `kepid` và thỏa `abs(koi_period / tce_period - 1) <= 0.01`. Chương trình ưu tiên 1.057 cặp khớp số thứ tự (`match_by=number`) và loại 58 cặp trùng số thứ tự nhưng lệch chu kỳ quá 1%. Với KOI chưa ghép, chỉ giữ cặp theo chu kỳ nếu trên cùng sao có đúng một TCE phù hợp và TCE đó cũng chỉ khớp một KOI. Có 27 cặp như vậy (`match_by=period`).

**Ảnh hưởng của việc ghép trùng.** Trong 1.290 cặp ban đầu, 190 KOI đã khớp số thứ tự còn được ghép thêm theo chu kỳ. Cả 206 dòng dư đều thuộc lớp tín hiệu giả. Loại các dòng này giúp mỗi KOI có cùng trọng số. Điểm test riêng của hai phần giữ nguyên.

<a id="dr24-report"></a>

## Phần 2: Giải thích mô hình và phân tích lỗi

**LightGBM dùng thông tin ở đâu trên đường cong?** Các điểm toàn chu kỳ chiếm 61,6% tổng độ lớn SHAP. Tuy nhiên, khi hoán vị cả nhóm, làm xáo trộn 201 điểm quanh quá cảnh khiến AP giảm nhiều nhất. Hai phép đo trả lời hai câu hỏi khác nhau. Tổng SHAP cộng đóng góp của từng cột nên chịu ảnh hưởng của số cột trong nhóm. Hoán vị đo mức giảm khả năng xếp hạng khi các giá trị của nhóm được chuyển sang tín hiệu khác.

| Nhóm | Số cột | Tỷ trọng SHAP | Mức giảm AP trung bình ± độ lệch chuẩn |
|---|---:|---:|---:|
| `global_raw` | 2001 | 61.6% | 0.137158 ± 0.006090 |
| `local_raw` | 201 | 18.6% | 0.158978 ± 0.014393 |
| `local_stats` | 15 | 13.0% | 0.095991 ± 0.010224 |
| `local_center` | 10 | 3.9% | 0.009866 ± 0.004060 |
| `global_stats` | 15 | 3.0% | 0.008267 ± 0.001352 |

[Tỷ trọng theo nhóm](results/lightcurve/report/group_importance.csv) dùng tổng trung bình trị tuyệt đối SHAP trên 2.285 TCE test. Mỗi lần hoán vị dùng cùng một thứ tự dòng cho mọi cột trong nhóm, giữ các nhóm khác cố định. Mỗi nhóm được thử 10 lần với seed 123. Các nhóm có chung nguồn dữ liệu nên mức giảm AP không cộng được với nhau.

Trong [30 đặc trưng đứng đầu](results/lightcurve/report/feature_importance_top30.csv), năm cột quan trọng nhất là độ lệch chuẩn cục bộ (`local_std`), phân vị 25% (`local_q25`), trung bình 15 ô giữa (`center_15_mean`), tỷ lệ ô cục bộ dưới −0,1 (`local_below_neg_0.1`) và ô giữa toàn chu kỳ (`global_bin_1000`). Chỉ số ô bắt đầu từ 0. Trên hình dưới, trục cục bộ được chuẩn hóa theo từng cửa sổ nên cùng một vị trí có thể ứng với số giờ khác nhau giữa các sao.

![SHAP theo pha toàn chu kỳ và vị trí quanh quá cảnh](results/lightcurve/report/figures/shap_by_phase.png)

### Kiểm tra 13 trường hợp

Năm PC bị bỏ sót được chọn theo điểm thấp nhất. Năm tín hiệu bị nhận nhầm là PC có điểm cao nhất đều thuộc AFP. Ba ca gần ngưỡng nhất gồm hai dự đoán đúng và một AFP bị nhận nhầm. Các ví dụ được chọn có chủ đích nên không đại diện cho tỷ lệ lỗi chung.

Bảng rút gọn giữ cột SHAP mạnh nhất theo mỗi chiều. Giá trị có dấu đo đóng góp vào log-odds của PC. [Bảng đầy đủ](results/lightcurve/report/error_cases.md) ghi ba cột mỗi chiều, chu kỳ, mã sao, ghi chú theo quy tắc và thông tin phần 1 khi ghép được KOI. [CSV](results/lightcurve/report/error_cases.csv) giữ nguyên độ chính xác của điểm.

| Nhóm | TCE | Nhãn DR24 | p(PC) | Đẩy về PC | Đẩy về AFP/NTP |
|---|---|---|---:|---|---|
| Bỏ sót PC | `007434875_02` | PC | 0.000091 | `global_below_neg_0.5 (+0.64)` | `center_15_mean (-1.62)` |
| Bỏ sót PC | `010676927_01` | PC | 0.000173 | `local_std (+0.97)` | `local_bin_115 (-0.47)` |
| Bỏ sót PC | `009473078_01` | PC | 0.001928 | `local_std (+0.91)` | `center_61_mean (-0.54)` |
| Bỏ sót PC | `010555365_01` | PC | 0.002255 | `local_std (+0.94)` | `global_mean (-0.99)` |
| Bỏ sót PC | `008561063_01` | PC | 0.002728 | `local_std (+1.01)` | `global_mean (-0.71)` |
| Nhầm thành PC | `011069176_01` | AFP | 0.999977 | `local_std (+1.40)` | `global_bin_1996 (-0.14)` |
| Nhầm thành PC | `007379385_01` | AFP | 0.999904 | `local_std (+1.27)` | `global_bin_0003 (-0.20)` |
| Nhầm thành PC | `006851425_01` | AFP | 0.999853 | `local_std (+1.42)` | `global_mean (-0.41)` |
| Nhầm thành PC | `005872150_02` | AFP | 0.999631 | `local_std (+1.24)` | `global_mean (-0.31)` |
| Nhầm thành PC | `009996632_01` | AFP | 0.999464 | `local_std (+1.26)` | `global_mean (-0.28)` |
| Gần ngưỡng | `004365442_01` | AFP | 0.485544 | `local_std (+1.06)` | `global_bin_1054 (-0.19)` |
| Gần ngưỡng | `008326342_01` | PC | 0.492599 | `local_q25 (+0.98)` | `local_bin_110 (-0.43)` |
| Gần ngưỡng | `002445975_01` | AFP | 0.494638 | `local_std (+1.40)` | `global_mean (-0.58)` |

Ví dụ, `007434875_02` là PC bị bỏ sót. Trung bình của 15 ô quanh tâm đóng góp −1,62 vào log-odds của PC. SHAP mô tả cách mô hình ra quyết định. Muốn xác định nguyên nhân vật lý cần thêm quan sát.

### Danh sách hình

| Nội dung | Hình PNG 200 dpi |
|---|---|
| Hiệu năng trên test | [Precision–Recall](results/lightcurve/report/figures/pr_curve_test.png) · [ROC](results/lightcurve/report/figures/roc_curve_test.png) · [Ma trận nhầm lẫn](results/lightcurve/report/figures/confusion_test.png) · [Điểm theo nhãn DR24](results/lightcurve/report/figures/score_hist_test.png) |
| Chọn mô hình | [LazyPredict và FLAML](results/lightcurve/report/figures/model_comparison.png) · [Tỷ lệ PC theo tập](results/lightcurve/report/figures/split_distribution.png) |
| Tầm quan trọng | [SHAP và hoán vị theo nhóm](results/lightcurve/report/figures/group_importance.png) · [SHAP dọc theo pha](results/lightcurve/report/figures/shap_by_phase.png) |
| Đường cong từng ca | [6 ca đúng](results/lightcurve/report/figures/example_views.png) · [13 ca cần xem lại](results/lightcurve/report/figures/error_views.png) |
| So sánh trên 1.084 KOI | [F1, AP, ROC-AUC và ma trận đúng/sai](results/lightcurve/report/figures/part1_vs_part2.png) |

Tỷ lệ PC tăng từ 21,0% trên validation lên 28,6% trên test. Cùng lúc, precision giảm từ 0,8974 xuống 0,8758 và recall giảm từ 0,9313 xuống 0,8851. Cả hai góp phần làm F1 giảm từ 0,9140 xuống 0,8804. Riêng tỷ lệ PC chưa đủ để kết luận nguyên nhân. Tập validation còn được dùng để chọn mô hình và ngưỡng qua 527 lượt thử.

Trên tập KOI chung, hai mô hình cùng đúng ở 959 ca và cùng sai ở 7 ca. Trong 118 ca còn lại, chỉ phần 1 đúng ở 101 ca và chỉ phần 2 đúng ở 17 ca.

### Tạo lại báo cáo từ dự đoán đã lưu

[Script giải thích](src/lightcurve/explain.py) dùng cấu hình đã khóa và chỉ fit trên train đã tăng cường. So với `p_planet` đã lưu, sai số tuyệt đối lớn nhất là **`2.7755575615628914e-16`** (dưới `1e-6`). [Bản tóm tắt](results/lightcurve/report/explain_summary.json) lưu 15 cột đứng đầu, phiên bản thư viện và kết quả đối chiếu. Script phân tích lỗi và vẽ hình dùng điểm gốc. Không gọi lại bước chọn mô hình, đánh giá test hay ghép KOI.

Chạy cục bộ từ thư mục gốc với Python 3.11 và đúng NPZ đã dùng để chia tập. Chọn thư mục mới để giữ nguyên báo cáo đã công bố.

```powershell
python -m pip install -r requirements-lightcurve.txt
$npz = ".deps/lightcurve/astronet_features.npz"
$out = "results/lightcurve/report/local"
python src/lightcurve/explain.py --npz $npz --report-dir $out
python src/lightcurve/error_cases.py --npz $npz --report-dir $out
python src/lightcurve/figures.py --npz $npz --report-dir $out
```

Trên Modal, Volume cần có NPZ, split và các kết quả gốc, gồm bản ghép 1.084 KOI. Lần đầu tạo báo cáo trong thư mục trống có thể bỏ `--run-name`. Với Volume đã có báo cáo, chọn tên mới như ví dụ sau.

```bash
modal run src/lightcurve/modal_app.py::report --run-name replay
modal volume get kepler-lightcurve /results/lightcurve/report/replay results/lightcurve/report/replay
```

Tệp `shap_by_phase.npz` chứa trung bình |SHAP| theo vị trí và các đóng góp có dấu mạnh nhất của từng TCE. Tệp này nằm trên Volume và có thể tạo lại bằng script đầu tiên. Git chỉ lưu CSV, JSON, Markdown và PNG của báo cáo.

<a id="kiem-tra"></a>

## Kiểm tra kết quả đã lưu

Chạy từ thư mục gốc repo. Hai phần dùng hai môi trường riêng vì phiên bản XGBoost khác nhau.

| Mục đích | Python | XGBoost | Thư viện |
|---|---|---|---|
| KOI, TESS và bảng nghiệm thu | 3.14.7 trên Windows x64 | 3.4.1 | [requirements.txt](requirements.txt) |
| TCE DR24 | 3.11 | 2.1.4 | [requirements-lightcurve.txt](requirements-lightcurve.txt) |

Trong môi trường phần 1, lệnh sau kiểm tra [17.739 dòng nghiệm thu](results/acceptance_catalog.csv) với hai bản dữ liệu KOI và TOI. Lệnh chỉ đọc dữ liệu và không huấn luyện mô hình.

```bash
python -m pip install -r requirements.txt
python src/acceptance_catalog.py --check
```

Trong môi trường phần 2, [smoke test](src/lightcurve/smoke_test.py) dùng 200 TCE giả lập trên 100 sao, tạo phản hồi FITS giả và ghi vào thư mục tạm. Kiểm tra bao gồm tải tiếp khi bị ngắt, thiếu sao, sai NPZ, chống ghi đè các trường hợp lệch số thứ tự, lệch chu kỳ và hai TCE cùng chu kỳ trên một sao. Không cần tài khoản Modal cho bước này.

```bash
python -m pip install -r requirements-lightcurve.txt
python src/lightcurve/smoke_test.py
```

<a id="modal"></a>

## Chạy trên Modal

Máy gửi lệnh cần [Modal CLI](https://modal.com/docs/guide/cli). [modal_app.py](src/lightcurve/modal_app.py) dựng môi trường Debian Slim với Python 3.11 và gọi lại cùng các script cục bộ. Ba tệp của phần 1 được đưa vào image để đọc gồm split, catalog KOI và dự đoán test. Volume `kepler-lightcurve` chứa CSV, các tệp sao, NPZ, split và kết quả phần 2.

### Chuẩn bị một lần

Đặt `TCE_DR24.csv` tại thư mục gốc. CSV cần các cột `rowid`, `kepid`, `tce_plnt_num`, `tce_period`, `tce_time0bk`, `tce_duration` và `av_training_set`. Nếu đã xác thực và có Volume, chỉ tải CSV khi tệp này chưa có trên Volume.

```bash
python -m pip install modal==1.7.1
modal setup
modal volume create kepler-lightcurve
modal volume put kepler-lightcurve TCE_DR24.csv /TCE_DR24.csv
```

### Sáu bước chạy trên môi trường mới

> [!WARNING]
> Kết quả chính thức đã có trong [results/lightcurve/](results/lightcurve/). Không chạy lại test trên Volume đã dùng. Đợi mỗi lệnh hoàn tất thành công rồi mới chạy lệnh tiếp theo. Chỉ gọi `evaluate_test` một lần. Nếu `test_metrics.json` ghi `started` mà chưa chuyển sang `complete`, giữ nguyên các tệp và kiểm tra nhật ký. Chương trình từ chối chạy lại khi đã có tệp chỉ số hoặc dự đoán.

```bash
modal run src/lightcurve/modal_app.py::preprocess
modal run src/lightcurve/modal_app.py::merge
modal run src/lightcurve/modal_app.py::make_split
modal run src/lightcurve/modal_app.py::select_model --time-budget 10800
modal run src/lightcurve/modal_app.py::evaluate_test
modal run src/lightcurve/modal_app.py::compare_part1
```

| Bước | Thời gian dự kiến cho khoảng 10.000 sao | Ghi chú |
|---|---:|---|
| Tiền xử lý | 2–8 giờ | 64 shard, tối đa 16 container, 2 luồng tải mỗi container, timeout 3 giờ mỗi shard |
| Gộp | 5–30 phút | Đọc các tệp sao trên Volume |
| Chia tập | 1–5 phút | Đối chiếu với split KOI |
| Chọn mô hình | 3 giờ tìm kiếm cộng thời gian LazyPredict | Mặc định 8 CPU, lượt cuối có thể vượt ngân sách |
| Test | 5–30 phút | Fit cấu hình đã khóa và bootstrap |
| So sánh | 1–5 phút | Chỉ đọc dự đoán |

Các mốc thời gian là ước lượng, phụ thuộc vào MAST, tài nguyên và thời gian chạy LazyPredict. Chỉnh `--num-shards` ở bước đầu. Biến môi trường `KEPLER_MAX_CONTAINERS` giới hạn số container song song và `KEPLER_CPU` đặt số CPU cho bước chọn mô hình và test. Giữ cùng cấu hình CPU cho cả hai bước.

<details>
<summary>Tiếp tục khi mất kết nối hoặc thiếu sao</summary>

Mỗi shard bỏ qua các tệp `stars/<kepid>.npz` đã hoàn tất. Khi gặp lỗi HTTP tạm thời, script tăng dần thời gian chờ giữa các lần thử. Kiểm tra `download_errors_shard*.csv`, `excluded_shard*.csv` và `missing_stars.csv` trên Volume. Chạy lại bước tiền xử lý với cùng catalog để tiếp tục.

Nếu thiếu sao, bước gộp dừng. Cờ `--allow-missing` tạo riêng `astronet_pilot.npz` và manifest thử nghiệm. Bộ này bị chặn ở bước chia tập chính thức. Mỗi bước ghi gọi `volume.commit()`. Các bước sau tiền xử lý có khóa chống chạy đồng thời. [Tài liệu Modal Volume](https://modal.com/docs/guide/volumes)

</details>

### Tải kết quả về repo

Các tệp bên dưới đã có trong Git. Chỉ tải khi thư mục đích chưa có kết quả.

Từ thư mục gốc, dùng [Modal Volume CLI](https://modal.com/docs/reference/cli/volume) để tải riêng JSON, CSV và hai tệp split. Đối chiếu SHA-256 trước khi commit. Giữ FITS, NPZ và thư mục `stars/` ngoài Git.

```powershell
New-Item -ItemType Directory -Force results/lightcurve | Out-Null
$files = 'manifest.json','lazypredict_models.csv','validation_leaderboard.csv','frozen_policy.json','test_metrics.json','test_predictions.csv','compare_part1.json','compare_part1.csv'
foreach ($file in $files) {
    modal volume get kepler-lightcurve "/results/lightcurve/$file" "results/lightcurve/$file"
    if ($LASTEXITCODE) { throw "Không tải được $file" }
}
modal volume get kepler-lightcurve /data/splits/lightcurve_split.json data/splits/lightcurve_split.json
modal volume get kepler-lightcurve /data/splits/lightcurve_split.sha256 data/splits/lightcurve_split.sha256
Get-FileHash data/splits/lightcurve_split.json -Algorithm SHA256
Get-Content data/splits/lightcurve_split.sha256
```

<a id="local"></a>

## Chạy cục bộ

Có thể chọn chạy cục bộ thay cho Modal. Dùng môi trường phần 2 đã cài ở [bước kiểm tra](#kiem-tra). Ví dụ PowerShell dưới đây xử lý tuần tự 64 shard. Nếu đã có NPZ đầy đủ chứa `tce_period`, đặt `$npz` trỏ đến tệp đó và bắt đầu từ bước chia tập.

```powershell
foreach ($i in 0..63) {
    python src/lightcurve/preprocess.py --catalog TCE_DR24.csv --work-dir .deps/lightcurve --shard $i --num-shards 64
    if ($LASTEXITCODE) { throw "Kiểm tra shard $i" }
}
$npz = ".deps/lightcurve/astronet_features.npz"
python src/lightcurve/merge.py --catalog TCE_DR24.csv --work-dir .deps/lightcurve --npz $npz
python src/lightcurve/make_split.py --npz $npz
python src/lightcurve/select_model.py --npz $npz --n-jobs 8 --time-budget 3600
python src/lightcurve/evaluate_test.py --npz $npz
python src/lightcurve/compare_part1.py --npz $npz
```

Khi chỉ có catalog, có thể xem trước cách chia bằng `python src/lightcurve/make_split.py --catalog TCE_DR24.csv --split .deps/preview.json` sau khi tạo thư mục `.deps`. Bản xem trước chưa tính các trường hợp bị loại khi xử lý FITS. Lần chạy chính thức cần split tạo từ NPZ.

<a id="phu-luc"></a>

## Phụ lục · Mục tiêu quan sát khí quyển

<details>
<summary>Vùng ở được, sai số vật lý và phân cụm trên KOI và TOI</summary>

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

Cụm 0 nhận bức xạ trung vị lớn hơn và quanh sao nóng hơn. Trong cả hai cụm, TOI có bán kính và bức xạ trung vị lớn hơn KOI. Các con số mô tả mẫu danh mục đã được chọn quan sát.

**Giới hạn của phân cụm.** Cụm 0 gộp hành tinh Kepler cỡ nhỏ (bán kính trung vị 2,19 R⊕) với hành tinh TESS cỡ lớn (10,71 R⊕). KMeans trên 3 đặc trưng này chủ yếu tách theo bức xạ và nhiệt độ sao, không tách được các nhóm hành tinh theo kích thước như sao Mộc nóng hay sub-Neptune. Silhouette 0,39 cũng cho thấy ranh giới giữa hai cụm không rõ. Nên đọc các cụm như cách mô tả hai mẫu danh mục khác nhau, không phải các loại hành tinh tách biệt. [Tọa độ PCA và cụm](results/habitability_clusters.csv) · [Biểu đồ PCA](results/habitability_pca.png)

Bốn hành tinh nhỏ thuộc danh sách ưu tiên quan sát khí quyển rơi vào vùng xem thủ công trong CV Kepler.

| Hành tinh | Chu kỳ (ngày) | SNR | Fold | Điểm | Ngưỡng dưới / trên trong fold |
|---|---:|---:|---:|---:|---:|
| Kepler-452 b | 384,85 | 12,30 | 1 | 0,98828 | 0,03930 / 0,99370 |
| Kepler-441 b | 207,25 | 13,20 | 2 | 0,06081 | 0,06023 / 0,98847 |
| Kepler-186 f | 129,95 | 13,10 | 3 | 0,26121 | 0,07556 / 0,98528 |
| Kepler-1649 b | 8,69 | 9,60 | 1 | 0,30054 | 0,03930 / 0,99370 |

</details>

[Kế hoạch bàn giao](PLAN.md)
