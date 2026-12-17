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

| Nhóm sàng lọc | [Kepler KOI](data/raw/koi_cumulative_2026-11-25.csv) · 25/11/2026 | Số dòng | [TESS TOI](data/raw/toi_2026-12-09.csv) · 09/12/2026 | Số dòng |
|---|---|---:|---|---:|
| **0** · Đã xác nhận | `CONFIRMED` | 2.748 | `CP` 822 · `KP` 609 | 1.431 |
| **1** · Tín hiệu giả | `FALSE POSITIVE` | 4.839 | `FP` 1.322 · `FA` 98 | 1.420 |
| Ứng viên | `CANDIDATE` | 1.977 | `PC` 4.828 · `APC` 494 | 5.322 |
| Chưa có nhãn | — | 0 | — | 2 |
| **Tổng cộng** | | **9.564** | | **8.175** |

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
| Kepler → TESS, 8 đặc trưng chung, mọi TOI có nhãn | 2.851 | 0,7313 | 0,8158 |
| Kepler → TESS, bỏ 113 TOI nằm trên sao KOI | 2.738 | 0,7368 | 0,8240 |

Các hàng CV trung bình theo 5 fold giữ các tín hiệu cùng `kepid` trong một fold. Tiền xử lý fit trong fold. Mô hình đầy đủ và ngưỡng được khóa trong [frozen_policy.json](results/frozen_policy.json) trước lần đánh giá test. Hai ngưỡng hành động là 0,0831671953201294 và 0,9855985045433044. F1 và ma trận nhầm lẫn nhị phân dùng ngưỡng 0,5. [Kết quả so sánh đặc trưng](results/experiment_b_features.csv)

Test gồm 1.519 tín hiệu từ 1.335 sao. Ma trận nhị phân có hàng là nhãn thật, cột là dự đoán, theo thứ tự `CONFIRMED`, `FALSE POSITIVE`. Bootstrap 2.000 lần theo `kepid` cho khoảng tin cậy 95% của F1 **0,9759–0,9882** và AP **0,9962–0,9989**.

| Nhãn thật trên test | Dự đoán 0 | Dự đoán 1 | Ưu tiên theo dõi | Xem thủ công | Gắn cờ nghi giả |
|---|---:|---:|---:|---:|---:|
| CONFIRMED | 530 | 20 | 517 | 26 | 7 |
| FALSE POSITIVE | 14 | 955 | 9 | 51 | 909 |

Tỷ lệ xem thủ công là **77/1.519 (5,07%)**. Tỷ lệ hành tinh đã xác nhận bị gắn cờ là **7/550 (1,27%)**. Ở nhóm SNR ≤ 15,4, hệ thống gắn nhầm 3/76 tín hiệu xác nhận, so với 4/474 ở nhóm SNR cao hơn. JSON chi tiết có tử số và mẫu số của cả bốn cờ `koi_fpflag_*`. Một tín hiệu có thể mang nhiều cờ. [Kết quả test và bootstrap](results/kepler_test_metrics.json)

Chạy lại trong môi trường sạch tái lập kết quả phát triển Kepler. CV gắn cờ đúng 3.538/3.870 tín hiệu giả và gắn nhầm 17/2.198 tín hiệu xác nhận. Trong 1.977 ứng viên, 453 được ưu tiên theo dõi, 629 cần xem thủ công và 895 bị gắn cờ. Mô hình chuyển sang TESS dùng cặp ngưỡng riêng lấy từ OOF Kepler của 8 đặc trưng chung. Trên 2.851 TOI có nhãn, mô hình gắn cờ 276/1.420 tín hiệu lớp 1, gắn nhầm 18/1.431 tín hiệu lớp 0 và đưa **2.128/2.851 (74,64%)** vào diện xem thủ công. [Kết quả chuyển mô hình](results/kepler_tess_transfer.json)

**Trùng mục tiêu giữa hai danh mục.** Ghép theo tọa độ (bán kính 5″), 123 TOI nằm trên sao của KOI. Trong đó 113 TOI có nhãn, và 105 trùng cả hành tinh (chu kỳ lệch ≤ 1%), phần lớn là hành tinh Kepler được TESS quan sát lại (`KP / CONFIRMED`: 99). Các TOI này không độc lập với dữ liệu huấn luyện. Bỏ chúng đi, F1 đổi từ 0,7313 lên 0,7368 và AP từ 0,8158 lên 0,8240, nên phần trùng không làm kết quả chuyển mô hình đẹp hơn thực tế. Kết quả chính của Kepler → TESS là hàng **bỏ 113 TOI trên sao KOI**. [Danh sách trùng](results/tess_kepler_overlap.csv)

**Vì sao 75% TOI phải xem thủ công.** Hai ngưỡng được chọn để giữ 99% mỗi lớp trên OOF Kepler. Với 8 đặc trưng chung, điểm của hai lớp chồng lên nhau nhiều hơn, nên ngay trong CV Kepler đã có **2.770/6.068 (45,65%)** tín hiệu rơi vào vùng xem thủ công. Trên TESS (bỏ phần trùng), tỷ lệ này tăng lên **2.041/2.738 (74,54%)**. Mô hình đầy đủ G1–G4 chỉ đưa 432/6.068 (7,12%) vào vùng này. Như vậy, tăng từ 7,12% lên 45,65% là do chỉ còn 8 đặc trưng chung (mất G4 và các cột TESS không có), còn tăng từ 45,65% lên 74,54% là do khác biệt giữa hai kính. Hai ngưỡng học trên Kepler vì vậy gần như không sàng lọc được TESS: chỉ 275/1.413 tín hiệu giả bị gắn cờ. Dùng cho TESS cần hiệu chỉnh lại ngưỡng trên dữ liệu TESS có nhãn.

Bốn hành tinh nhỏ thuộc danh sách ưu tiên quan sát khí quyển rơi vào vùng xem thủ công trong CV Kepler.

| Hành tinh | Chu kỳ (ngày) | SNR | Fold | Điểm | Ngưỡng dưới / trên trong fold |
|---|---:|---:|---:|---:|---:|
| Kepler-452 b | 384,85 | 12,30 | 1 | 0,98828 | 0,03930 / 0,99370 |
| Kepler-441 b | 207,25 | 13,20 | 2 | 0,06081 | 0,06023 / 0,98847 |
| Kepler-186 f | 129,95 | 13,10 | 3 | 0,26121 | 0,07556 / 0,98528 |
| Kepler-1649 b | 8,69 | 9,60 | 1 | 0,30054 | 0,03930 / 0,99370 |

### Giải thích mô hình và phân tích lỗi

**Bán kính hành tinh (`koi_prad`) đứng đầu theo cả SHAP và mức giảm AP khi hoán vị.** Xét theo nhóm, G1 có tổng đóng góp lớn nhất, tiếp theo là G4. Hai trong bốn đặc trưng đứng đầu thuộc G4.

Để tạo lại riêng báo cáo từ các tệp đã có, chạy từ thư mục gốc sau khi cài `requirements.txt`.

```bash
python src/explain_model.py
python src/error_cases.py
python src/make_figures.py
```

Script đầu fit lại XGBoost trên 6.068 dòng train với cấu hình đã khóa và một luồng. Trên Windows, Python 3.14.10, sai số tuyệt đối tối đa so với 1.519 điểm đã lưu là **0.0** (dung sai 1e-6). Script chỉ lưu dữ liệu giải thích. Hai script sau đọc lại [giá trị SHAP theo KOI](results/report/shap_test.npz), điểm và hành động đã công bố. [Thông số và phiên bản thư viện](results/report/explain_summary.json)

#### Đặc trưng nào ảnh hưởng nhiều nhất?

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

[Tỷ trọng của mỗi nhóm](results/report/group_importance.csv) bằng tổng đóng góp tuyệt đối trung bình của các cột trong nhóm chia cho tổng của cả 29 cột.

| G1 · Quá cảnh | G2 · Ngôi sao | G3 · Hành tinh suy ra | G4 · Tâm sáng và điểm ảnh |
|---:|---:|---:|---:|
| 31.781% | 11.0317% | 26.7131% | 30.4742% |

#### Nguy cơ rò rỉ nhãn gián tiếp từ G4 và dữ liệu thiếu

**Mô hình có thể học lại một phần quy trình sàng lọc của Kepler.** G4 gồm bảy phép đo về tâm sáng và điểm ảnh. Kepler cũng dùng độ lệch tâm sáng và độ bất định của phép đo để đánh giá tín hiệu có xuất phát từ sao mục tiêu hay không. [Chính sách đã khóa](results/frozen_policy.json) loại toàn bộ cờ `koi_fpflag_*` khỏi đầu vào, nhưng các phép đo G4 vẫn có thể phản ánh tiêu chí dùng để gán nhãn. Xem [mô tả các cột KOI của NASA](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html) và [Centroid Robovetter, mục 3.6](https://exoplanetarchive.ipac.caltech.edu/docs/KSCI-19115-001.pdf#page=14).

**Mối liên hệ với cờ lệch tâm sáng.** Phân tích chỉ dùng 6.068 dòng thuộc `train_indices` trong [split cố định](data/splits/cv_folds.json). Trong 3.870 ca `FALSE POSITIVE`, có 1.507 ca (38,94%) mang cờ `koi_fpflag_co`. Trong đó, 410 ca chỉ có cờ này trong bốn cờ `koi_fpflag_*`. Không có ca nào trong 2.198 ca `CONFIRMED` mang cờ này.

Để kiểm tra mức liên hệ, nhóm dùng trực tiếp từng độ lệch làm điểm xếp hạng, bỏ các dòng thiếu phép đo tương ứng. Hai cột dưới đây trả lời hai câu hỏi khác nhau và không cần huấn luyện thêm mô hình.

| Đặc trưng | AUC phân biệt có và không có cờ tâm sáng trong các ca giả | AUC phân biệt giả và thật khi chỉ xét các ca không có cờ tâm sáng |
|---|---:|---:|
| `koi_dikco_msky` | 0,9092 (3.505 ca) | 0,5106 (4.310 ca) |
| `koi_dicco_msky` | 0,8772 (3.491 ca) | 0,5243 (4.301 ca) |

Hai độ lệch phân biệt khá rõ các ca giả có cờ tâm sáng. Khi chỉ xét những ca không có cờ này, AUC của từng độ lệch gần 0,5. Kết quả cho thấy hai phép đo liên hệ chặt với một tiêu chí sàng lọc cụ thể. Các AUC này không đo hiệu năng của XGBoost.

**Dữ liệu thiếu cũng mang thông tin về nhãn.** [Pipeline XGBoost](src/pipeline.py) giữ lại giá trị thiếu. Mô hình có thể dựa vào việc một phép đo có sẵn hay không để phân loại. Tỷ lệ dưới đây tính riêng trong từng lớp, hàng thứ hai là tập con của hàng thứ nhất.

| Tình trạng G4 trên tập train | CONFIRMED (2.198) | FALSE POSITIVE (3.870) |
|---|---:|---:|
| Thiếu ít nhất một cột | 117 (5,32%) | 789 (20,39%) |
| Thiếu cả bảy cột | 8 (0,36%) | 224 (5,79%) |

Trong 232 ca thiếu toàn bộ G4, **224 ca (96,55%) là tín hiệu giả** và 221 ca thiếu cả mã đợt xử lý `koi_tce_delivname`. Ngay cả khi chỉ xét cùng đợt `q1_q17_dr25_tce`, tỷ lệ thiếu ít nhất một cột vẫn là 17,01% ở lớp giả và 4,99% ở lớp đã xác nhận. Vì vậy, việc loại cột metadata chưa loại trừ khả năng mô hình học được dấu vết của quy trình xử lý.

**Giới hạn diễn giải.** Trong [thí nghiệm so sánh nhóm đặc trưng](results/experiment_b_features.csv), F1 trung bình qua 5 fold tăng từ **0,9518** với G1–G3 lên **0,9824** khi thêm G4. Chênh lệch này chưa tách được đóng góp của phép đo vật lý và của tình trạng thiếu dữ liệu. Nếu G4 đã có trước khi sàng lọc, dùng các phép đo này phù hợp với bài toán hỗ trợ đánh giá KOI. [Danh mục tích lũy của NASA](https://exoplanetarchive.ipac.caltech.edu/docs/PurposeOfKOITable.html) có thể lấy nhãn và thông số từ các đợt khác nhau. Dữ liệu hiện có chưa xác minh được thời điểm từng phép đo G4 trở nên khả dụng cho từng KOI, nên chưa thể kết luận có rò rỉ nhãn hay loại trừ hoàn toàn nguy cơ này.

#### Những tín hiệu cần xem lại

Bảng gồm cả 7 ca đã xác nhận bị gắn cờ, 5 trong 9 tín hiệu giả được ưu tiên có điểm thấp nhất và 3 trong 77 ca xem thủ công gần 0.5 nhất. Xem thủ công là hành động chuyển cho người đánh giá, chưa phải kết luận sai.

Trong 7 ca bị gắn cờ nhầm, 3 ca có SNR ≤ 15.4. Hai ca trong số đó thiếu cả 7 cột G4. Ở cả 5 tín hiệu giả được ưu tiên trong bảng, `koi_dikco_msky` có đóng góp âm mạnh nhất. Các ghi chú chỉ đánh dấu điều kiện quan sát được, không xác định nguyên nhân vật lý. Dấu “—” nghĩa là không có quy tắc nào khớp.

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

#### Hình báo cáo

- Phân loại nhị phân tại Kepler — [Precision–Recall](results/report/figures/pr_curve_test.png), [ROC](results/report/figures/roc_curve_test.png), [ma trận nhầm lẫn](results/report/figures/confusion_test.png).
- Sàng lọc theo hai ngưỡng — [ba hành động](results/report/figures/action_breakdown_test.png), [phân bố điểm](results/report/figures/score_hist_test.png).
- Kiểm định chéo — [năm mô hình](results/report/figures/model_comparison.png), [các tổ hợp đặc trưng](results/report/figures/feature_group_ablation.png).
- Giải thích — [15 đặc trưng theo SHAP](results/report/figures/shap_summary.png), [tỷ trọng bốn nhóm](results/report/figures/group_importance.png).
- Chuyển miền — [Kepler và hai mẫu TESS](results/report/figures/tess_transfer.png). Cần lưu ý cả số đặc trưng và kính quan sát đều thay đổi giữa Kepler và TESS.

## Phần 2: Phân loại TCE bằng đường cong ánh sáng

Phần 2 dùng danh mục Kepler TCE DR24 và đường cong ánh sáng từ [MAST](https://archive.stsci.edu/missions/kepler/lightcurves/). Cột `av_training_set` quy định **PC = 1** (ứng viên hành tinh), **AFP/NTP = 0** (dương tính giả do hiện tượng thiên văn hoặc tín hiệu không phải quá cảnh). PC chưa đồng nghĩa với một hành tinh đã xác nhận. [Định nghĩa nhãn của NASA](https://exoplanetarchive.ipac.caltech.edu/docs/API_tce_columns.html)

**Hai phần có lớp dương ngược nhau.** F1 của phần 1 đo khả năng phát hiện tín hiệu giả. F1 của phần 2 đo khả năng nhận ra PC. Chỉ so sánh hai mô hình sau khi ghép cùng đối tượng, thống nhất nhãn và đảo chiều điểm.

| Tập đánh giá | Lớp dương | Số tín hiệu | Số sao | F1 | AP | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| TCE DR24 · test | PC | | | | | |
| KOI chung · mô hình bảng | FALSE POSITIVE | | | | | |
| KOI chung · mô hình đường cong | FALSE POSITIVE | | | | | |

Bảng chờ lần chạy chính thức. Các notebook cũ ghi 15.532 mẫu ở bước gộp và 15.737 mẫu ở bước AutoML. Không sử dụng điểm từ hai lần chạy này hoặc dữ liệu giả để điền bảng.

### Dữ liệu, chia tập và đánh giá

1. [Tiền xử lý](src/lightcurve/preprocess.py) giữ thuật toán của `tungphan.ipynb`. Đọc `TIME` và `PDCSAP_FLUX` từ FITS, loại xu hướng bằng spline, gấp theo chu kỳ và lấy trung vị theo ô. Mỗi TCE có 2.001 điểm toàn chu kỳ và 201 điểm quanh quá cảnh. [Hàm make_features](src/lightcurve/features.py) của notebook AutoML tạo 2.242 đặc trưng.
2. [Gộp dữ liệu](src/lightcurve/merge.py) thành một NPZ. `manifest.json` ghi SHA-256, số sao, số TCE, các mẫu bị loại và lý do. Mọi kết quả chính thức mang SHA-256 của NPZ. Không đưa FITS, NPZ hay thư mục từng sao lên Git.
3. [Chia theo sao](src/lightcurve/make_split.py) với seed 123. Giữ các sao test của phần 1 trong test. Chia sao train của phần 1 theo tỷ lệ 90/10 cho train và validation. Chia các sao còn lại 80/10/10 cho train, validation và test. Mọi TCE của một sao thuộc cùng một tập. Tệp `lightcurve_split.json` ghi danh sách sao, số TCE, số sao và tỷ lệ PC mỗi tập. Tệp `.sha256` bên cạnh chứa mã kiểm tra của chính tệp JSON. Bỏ qua cách chia cũ trong NPZ.
4. [Chọn mô hình](src/lightcurve/select_model.py) chỉ dùng train và validation. Chỉ train được bổ sung hai chuỗi đảo chiều cho mỗi TCE. LazyPredict cung cấp các mô hình đối chứng. Tính lại F1 nhị phân của PC và balanced accuracy từ dự đoán, AP và ROC-AUC từ điểm liên tục. Cột `status` ghi những mô hình không fit được hoặc không có điểm hợp lệ. FLAML tìm kiếm XGBoost, LightGBM, Ridge, RidgeCV và LDA. Chọn cấu hình và ngưỡng tối đa hóa F1 của PC trên validation. Nếu hòa, ưu tiên ngưỡng gần 0,5 nhất, rồi ngưỡng lớn hơn. Khóa cấu hình trong `frozen_policy.json`.
5. [Đánh giá một lần](src/lightcurve/evaluate_test.py) fit lại chỉ trên train đã tăng cường, như notebook với `retrain_full=False`. Kiểm tra phiên bản, SHA-256 của NPZ và split trước khi chấm. `test_metrics.json` ghi trạng thái `started` trước khi dự đoán và `complete` khi hoàn tất. Nếu đã có tệp này hoặc `test_predictions.csv`, lệnh dừng. Khi bị gián đoạn, giữ nguyên tệp để kiểm tra. Không xóa khóa để chạy lại.
6. [So sánh](src/lightcurve/compare_part1.py) dùng hai bảng dự đoán đã lưu, ghép `(kepid, tce_plnt_num)` với `(kepid, koi_tce_plnt_num)`. Mỗi KOI khớp có một dòng. `matched_koi_count` cho biết có bao nhiêu KOI dùng chung TCE. Số thứ tự TCE có thể thay đổi giữa các đợt xử lý. Dùng `koi_disposition` và so sánh `screening_score` với `1 − p_planet`, tính là giả nếu điểm > 0,5. Mô hình đường cong vẫn được huấn luyện theo nhãn DR24. Cả hai bước đánh giá lấy mẫu bootstrap theo sao 1.000 lần với seed 123 và báo khoảng tin cậy 95%.

### Chạy trên Modal

Dùng Python 3.11 ở thư mục gốc repo. [Môi trường đường cong](requirements-lightcurve.txt) dùng XGBoost 2.1.4, tách khỏi XGBoost 3.4.1 của phần 1. Máy gửi lệnh chỉ cần Modal. Image Debian Slim cài các thư viện còn lại, đưa vào `src/`, split KOI, catalog KOI và dự đoán đã lưu của phần 1 để đọc. Đã kiểm tra cú pháp với Modal CLI 1.7.1. Xem [hướng dẫn Volume](https://modal.com/docs/guide/volumes) và [lệnh truyền tệp](https://modal.com/docs/reference/cli/volume).

Cài và xác thực một lần. Bỏ qua lệnh tạo Volume nếu workspace đã có `kepler-lightcurve`. Đặt `TCE_DR24.csv` tại thư mục gốc trước khi tải lên. CSV cần các cột `rowid`, `kepid`, `tce_plnt_num`, `av_training_set`, `tce_period`, `tce_time0bk`, `tce_duration`.

```bash
python -m pip install modal==1.7.1
modal setup
modal volume create kepler-lightcurve
modal volume put kepler-lightcurve TCE_DR24.csv /TCE_DR24.csv
```

Chạy tuần tự, chỉ sang bước kế tiếp khi bước trước thành công. Chọn một môi trường cho lần chạy chính thức, tránh chạy lại các bước đã khóa ở máy khác.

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

Đây là ước lượng để lập kế hoạch, chưa đo trên Modal. Tốc độ MAST, thời gian dựng image, hạn mức tài khoản và thời gian chạy các mô hình đối chứng có thể làm thay đổi tổng thời gian và chi phí. Có thể chỉnh `--num-shards` ở bước đầu và đặt biến môi trường `KEPLER_MAX_CONTAINERS`, `KEPLER_CPU` trước khi gọi Modal. Giữ cùng số CPU khi chọn và đánh giá.

Mỗi shard bỏ qua các tệp `stars/<kepid>.npz` đã hoàn tất. Khi gặp lỗi HTTP tạm thời, script thử lại với khoảng chờ tăng dần. Xem `download_errors_shard*.csv`, `excluded_shard*.csv` và `missing_stars.csv` trên Volume. Chạy lại bước tiền xử lý với cùng catalog để tiếp tục. Nếu thiếu sao, bước gộp dừng. Cờ `--allow-missing` chỉ tạo `astronet_pilot.npz` và manifest thử nghiệm, không dùng được để chấm chính thức. Mỗi bước ghi gọi `volume.commit()`. Các bước sau tiền xử lý có khóa chống chạy đồng thời.

**Lấy kết quả về máy.** Từ thư mục gốc, tải riêng JSON, CSV và hai tệp split. Các lệnh sau dùng PowerShell. Kiểm tra các SHA-256 trước khi commit.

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

### Chạy cục bộ

Kích hoạt môi trường Python 3.11 riêng rồi cài thư viện. Lệnh smoke test chỉ ghi trong thư mục tạm, dùng 200 TCE giả và mô phỏng tải FITS, không cần tài khoản Modal.

```bash
python -m pip install -r requirements-lightcurve.txt
python src/lightcurve/smoke_test.py
```

Nếu chạy toàn bộ ở máy cục bộ, đặt catalog ở `TCE_DR24.csv`. Ví dụ PowerShell dưới đây chạy tuần tự 64 shard. FLAML mặc định tìm kiếm 3.600 giây ở máy cục bộ. Nếu đã có NPZ đầy đủ, có thể bắt đầu từ `make_split.py` với đường dẫn `--npz` tương ứng.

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

## Phụ lục — Danh sách ưu tiên quan sát khí quyển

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

## Chạy lại và nghiệm thu phần KOI, TESS và phụ lục

Môi trường xác minh là **Python 3.14.7, Windows x64**, với các phiên bản ghim trong `requirements.txt`. Cả hai snapshot và hai manifest đã lưu trong repo. Chạy từ thư mục gốc.

```bash
python -m pip install -r requirements.txt
python src/create_splits.py data/raw/koi_cumulative_2026-11-25.csv
python src/audit_columns.py
python src/compare_models.py
python src/compare_feature_groups.py
python src/run_kepler_stages.py
python src/evaluate_screening.py transfer
python src/tess_overlap.py
python src/compare_habitability.py
python src/acceptance_catalog.py
python src/explain_model.py
python src/error_cases.py
python src/make_figures.py
python src/acceptance_catalog.py --check
```

Lần đánh giá chính thức đã lưu `frozen_policy.json` bằng lệnh `python src/evaluate_screening.py freeze`, rồi chạy `python src/evaluate_screening.py test` một lần. Lệnh test từ chối ghi đè bản ghi đánh giá hiện có.

[Bảng nghiệm thu](results/acceptance_catalog.csv) có **17.739 dòng**, một dòng cho mỗi cặp `mission` và `object_id`, gồm trạng thái gốc, SHA-256, điểm và nguồn điểm sàng lọc, đánh giá vật lý, cụm và `status_reason`. Lệnh `--check` đối chiếu toàn bộ khóa, nhãn và SHA-256 với hai snapshot, kiểm tra phạm vi đánh giá theo nhãn danh mục và lý do cho các ô trống. [Kế hoạch bàn giao](PLAN.md)
