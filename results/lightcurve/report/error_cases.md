# Các trường hợp cần xem lại trên DR24

Ngưỡng PC là 0.486813885431104. Ba ca gần ngưỡng có thể được phân loại đúng.
SHAP dương làm tăng log-odds của PC, SHAP âm làm giảm. Chỉ hiển thị cột có đúng dấu.
Điểm KOI cao nghiêng về tín hiệu giả. Dấu — cho biết không có dữ liệu hoặc quy tắc phù hợp.
Ghi chú mô tả chuỗi đã chuẩn hóa. Bất đối xứng là trung bình độ lệch tuyệt đối giữa chuỗi và bản đảo chiều.

| Nhóm | TCE / Sao | Nhãn | p(PC) | Chu kỳ (ngày) | Đẩy về PC | Đẩy về AFP/NTP | KOI / Nhãn / Điểm phần 1 | Ghi chú |
|---|---|---|---:|---:|---|---|---|---|
| Bỏ sót PC | 007434875_02<br>7434875 | PC | 0.000091 | 20.481900 | global_below_neg_0.5 (+0.64)<br>local_q25 (+0.58)<br>local_q95 (+0.45) | center_15_mean (-1.62)<br>local_bin_110 (-0.52)<br>local_bin_108 (-0.42) | K00884.02<br>CONFIRMED<br>0.00020049464365001768 | — |
| Bỏ sót PC | 010676927_01<br>10676927 | PC | 0.000173 | 1.031030 | local_std (+0.97)<br>local_q25 (+0.65)<br>local_bin_110 (+0.50) | local_bin_115 (-0.47)<br>local_std_diff (-0.42)<br>local_bin_117 (-0.36) | K03830.01<br>FALSE POSITIVE<br>0.9998959302902222 | — |
| Bỏ sót PC | 009473078_01<br>9473078 | PC | 0.001928 | 0.693834 | local_std (+0.91)<br>local_q25 (+0.70)<br>local_below_neg_0.1 (+0.36) | center_61_mean (-0.54)<br>global_bin_0999 (-0.42)<br>local_bin_115 (-0.42) | K02079.01<br>CONFIRMED<br>0.00667931605130434 | Chu kỳ < 1 ngày |
| Bỏ sót PC | 010555365_01<br>10555365 | PC | 0.002255 | 5.801810 | local_std (+0.94)<br>local_q25 (+0.85)<br>global_bin_1001 (+0.50) | global_mean (-0.99)<br>local_bin_110 (-0.45)<br>local_std_diff (-0.41) | K03771.01<br>FALSE POSITIVE<br>0.9944669008255005 | — |
| Bỏ sót PC | 008561063_01<br>8561063 | PC | 0.002728 | 1.213760 | local_std (+1.01)<br>local_q25 (+0.77)<br>global_bin_1001 (+0.57) | global_mean (-0.71)<br>local_std_diff (-0.51)<br>local_bin_091 (-0.42) | K00961.01<br>CONFIRMED<br>0.5827409029006958 | — |
| Nhầm thành PC | 011069176_01<br>11069176 | AFP | 0.999977 | 15.379000 | local_std (+1.40)<br>local_q25 (+1.06)<br>local_below_neg_0.1 (+0.58) | global_bin_1996 (-0.14)<br>center_3_mean (-0.13)<br>center_7_mean (-0.08) | K02007.01<br>CONFIRMED<br>0.00013924237282481045 | — |
| Nhầm thành PC | 007379385_01<br>7379385 | AFP | 0.999904 | 67.229100 | local_std (+1.27)<br>local_q25 (+1.06)<br>global_bin_0999 (+0.51) | global_bin_0003 (-0.20)<br>local_std_diff (-0.19)<br>local_bin_090 (-0.16) | K02207.01<br>FALSE POSITIVE<br>0.9999819993972778 | — |
| Nhầm thành PC | 006851425_01<br>6851425 | AFP | 0.999853 | 11.119900 | local_std (+1.42)<br>local_q25 (+1.08)<br>global_bin_1001 (+0.69) | global_mean (-0.41)<br>local_std_diff (-0.18)<br>global_bin_1991 (-0.12) | K00163.01<br>CONFIRMED<br>1.9403945771045983e-05 | — |
| Nhầm thành PC | 005872150_02<br>5872150 | AFP | 0.999631 | 5.922410 | local_std (+1.24)<br>local_q25 (+0.99)<br>global_bin_1000 (+0.62) | global_mean (-0.31)<br>global_bin_0003 (-0.24)<br>center_3_mean (-0.18) | K00414.02<br>FALSE POSITIVE<br>0.9999780654907227 | — |
| Nhầm thành PC | 009996632_01<br>9996632 | AFP | 0.999464 | 8.443190 | local_std (+1.26)<br>local_q25 (+0.97)<br>local_bin_090 (+0.71) | global_mean (-0.28)<br>global_bin_0002 (-0.22)<br>global_bin_1995 (-0.13) | K02621.01<br>FALSE POSITIVE<br>0.9993813037872314 | — |
| Gần ngưỡng | 004365442_01<br>4365442 | AFP | 0.485544 | 1.714410 | local_std (+1.06)<br>local_q25 (+0.72)<br>global_bin_0999 (+0.54) | global_bin_1054 (-0.19)<br>global_bin_0974 (-0.18)<br>global_bin_0963 (-0.17) | K02787.01<br>FALSE POSITIVE<br>0.9999921321868896 | — |
| Gần ngưỡng | 008326342_01<br>8326342 | PC | 0.492599 | 14.407900 | local_q25 (+0.98)<br>local_std (+0.96)<br>global_bin_1000 (+0.90) | local_bin_110 (-0.43)<br>local_bin_091 (-0.41)<br>local_std_diff (-0.38) | — | — |
| Gần ngưỡng | 002445975_01<br>2445975 | AFP | 0.494638 | 3.388860 | local_std (+1.40)<br>local_q25 (+0.76)<br>global_bin_1001 (+0.59) | global_mean (-0.58)<br>local_std_diff (-0.48)<br>global_mean_abs_diff (-0.20) | K00053.01<br>FALSE POSITIVE<br>0.9974459409713745 | — |
