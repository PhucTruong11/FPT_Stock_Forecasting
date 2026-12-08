# Lịch sử thực nghiệm và bằng chứng chọn model FPT

Ôn thuyết trình: [hướng dẫn nhóm](docs/report/HUONG_DAN_NHOM_FPT.md). Bản này giữ câu hỏi, số đại diện và nguồn gốc; CSV/JSON, prediction, hình, notebook và log nghiên cứu giữ nguyên. Đây là kết quả lịch sử đã lưu, không phải lượt train mới.

## 1. Tám đợt ban đầu

Một đợt trả lời một câu hỏi, không phải một lần `.fit()`. Candidate, điều kiện chấm, calibrator và model tái dùng là các đơn vị khác nhau.

| Đợt | Câu hỏi và quy mô | Kết quả tiêu biểu → quyết định |
| --- | --- | --- |
| 1 · 25/10 | Pipeline v2; 4 run CPU/Colab; LSTM lookback 10/30/60 | Train Mean thắng Val RMSE 0,0139814. LSTM30 Val 0,0140327, Test 2025 0,0198583; Zero Test 0,0199172. Giữ baseline và tính tái lập. |
| 2 · 29/10 | Robustness; 63 candidate theo feature/seed/fold | Returns mean RMSE: Ridge 0,016403; LSTM 0,016432; XGB 0,016706; Zero 0,016390. Bộ gọn tốt hơn bộ 16 feature trong lượt này, chưa vượt baseline ổn định. |
| 3 · 29/10 | Audit ba nguồn; 112 điều kiện so Yahoo/Vietcap | Yahoo 147 Volume=0, 4 thiếu Close, 1 nến lỗi; Vietcap 2/0/0. Ridge returns Vietcap RMSE 0,016354, Yahoo 0,016372. Chọn Vietcap; audit chỉ tới hết 2025. |
| 4 · 29–30/10 | Window 56 fit mới + refinement 48 fit mới | Ridge expanding mean RMSE 0,016354 → chọn window 0,016327 → joint refinement 0,016298. Đưa Ridge6 alpha100/window3y vào đối chứng tiếp, không nói alpha100 thắng mọi fold. |
| 5 · 30/10 | Recency/bias; 13 fit mới, cùng 202 cặp 2026 | Frozen2023 RMSE 0,0207058 → refit≤2025 0,0201191 (−2,83%); +bias60 0,0201116. Refit tốt hơn bản cũ, bias giảm MAE; vẫn sát Zero 0,0201157. |
| 6 · 30/10 | Phân loại/selective; 20 base fit + 10 calibrator | Hai classifier sau sigmoid đoán giảm 202/202: Hit 59,39%, Balanced 50%. Giữ hồi quy, không chọn bằng Hit một mình. |
| 7 · 30/10 | Gap/Body A/B; 20 fit B mới + 20 artifact A tái dùng | Ridge_recent mean RMSE A→B 0,0162190 → 0,0162930; 2026 0,0201191 → 0,0204083. Giữ A với 6 returns. |
| 8 · 01/11 | Window 3y/5y/all2018; 18 điều kiện, 16 fit mới + 2 tái dùng | 993 cặp Val 2022–2025: mean RMSE 0,01707812 / 0,01709506 / 0,01710787. Giữ 3y theo tiêu chí đã khóa; lợi thế nhỏ. |

**Nguồn theo đợt:** [1](reports/training_history/runs.json) · [2](reports/robustness/20261029T131205702813Z/fold_summary.csv) · [3 audit](reports/data_audits/20261029T135735663765Z/summary.json), [3 so nguồn](reports/source_comparison/20261029T142732805710Z/primary_summary.csv) · [4 window](reports/window_comparison/20261029T150501819490Z/selected_primary_summary.csv), [4 refinement](reports/ridge_refinement/20261030T011109863274Z/primary_summary.csv) · [5](reports/recency_bias/20261030T022440928507Z/primary_summary.csv) · [6](reports/direction_selective/20261030T090621177786Z/primary_summary.csv) · [7](reports/candle_ablation/20261030T093521684942Z/primary_summary.csv) · [8](reports/final_window_comparison/20261101T014607720130Z/decision.json).

Đợt 1 dùng Yahoo v2: Train/Val/Test 1.087/493/248 mẫu, Train tới 2022, Val 2023–2024, Test 2025. Các study sau đổi nguồn/giao thức nên không so trực tiếp RMSE giữa hai đợt để suy ra accuracy tăng.

<a id="17a-đợt-9-prophet-đối-chứng-với-ridge--25112026"></a>
## 2. Đợt 9 Prophet đối chứng Ridge ngày 25/11

**36 fit Prophet mới, không fit lại Ridge.** Thử calendar và returns6, cùng nhãn return h=1, snapshot/cutoff/ngày chấm với Ridge. Mean RMSE Val: Ridge **0,01707812**, Prophet calendar **0,01722927**, returns6 **0,01738485**. Prophet returns6 raw có RMSE 2026 tốt hơn Ridge+bias khoảng **1,63%**; giữ làm challenger, không dùng 2026 đã xem để chọn lại.

[Quyết định](reports/prophet_comparison/20261125T095057251991Z/decision.json) · [kiểm chứng số fit](reports/prophet_comparison/20261125T095057251991Z/verification.json).

<a id="17b-đợt-10-train-lại-ridge-lstm-và-prophet-trên-cùng-giao-thức--25112026"></a>
## 3. Đợt 10 train lại cả ba họ ngày 25/11

**72 fit = 6 Ridge + 6 Prophet + 30 LSTM pilot + 30 LSTM refit.** LSTM thử 2 cấu hình × 3 seed 42/123/2026; chọn epoch bằng 20% cuối bên trong Train, rồi fit toàn Train. Chọn lookback20/LSTM16 và lấy trung bình ba seed; không dùng nhãn năm chấm để dừng sớm.

Cùng Vietcap, h=1, train 3 năm, cutoff/ngày đích. Ridge/Prophet dùng vector cuối, LSTM dùng chuỗi vector: đối chứng pipeline, chưa cô lập riêng thuật toán. [Manifest](reports/joint_model_comparison/20261125T103911825555Z/manifest.json) · [quyết định](reports/joint_model_comparison/20261125T103911825555Z/decision.json).

## 4. Hai bảng chốt mô hình

### Bảng 1 Chọn cửa sổ bằng Validation

Giữ Vietcap, Ridge raw alpha100, 6 feature và h=1. Mỗi fold fit nhãn tới cuối năm trước, chấm năm kế tiếp; scaler chỉ fit Train. Cùng **993 cặp** (248/248/249/248). Chọn bằng **trung bình bốn RMSE năm**, không phải pooled RMSE; không dùng 2026 để chọn lại window.

| Validation | 3 năm | 5 năm | Toàn bộ từ 2018 |
| --- | ---: | ---: | ---: |
| 2022 | **0,02104458** | 0,02111200 | 0,02111200 |
| 2023 | 0,01239677 | **0,01237056** | **0,01237056** |
| 2024 | **0,01521566** | 0,01522014 | 0,01526887 |
| 2025 | **0,01965547** | 0,01967754 | 0,01968005 |
| **Mean RMSE ↓** | **0,01707812** | 0,01709506 | 0,01710787 |
| Worst-fold RMSE ↓ | **0,02104458** | 0,02111200 | 0,02111200 |

**Giữ 3 năm:** mean thấp nhất, thắng 3/4 năm, candidate tới 29/10 khớp weights phục vụ. Mức hơn chỉ khoảng 0,10–0,17%; hai CI chênh MSE đều chứa 0. Không kết luận lịch sử dài luôn kém.

[Summary](reports/final_window_comparison/20261101T014607720130Z/validation_summary.csv) · [metric từng năm](reports/final_window_comparison/20261101T014607720130Z/metrics.csv) · [CI](reports/final_window_comparison/20261101T014607720130Z/paired_validation_ci.csv).

### Bảng 2 So model cùng giao thức mới nhất

Mean Val tính trên 2022–2025. Đánh giá h=1 năm 2026 có **202 cặp**, target 06/01–29/10; Hit/Balanced dùng **197 nhãn khác 0**. Model lịch sử chấm 2026 fit nhãn tới hết 2025.

| Model | Mean RMSE Val ↓ | RMSE 2026 ↓ | MAE giá VND ↓ | Hit ↑ | Balanced ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge raw | **0,01707812** | 0,02011907 | 1.080,94 | 50,76% | 54,20% |
| Ridge+bias60 | Không dùng chọn family | 0,02011163 | 1.064,12 | **60,91%** | **56,62%** |
| LSTM trung bình 3 seed | 0,01710129 | 0,02020475 | 1.082,54 | 51,78% | 56,44% |
| Prophet returns6 raw | 0,01738485 | **0,01978407** | **1.050,63** | 57,36% | 54,02% |
| Zero Return | 0,01709511 | 0,02011574 | 1.081,70 | N/A | N/A |

**Giữ Ridge cho demo:** raw Ridge có mean Val thấp nhất trong ba họ; +bias có Hit/Balanced tốt ở nhóm chính trên và cấu hình gọn. **Prophet tốt hơn về RMSE/MAE 2026.** Các CI so model ở 2026 chứa 0. Luôn giảm đã đạt 117/197 = **59,39% Hit**, Balanced 50%; không chọn model bằng Hit một mình.

**Chỉ số:** RMSE phạt mạnh lỗi lớn; MAE giá là lệch giá tuyệt đối trung bình; Hit đo đúng dấu; Balanced là trung bình recall hai lớp. CI chứa 0 nghĩa là chênh lệch chưa rõ theo phép kiểm tra đó. RMSE return không phải phần trăm accuracy; Hit không phải xác suất đúng của từng forecast.

[Validation](reports/joint_model_comparison/20261125T103911825555Z/validation_summary.csv) · [metrics](reports/joint_model_comparison/20261125T103911825555Z/metrics.csv) · [biểu đồ](reports/joint_model_comparison/20261125T103911825555Z/comparison.png).

Đối chứng cũ 104 cặp tháng 6–10/2026 vẫn ở [period comparison](reports/period_comparison/20261030T024048531444Z/summary.csv). Nhóm tham chiếu dùng Yahoo/context/cutoff khác Ridge refit Vietcap; ưu tiên bảng cùng giao thức ở trên khi trình bày.

## 5. Nhiều bước và những lượt không train thêm

Model học trực tiếp h=1; tuần/tháng lặp trên giá vừa dự báo. Cùng 121 origin trong joint study, RMSE raw h=5/h=22: Ridge **0,040667/0,085747**, LSTM **0,039954/0,081024**, Prophet **0,039693/0,071708**, Zero **0,039999/0,076851**. Prophet có lợi về lỗi nhưng Balanced chỉ 50% vì đoán giảm một phía.

API mặc định `first_step`, dashboard mặc định `every_step`; không trộn hai chính sách. Band lấy từ 512 đường residual bootstrap đã căn tâm, block5; active factor **1×**, every-step không dùng calibration theo horizon. Sửa bootstrap/calibration/UI là thay đổi phần mềm, không phải train lại Ridge. Không gán coverage thật 80% cho phân vị mô phỏng.

[Metric nhiều bước](reports/joint_model_comparison/20261125T103911825555Z/metrics.csv) · [calibration](configs/recursive_band_calibration.json) · [nhật ký gốc, gồm cả lỗi và kết quả kém](reports/training_history/research_notes.json).

## 6. Bundle phục vụ và giới hạn

`models/local_demo.json` trỏ **ridge6_20261029**: scaler + Ridge alpha100, 6 returns, train 3 năm, nhãn cuối 29/10/2026; bias/residual đóng băng. API/UI không tự train hay đổi calibration. [Manifest](models/local_demo/ridge6_20261029/manifest.json).

**Không gán điểm model lịch sử fit≤2025 cho bundle refit tháng 10.** Các năm đã xem nhiều lần không còn là holdout mới; chưa có xác nhận forward độc lập đủ để cam kết accuracy/lợi nhuận. Lịch HOSE và tính point-in-time của toàn bộ giá điều chỉnh chưa được chứng nhận. [Lịch sử mở tập đánh giá](reports/holdout_exposures.json) · [forward ledger](ARCHITECTURE.md#forward-ledger).

**Kết luận:** giữ Ridge6+bias60 theo Validation và các đối chứng đã lưu; giữ LSTM/Prophet làm challenger. Giá trị đồ án là quy trình dữ liệu, chống rò rỉ, đối chứng và ứng dụng có thể truy vết. Cần dự báo và nhãn mới để kiểm tra lợi thế tương lai.
