# Nhật ký training và bằng chứng chọn model FPT

**Cập nhật ngày 25/11/2026 · dữ liệu nghiên cứu dừng ở 29/10/2026.** Sau đợt 9 (36 fit Prophet), bổ sung đợt 10: train lại Ridge/LSTM/Prophet với 72 lời gọi fit, gồm cả pilot chọn epoch và full refit LSTM. Không tải thêm giá hoặc thay model API. CSV, protocol, prediction và artifact trong các liên kết là bằng chứng gốc.

**Cấu hình đang giữ:** `StandardScaler → Ridge(alpha=100)`, 6 feature lợi suất, cửa sổ train 3 năm. Demo mặc định dùng `Ridge+bias60`; giữ Ridge thô và Zero Return để đối chứng. **Lý do và số liệu chốt model nằm ở mục 18.**

## Cách đọc số liệu

| Chỉ số | Ý nghĩa và cách đọc |
| --- | --- |
| RMSE log return ↓ | Sai số dự báo lợi suất logarit; phạt mạnh các sai số lớn. Không phải phần trăm accuracy. |
| MAE giá điều chỉnh ↓ | Sai lệch giá tuyệt đối trung bình, đơn vị VND. |
| Hit rate ↑ | Tỷ lệ đoán đúng hướng trên các nhãn có return khác 0; phải ghi rõ mẫu số. |
| Balanced Accuracy ↑ | Trung bình khả năng nhận diện tăng và giảm; baseline luôn đoán một hướng đạt 50% khi có đủ hai lớp. |
| Coverage P10–P90 | Tỷ lệ giá thật ở ngày đích nằm trong band. Mục tiêu danh nghĩa 80% khác với accuracy của đường điểm. |
| Interval score ↓ | Đánh giá cả độ rộng band và mức bỏ sót giá thật; band rộng hơn không tự động tốt hơn. |

Chỉ so trực tiếp các hàng **trong cùng một bảng có cùng ngày đích và nhãn**. Các study khác nguồn, giai đoạn hoặc cohort không tạo thành một đường “accuracy tăng dần”. Năm 2026 đã được xem nhiều lần: đây là nghiên cứu hồi cứu, chưa phải một holdout mới hay kiểm chứng dự báo phát trước sự kiện.

## 1. Tổng quan 8 đợt ban đầu và các đối chứng bổ sung

“8 đợt” là 8 nhóm câu hỏi nghiên cứu, **không phải chỉ 8 lần gọi fit**. Một đợt có nhiều model/cấu hình; số candidate, điều kiện chấm và fit mới là các đơn vị khác nhau.

| Đợt / ngày | Câu hỏi và quy mô | Thông số tiêu biểu trong đợt | Quyết định |
| --- | --- | --- | --- |
| **1 · 25/10** | Chuẩn hóa pipeline v2; 4 run CPU/Colab; LSTM lookback 10/30/60 | LSTM30: Val RMSE **0,0140327**, Test 2025 **0,0198583**. Train Mean tốt nhất Val: **0,0139814** | Giữ pipeline có nhãn/split/scaler rõ và khả năng tái lập. Chưa chọn Ridge làm bộ cuối từ đợt này. |
| **2 · 29/10** | Robustness: **63 candidate**, nhiều nhóm feature/seed/fold | Bộ returns: mean-fold RMSE Ridge **0,016403**, LSTM **0,016432**, XGBoost **0,016706**; Zero Return **0,016390** | Ưu tiên kiểm tra đầu vào gọn; các model chưa vượt baseline nhất quán. |
| **3 · 29/10** | Audit Yahoo/Vietcap/KBS; **112 điều kiện** so Yahoo/Vietcap | Yahoo: **147** dòng Volume=0, **4** thiếu Close, **1** nến lỗi. Vietcap: **2** dòng Volume=0, **0** thiếu Close/nến lỗi trong snapshot audit | Chọn Vietcap làm nguồn chính cho nghiên cứu sau và bundle demo; KBS dùng kiểm tra chéo. |
| **4 · 29–30/10** | Window **56 fit mới** + Ridge refinement **48 fit mới** | Mean-fold RMSE Ridge: control expanding **0,016354** → chọn window **0,016327**; joint refinement **0,016298** | Thu hẹp về Ridge 6 returns; `alpha=100` và cửa sổ 3 năm trở thành cấu hình dùng tiếp. |
| **5 · 30/10** | Recency/bias: **13 fit mới**, chấm cùng **202 cặp 2026** | Ridge cũ **0,0207058** → refit tới 2025 **0,0201191** RMSE (**−2,83%**). Thêm bias60: **0,0201116**, Hit **60,91%**, Balanced **56,62%** | Refit có ích so bản cũ; giữ bias60 cho demo, nhưng lợi thế RMSE so Zero Return rất nhỏ. |
| **6 · 30/10** | Phân loại tăng/giảm và selective: **20 base + 10 calibrator** | Mean-fold Balanced: Ridge_shared **53,36%**, Logistic raw **51,83%**, XGB raw **49,82%**. Hai classifier sau sigmoid đều đoán giảm 202/202 ở 2026, Balanced **50%** | Chưa đưa nhánh phân loại/chưa đủ tín hiệu vào bản phục vụ chính. |
| **7 · 30/10** | Gap/Body A/B: **20 fit B mới**, đối chiếu **20 artifact A tái dùng** | Ridge_recent mean RMSE **0,0162190 → 0,0162930**; riêng 2026 **0,0201191 → 0,0204083**, Hit **50,76% → 44,67%** | Giữ A: 6 feature lợi suất. Tách Gap/Body chưa cải thiện ổn định. |
| **8 · 01/11** | So 3 năm/5 năm/toàn bộ từ 2018: **18 điều kiện, 16 fit mới, 2 tái dùng** | 993 cặp Validation 2022–2025: mean RMSE **0,01707812 / 0,01709506 / 0,01710787** | Giữ 3 năm theo quy tắc Validation đã khóa. Chênh lệch nhỏ, CI chứa 0; không đổi bundle đang chạy. |
| **9 · 25/11** | Prophet calendar/returns6: **36 fit mới**, 4 cấu hình/nhánh; cùng snapshot/cutoff/ngày với Ridge | Mean Validation Ridge **0,01707812**, Prophet calendar **0,01722927**, returns6 **0,01738485**. Đối chứng 2026 returns6 raw **0,01978407** RMSE, tốt hơn Ridge+bias **1,63%** | Giữ Ridge theo Validation; Prophet là challenger có điểm mạnh ở 2026, chưa đủ bằng chứng thay bộ phục vụ. |
| **10 · 25/11** | Train mới cả Ridge/LSTM/Prophet trên Vietcap; **72 fit** = 6 Ridge + 6 Prophet + 30 pilot LSTM + 30 full refit LSTM | Mean Validation Ridge **0,01707812**, LSTM **0,01710129**, Prophet returns6 **0,01738485**. LSTM h=1 năm 2026 **0,02020475** RMSE, Hit **51,78%** | Giữ Ridge cho API; LSTM chưa vượt Ridge+bias về h=1 trong lượt này, dù có điểm mạnh ở nhiều bước raw. Lưu đủ seed và learning curves, không thay model hoặc commit. |

Đợt 3 audit snapshot giai đoạn 2018–2025, không phải kiểm tra toàn bộ dữ liệu đến tháng 10/2026. Đợt 4 gộp hai study; kết quả tinh chỉnh theo fold không có nghĩa `alpha=100` thắng mọi giai đoạn. Bảng trên ghi một vài kết quả đại diện; không cộng tất cả quy mô thành số fit độc lập.

**Bằng chứng theo đợt:** [1 · CPU/Colab](reports/training_history/runs.json) · [2 · Robustness](reports/robustness/20261029T131205702813Z/fold_summary.csv) · [3 · Audit](reports/data_audits/20261029T135735663765Z/summary.json), [so nguồn](reports/source_comparison/20261029T142732805710Z/primary_summary.csv) · [4 · Window](reports/window_comparison/20261029T150501819490Z/selected_primary_summary.csv), [Ridge refinement](reports/ridge_refinement/20261030T011109863274Z/primary_summary.csv) · [5 · Recency](reports/recency_bias/20261030T022440928507Z/primary_summary.csv) · [6 · Classifier](reports/direction_selective/20261030T090621177786Z/primary_summary.csv) · [7 · Gap/Body](reports/candle_ablation/20261030T093521684942Z/primary_summary.csv) · [8 · Window cuối](reports/final_window_comparison/20261101T014607720130Z/validation_summary.csv).

## 2. Đợt đầu: Ridge, XGBoost và LSTM so với baseline

**Phạm vi:** pipeline v2 trên Yahoo; Train 2018–2022 (**1.087 mẫu**), Validation 2023–2024 (**493**), Test 2025 (**248**), sau xử lý và lọc context chung. Chọn bằng **RMSE Validation**, không chọn bằng điểm Test.

| Model | RMSE Validation ↓ | RMSE Test 2025 ↓ |
| --- | ---: | ---: |
| Zero Return | 0,0140950 | 0,0199172 |
| Train Mean | **0,0139814** | 0,0200217 |
| Linear Regression | 0,0140515 | 0,0200796 |
| Ridge tham chiếu | 0,0140353 | 0,0200551 |
| XGBoost tham chiếu | 0,0140460 | 0,0200173 |
| LSTM30 | 0,0140327 | **0,0198583** |

**Bài học:** LSTM30 tốt nhất trong nhóm LSTM đã thử và có Test RMSE thấp nhất ở bảng này; Train Mean mới là lựa chọn theo Validation của lượt v2. Vì vậy không dùng đợt đầu để nói Ridge luôn thắng LSTM/XGBoost.

Bốn run CPU/Colab tái lập LSTM30 với Val RMSE 0,014032665 và Test RMSE 0,019858318. Đây là bằng chứng chạy lại cùng giao thức, không phải bốn lần accuracy tăng. [Manifest và metric](models/experiments/20261025T124951351761Z/manifest.json) · [learning curves](reports/experiments/20261025T124951351761Z/learning_curves.png).

<a id="3-đối-chứng-recency-và-bias-trên-cùng202-cặp2026"></a>

## 3. Đối chứng recency và bias trên cùng 202 cặp năm 2026

**Phạm vi:** cùng 202 cặp nhãn Vietcap đến 29/10/2026; Hit/Balanced tính trên **197 nhãn khác 0**, loại 5 nhãn đứng giá. Model refit lịch sử chỉ học nhãn đến **31/12/2025**; bias dùng sai số đã có đáp án tại từng origin.

| Strategy lịch sử | RMSE return ↓ | MAE giá (VND) ↓ | Hit /197 | Balanced |
| --- | ---: | ---: | ---: | ---: |
| Ridge frozen train ≤2023 | 0,0207058 | 1.114,18 | 43,15% | 49,96% |
| Ridge refit train ≤2025 | 0,0201191 | 1.080,94 | 50,76% | 54,20% |
| Ridge refit ≤2025 + bias60 | **0,0201116** | 1.064,12 | **60,91%** | **56,62%** |
| Ridge monthly refit | 0,0201124 | 1.074,00 | 52,79% | 54,52% |
| Ridge monthly refit + bias60 | 0,0201704 | **1.063,57** | 57,87% | 54,25% |
| Zero Return | 0,0201157 | 1.081,70 | N/A | N/A |

![Đối chứng Ridge trước/sau refit và bias](docs/assets/training/01_recency_bias.png)

**Đọc kết quả:** refit tới 2025 giảm RMSE khoảng **2,83% so Ridge frozen 2023**. Bản refit cố định + bias60 có RMSE thấp nhất trong bảng, nhưng chỉ thấp hơn Zero Return khoảng **0,020%**; MSE skill khoảng **+0,041%**, CI mô tả chứa 0. Monthly+bias có MAE thấp hơn một chút nhưng RMSE và Balanced kém hơn bản refit cố định+bias: không phải mọi tiêu chí đều cùng tốt lên.

Tập có 117 phiên giảm và 80 phiên tăng. **Luôn đoán giảm đạt Hit 117/197 = 59,39%, Balanced 50%**. Zero Return không phát hướng nên Hit/Balanced là N/A, không gán 50%.

[Bảng gốc](reports/recency_bias/20261030T022440928507Z/primary_summary.csv) · [protocol](reports/recency_bias/20261030T022440928507Z/protocol.json). Các điểm trên thuộc model lịch sử, không phải kết quả tương lai của bundle train đến 29/10/2026.

## 4. So các model trên cùng 104 ngày tháng 6–10/2026

**Phạm vi:** 104 cặp ngày đích 01/06–29/10/2026; Hit/Balanced trên **99 nhãn khác 0**. Mỗi điểm là dự báo **một bước**, neo từ giá origin thực tế; không phải chạy đệ quy một lần từ tháng 6 đến tháng 10.

| Model lịch sử | RMSE return ↓ | MAE giá (VND) ↓ | Hit /99 | Balanced |
| --- | ---: | ---: | ---: | ---: |
| Ridge tham chiếu | 0,0170783 | 787,96 | 45,45% | 49,17% |
| XGBoost tham chiếu | 0,0172463 | 810,83 | 38,38% | 41,99% |
| LSTM tham chiếu | 0,0168315 | 786,38 | 47,47% | 50,83% |
| Ridge refit ≤2025 | 0,0168589 | 781,62 | 50,51% | 55,13% |
| Ridge refit ≤2025 + bias60 | 0,0167760 | **767,28** | **62,63%** | **57,95%** |
| Zero Return | **0,0167746** | 773,51 | N/A | N/A |

![Giá thực tế và dự báo trên cùng ngày đích](docs/assets/training/03_actual_predictions.png)

**Kết luận có thể nói:** Ridge cập nhật+bias có MAE giá và khả năng phân biệt hướng tốt hơn các model tham chiếu trong đoạn này; RMSE vẫn sát và hơi kém Zero Return. **Không nói Ridge luôn tốt nhất về mọi chỉ số.**

Nhóm tham chiếu dùng model/context Yahoo; Ridge refit dùng Vietcap và cutoff train mới hơn. Cùng ngày chấm và nhãn giúp so các phương án thực tế, nhưng không tách riêng tác động thuật toán khỏi tác động nguồn/feature/cutoff. [Metric gốc](reports/period_comparison/20261030T024048531444Z/summary.csv) · [prediction từng ngày](reports/period_comparison/20261030T024048531444Z/predictions.csv.gz).

## 5. Vì sao không chọn các nhánh thử thêm?

| Nhánh | Đối chứng và kết quả chính | Quyết định |
| --- | --- | --- |
| Phân loại tăng/giảm + selective | Mean-fold Balanced 2022–2024: Ridge_shared **53,36%**, Logistic raw **51,83%**, XGBoost raw **49,82%**. Sau sigmoid, hai classifier đoán giảm 202/202 ở 2026: Hit **59,39%**, Balanced **50%** | Chưa đủ bằng chứng thay nhánh hồi quy; không sửa ngưỡng theo điểm 2026 đã xem. |
| Tách Gap/Body | A dùng 6 returns; B thay log return bằng Gap + Body (7 feature). Ridge_recent mean-fold RMSE **0,0162190 → 0,0162930**; năm 2026 **0,0201191 → 0,0204083** | Giữ A. B hữu ích ở vài năm nhưng chưa ổn định. |

Gap = `log(Open_t / Close_prev)`; Body = `log(Close_t / Open_t)`. Hai giá trị chỉ có đủ sau đóng cửa phiên origin; không dùng Open tương lai. Thử nghiệm không thêm đồng thời ba cột phụ thuộc tuyến tính Log_Return/Gap/Body.

[Classifier: metric và quyết định](reports/direction_selective/20261030T090621177786Z/metrics.csv) · [Gap/Body: metric](reports/candle_ablation/20261030T093521684942Z/metrics.csv), [biểu đồ A/B](docs/assets/training/02_gap_body.png). Kết quả chưa cải thiện cũng được giữ làm bằng chứng, không coi đây là chứng minh phân loại hoặc Gap/Body luôn không phù hợp.

## 6. Bộ đang phục vụ khác bộ dùng để chấm lịch sử

`models/local_demo.json` trỏ bundle **`ridge6_20261029`**: `StandardScaler → Ridge(alpha=100)`, 6 feature, cửa sổ 3 năm, nhãn train cuối **29/10/2026**. Bias và residual được đóng băng khi tạo bundle; mở API/UI không tự fit hoặc cập nhật calibration.

Backtest 2026 dùng **model lịch sử train trước các ngày đích**, không dùng bundle tháng 10 chấm ngược tháng 1–10. Chưa có bằng chứng forward độc lập đủ để gán các điểm ở mục 3–4 cho bundle đang phục vụ.

[Manifest local và SHA256](models/local_demo/ridge6_20261029/manifest.json) · [bundle nguồn](reports/recency_bias/20261030T022440928507Z/shadow_bundle.json) · [quy tắc forward ledger](ARCHITECTURE.md#forward-ledger).

## 7. Quy tắc ghi lượt training và chọn model

Mỗi study phải ghi câu hỏi, biến thay đổi, nguồn/snapshot, train/validation/evaluation cutoff, baseline, ngày origin/target, prediction, metric và quyết định. Tách **fit mới / tái dùng / chỉ suy luận**, giữ cả kết quả không cải thiện và lỗi chạy.

Scaler chỉ fit Train; mẫu có nhãn vượt cutoff bị loại khỏi Train. Chọn cấu hình bằng Validation, rồi chấm giai đoạn sau. Khi đã xem một tập nhiều lần để phát triển tiếp, không tiếp tục gọi nó là Test độc lập. [Lịch sử mở dữ liệu đánh giá](reports/holdout_exposures.json).

Unit test và replay CPU/Colab/HTTP xác nhận phần mềm, artifact và tính tái lập; số test đạt không phải số phép thử chứng minh accuracy tăng.

## 8. Mở rộng inference và Studio — 30/10/2026

**0 fit mới.** API lặp model h=1 để mô phỏng nhiều bước, tối đa 23 bước từ snapshot, kèm 512 đường residual bootstrap. Các nút ngày/tuần/tháng là khung lịch dự kiến, chưa trừ lịch nghỉ HOSE. Mở rộng giao diện không tạo thêm điểm Test. [Kiểm chứng Studio](reports/verification/forecast_studio_20261030/checks.json).

## 9. Gom tài liệu và dọn kiến trúc — 31/10/2026

**0 fit mới.** Giữ README, TRAINING_HISTORY và ARCHITECTURE ở gốc; ghi chú nghiên cứu cũ nằm trong [registry có hash](reports/training_history/research_notes.json). Model, dữ liệu và kết quả cũ được giữ để tái lập. [Kiểm chứng local](reports/verification/local_ridge_demo/checks.json).

## 10. Rút gọn dashboard và notebook — 31/10/2026

**0 fit mới.** Dashboard giữ Tổng quan, Dự báo, Đối chứng và Hành trình model; bỏ các màn trùng nội dung tài liệu. Notebook trùng được gộp, CSV/JSON/protocol/source snapshot và weights nghiên cứu vẫn được giữ. Đây là thay đổi trình bày, không tăng độ chính xác.

## 11. Sửa quy tắc cộng bias nhiều bước — 01/11/2026

**0 fit mới.** `recursive-ridge6-v1` cộng bias60 ở mọi bước. Bản `v2` chỉ cộng ở bước 1, từ bước 2 dùng Ridge thô trên context đã dự báo. Một replay cùng snapshot ghi nhận: h=1 giữ **−0,43%**; tuần **−2,19% → −0,46%**; tháng **−8,69% → −1,97%**.

Đây là thay cách sử dụng cùng model, **không phải so accuracy bằng giá thật**. Lựa chọn “Mỗi bước · cách cũ” được đưa lại vào UI ở mục 16; không xem v2 là chế độ duy nhất hiện có. [Replay trước/sau](reports/recursive_bootstrap/20261101T011353369474Z/serving_before_after.json).

## 12. Căn tâm residual bootstrap — 01/11/2026

**0 fit mới.** `v3` giữ nguyên đường điểm của v2; lấy 60 residual đã có nhãn, trừ trung bình **cả pool**, rồi circular block-bootstrap (block 5, 512 paths). Không ép tổng nhiễu từng đường hoặc từng block về 0.

Cùng **122 origin**, model lịch sử train ≤2025, bias chỉ bước đầu:

| Ridge+bias60 | Coverage v2 → v3 | Interval score v2 → v3 ↓ |
| --- | ---: | ---: |
| h=5 | 74,59% → **82,79%** | 0,15995 → **0,14570** |
| h=21 | 63,11% → **77,05%** | 0,43387 → **0,31582** |

Đường điểm, RMSE và Hit không đổi. Tập này khác cohort 121 origin của mục 13; không so chéo để nói chất lượng tăng. Origin/target chồng lấp; mẫu không chồng lấp chỉ còn 25 ở h5 và 6 ở h21.

[Metric và baseline đầy đủ](reports/recursive_bootstrap/20261101T011353369474Z/metrics.csv) · [CI mô tả](reports/recursive_bootstrap/20261101T011353369474Z/paired_comparison.csv) · [kiểm chứng](reports/recursive_bootstrap/20261101T011353369474Z/verification.json).

## 13. Backtest đúng hàm forecast h=5/h=22 và calibration — 01/11/2026

**0 fit mới.** Chạy chính `forecast()` với raw/features cắt đến từng origin, model lịch sử train nhãn ≤31/12/2025. Cùng **121 origin 06/04–29/09/2026**, có đủ nhãn 22 quan sát tiếp theo; chỉ dùng sai số đã trưởng thành.

| Horizon | Model lịch sử | RMSE return tích lũy ↓ | Coverage band |
| --- | --- | ---: | ---: |
| 5 phiên | Ridge+bias60 | 0,040563 | 83,47% |
| 5 phiên | Zero Return | **0,039999** | N/A |
| 22 phiên | Ridge+bias60 | 0,085079 | 77,69% |
| 22 phiên | Zero Return | **0,076851** | N/A |

**Kết luận:** đường điểm nhiều bước chưa vượt baseline. Chọn hệ số band bằng target ≤30/06 rồi chấm 62 origin từ 01/07: coverage Ridge+bias còn **74,19% ở h5**, **67,74% ở h22**. Rolling calibration kéo h5 lên **79,03%**, nhưng interval score xấu đi **0,17170 → 0,17880**; h22 chưa có forecast đã chấm thực sự dùng band nới.

Do đó hệ số phục vụ giữ **1×**. Candidate h22 khoảng **1,47194×** chỉ tính được sau khi nhãn cuối kỳ xuất hiện, không dùng nó để chấm ngược rồi gọi là ngoài mẫu. Những backtest này dùng **bias chỉ bước đầu**, không xác nhận chế độ every_step hoặc bundle tháng 10.

[Protocol và metric](reports/horizon_calibration/20261101T012415194582Z/metrics.csv) · [rolling calibration](reports/horizon_calibration/20261101T012415194582Z/adaptive/metrics.csv) · [policy sau review](reports/horizon_calibration/20261101T012415194582Z/adaptive/reviewed_policy.json) · [policy API](configs/recursive_band_calibration.json).

## 14. Đợt cuối: train 3 năm, 5 năm hay toàn bộ từ 2018? — 01/11/2026

Giữ nguồn Vietcap, 6 feature, `StandardScaler → Ridge(alpha=100)` và h=1; **chỉ thay cửa sổ train**. Validation walk-forward 2022–2025: train tới cuối năm trước, chấm cùng các ngày của năm sau. Số mẫu từng năm **248 / 248 / 249 / 248**, tổng **993**.

Quy tắc chọn ghi trước fit: **RMSE h1 raw Ridge trung bình của bốn năm, mỗi năm trọng số bằng nhau**. Không dùng điểm 2026, bias hoặc h5/h22 để chọn lại cửa sổ.

| Năm Validation | 3 năm | 5 năm | Toàn bộ từ 2018 |
| --- | ---: | ---: | ---: |
| 2022 | **0,021045** | 0,021112 | 0,021112 |
| 2023 | 0,012397 | **0,012371** | **0,012371** |
| 2024 | **0,015216** | 0,015220 | 0,015269 |
| 2025 | **0,019655** | 0,019678 | 0,019680 |
| **Mean RMSE** | **0,01707812** | 0,01709506 | 0,01710787 |
| Worst-fold RMSE | **0,02104458** | 0,02111200 | 0,02111200 |

![Đối chứng cuối ba độ dài lịch sử train](reports/final_window_comparison/20261101T014607720130Z/comparison.png)

**Chọn 3 năm:** thấp nhất 3/4 năm, mean RMSE giảm **0,099% so 5 năm**, **0,174% so toàn bộ**. Khoảng tin cậy 95% mô tả của chênh MSE đều chứa 0: 5y−3y **[−8,524e−7; +2,476e−6]**, all−3y **[−8,527e−7; +3,205e−6]**. Đây là lợi thế nhỏ theo quy tắc đã chọn, chưa chứng minh hơn chắc chắn.

Ở chẩn đoán nhiều bước 2026, all2018+bias có RMSE thấp hơn 3y+bias tại h5 (**0,040181 so 0,040563**) và h22 (**0,084892 so 0,085079**), nhưng vẫn kém Zero Return. **Không kết luận nhiều data luôn có hại** hoặc chọn thêm model bằng chính đoạn 2026 đã xem.

Có **16 fit mới / 18 điều kiện** vì hai điều kiện 5y và all2018 ở các cutoff đầu dùng đúng cùng dữ liệu nên tái dùng weights. Ba candidate train tới 29/10/2026 có lần lượt **746 / 1.244 / 2.150 mẫu**; chỉ lưu cho dự báo sau cutoff, không chấm lại quá khứ. Candidate 3y khớp SHA256 của weights đang phục vụ, nên giữ nguyên bundle.

[Protocol](reports/final_window_comparison/20261101T014607720130Z/protocol.json) · [validation summary](reports/final_window_comparison/20261101T014607720130Z/validation_summary.csv) · [CI](reports/final_window_comparison/20261101T014607720130Z/paired_validation_ci.csv) · [metric các horizon](reports/final_window_comparison/20261101T014607720130Z/metrics.csv) · [manifest/weights](reports/final_window_comparison/20261101T014607720130Z/manifest.json) · [decision](reports/final_window_comparison/20261101T014607720130Z/decision.json).

## 15. Chọn ngày và các biểu đồ phân tích — 01/11/2026

**0 fit mới.** UI bổ sung ngày đích, nến/đường giá, phân tích snapshot, biểu đồ return từng bước, thay đổi tích lũy, độ rộng band và sơ đồ giải thích. Các chỉ báo quan sát không tự trở thành đầu vào Ridge. Giới hạn ngày phụ thuộc snapshot và tối đa 23 bước; chưa xác minh lịch nghỉ HOSE. [Biên bản kiểm chứng](reports/verification/dashboard_custom_date_20261101.json).

## 16. Đối chiếu hai cách sử dụng bias60 — 21/11/2026

**0 fit mới.** Cùng weights và calibration `ridge6_20261029`; cả hai dùng residual bootstrap đã căn tâm. Dashboard mặc định **Mỗi bước · cách cũ** (`every_step`); API khi thiếu `bias_mode` mặc định **Chỉ bước đầu** (`first_step`).

Cùng snapshot 29/10/2026, giá gốc **52.700 VND**:

| Ngày đích dự kiến | Số bước | Mỗi bước · cách cũ | Chỉ bước đầu |
| --- | ---: | ---: | ---: |
| 30/10/2026 | 1 | 52.471 VND (−0,43%) | 52.471 VND (−0,43%) |
| 23/11/2026 | 17 | 48.970 VND (−7,08%) | 51.786 VND (−1,73%) |
| 27/11/2026 | 21 | 48.120 VND (−8,69%) | 51.666 VND (−1,96%) |

Đây là **đối chiếu hai kịch bản suy luận, chưa chấm bằng giá thật**. Backtest h5/h22 ở trên dùng first_step; every_step giữ band 1× và chưa được kiểm chứng riêng ở các horizon đó. Không lấy độ dốc rõ hơn để kết luận model chính xác hơn.

## 17. Quan sát XGBoost và LSTM trên dashboard local — 23/11/2026

**0 fit mới.** Thử nạp artifact tham chiếu Yahoo đã lưu (train tới 2022, chọn trên 2023–2024) và suy luận từ cùng đầu vào Vietcap 29/10/2026, giá origin 52.700 VND. Kết quả một phiên: Ridge+bias đang dùng **52.471,30**, Ridge tham chiếu **52.855,80**, XGBoost **52.744,09**, LSTM **52.763,54 VND**.

Khác nguồn/cutoff/feature giữa bundle và tham chiếu; đây là quan sát phản ứng, không phải điểm accuracy. Replay trên 248 cặp Yahoo 2025 khớp dự báo cũ dưới **1e−15 log return**: tái lập, không train hay cải thiện model.

Sau khi tham khảo, đã gỡ phần thử khỏi UI/API theo yêu cầu. Artifact nghiên cứu và bảng so sánh lịch sử vẫn giữ. [Bộ tham chiếu](models/experiments/20261025T124951351761Z/manifest.json) · [metric v2 đã tái lập](reports/training_history/metrics_over_runs.csv).

## 17a. Đợt 9: Prophet đối chứng với Ridge — 25/11/2026

**Câu hỏi:** Prophet có tốt hơn Ridge6 đang dùng không, khi giữ cùng bài toán, nguồn FPT và giao thức thời gian? Đây là yêu cầu nghiên cứu mới sau 8 đợt ban đầu; không ghi đè kết quả cũ hoặc tự thay model.

### Mô hình và giao thức đã khóa trước fit

Prophet mô tả `y` bằng xu hướng, mùa vụ và tùy chọn biến hồi quy. Trong thử nghiệm này, **`ds` là ngày origin, `y` là return log phiên kế tiếp**; không phải fit mức Close rồi so sai số mức giá với sai số return của Ridge. Prophet dùng Stan để ước lượng MAP; Ridge dùng pipeline scikit-learn đã lưu. Xem [Quick start chính thức](https://meta.github.io/prophet/docs/quick_start.html) và [regressor](https://meta.github.io/prophet/docs/seasonality,_holiday_effects,_and_regressors.html).

- **Prophet_calendar:** chỉ ngày origin và lịch sử nhãn return; không nhận 6 feature Ridge.
- **Prophet_returns6:** thêm đúng 6 feature return của Ridge, biết sau đóng cửa origin. Chuẩn hóa regressor được fit trên Train; không dùng Open/High/Low/Volume hoặc giá thật ở tương lai.
- **Cùng snapshot Vietcap đến 29/10/2026**, SHA đã kiểm tra; cùng cửa sổ 3 năm, label cutoff và cohort với đợt 8. Không lấy thêm dữ liệu sau snapshot để train hoặc chọn cấu hình.
- **4 cấu hình/nhánh:** changepoint prior `0.01/0.05` × yearly `False/3`; giữ weekly bậc 3, không daily/holiday, 10 changepoint, seasonality prior 1, regressor prior 0,1. Đây là lưới nhỏ đã định trước; không mở rộng sau khi xem 2026.
- **32 fit Validation:** 2 nhánh × 4 cấu hình × 4 năm 2022–2025. Chọn riêng mỗi nhánh bằng mean h=1 RMSE raw theo năm; cả hai chọn `cp005_y0` — prior 0,05, không mùa vụ năm. Selection được lưu trước khi tạo forecast Prophet 2026.
- **2 fit train ≤31/12/2025:** dùng chấm 2026. **2 fit tới 29/10/2026:** candidate nghiên cứu, không đưa vào điểm backtest 2026. Tổng **36 fit FPT mới**, **0 fit Ridge mới**. Kiểm tra cài đặt trên dữ liệu giả không tính vào 36 fit.
- **2026 là đối chứng hồi cứu đã xem**, không phải holdout mới. Val 2022–2025 cũng đã được dùng trong các nghiên cứu trước; kết quả có tính thích nghi, không phải thử nghiệm xác nhận độc lập.

### A. Chọn cấu hình trên cùng 993 cặp Validation

Mỗi năm fit bằng nhãn tới cuối năm trước, chấm các ngày năm sau; **248/248/249/248 cặp**, mean là trung bình bốn năm bằng trọng số. Ví dụ fold 2025 có 747 mẫu train, origin từ 2022 đến cuối 2024; không đưa nhãn 2025 vào fit. Bảng dùng hai cấu hình Prophet đã chọn, không trộn mọi candidate thành một model.

| Validation | Ridge raw | Prophet calendar raw | Prophet returns6 raw | Zero Return |
| --- | ---: | ---: | ---: | ---: |
| 2022 | 0,02104458 | 0,02101941 | **0,02094349** | 0,02106447 |
| 2023 | 0,01239677 | 0,01265614 | 0,01296685 | **0,01237560** |
| 2024 | **0,01521566** | 0,01522536 | 0,01522505 | 0,01540231 |
| 2025 | 0,01965547 | 0,02001617 | 0,02040403 | **0,01953806** |
| **Mean RMSE ↓** | **0,01707812** | 0,01722927 | 0,01738485 | 0,01709511 |

**Đọc kết quả:** Ridge có mean thấp nhất trong bảng; calendar cao hơn **0,89%**, returns6 cao hơn **1,80%**. Prophet không thua mọi năm: tốt hơn Ridge năm 2022, nhưng kém cả ba năm còn lại. Train Mean (không đưa vào bảng để gọn) có mean **0,01708643**. CI mô tả chênh MSE Prophet−Ridge: calendar **[−0,000000144; +0,000010]** chứa 0; returns6 **[+0,00000410; +0,000016]** nghiêng về Ridge trong Val này. Không diễn giải thành bảo đảm thắng tương lai.

### B. Chấm h=1 năm 2026 trên đúng cùng ngày đích

**202 cặp**, origin 05/01–28/10, target **06/01–29/10/2026**; Hit/Balanced trên **197 nhãn khác 0**. Weights lịch sử của cả Ridge/Prophet chỉ fit nhãn ≤31/12/2025, cùng 747 mẫu. Khi chấm một bước, mỗi dự báo neo lại vào **Close thật của origin đó**, không phải một đường đệ quy từ tháng 1.

| Model | RMSE log return ↓ | MAE giá VND ↓ | Hit ↑ | Balanced ↑ |
| --- | ---: | ---: | ---: | ---: |
| Ridge raw | 0,02011907 | 1.080,94 | 50,76% | 54,20% |
| **Ridge+bias60 — phương án đang giữ** | 0,02011163 | 1.064,12 | **60,91%** | 56,62% |
| Prophet_calendar raw | 0,01985860 | 1.060,72 | **60,91%** | **57,61%** |
| Prophet_calendar+bias60 | 0,02010534 | 1.070,16 | 52,28% | 47,77% |
| Prophet_returns6 raw | **0,01978407** | **1.050,63** | 57,36% | 54,02% |
| Prophet_returns6+bias60 | 0,02004172 | 1.060,59 | 55,84% | 51,95% |
| Zero Return | 0,02011574 | 1.081,70 | N/A | N/A |
| Train Mean | 0,02023819 | 1.094,53 | 40,61% | 50,00% |

**Prophet có điểm mạnh thật trong đoạn này:** returns6 raw giảm RMSE **1,63%**, MAE giá **1,27%** so Ridge+bias60; calendar raw có Hit bằng Ridge+bias và Balanced cao hơn khoảng 0,99 điểm %. Tuy vậy returns6 raw có Hit/Balanced thấp hơn Ridge+bias, và cả hai Prophet kém Ridge về mean Validation. Không kết luận “Prophet không dùng được”, cũng không chọn lại chỉ vì năm 2026 thuận lợi.

**Bias không tốt cho mọi model:** thử cùng quy tắc tối đa 60 sai số, tối thiểu 20 nhãn đã chín; chỉ dùng các forecast trước có target ≤origin hiện tại. Hai Prophet raw tốt hơn chính bản +bias về RMSE h=1; calendar+bias còn Balanced dưới 50%. Vì vậy không sao chép mặc định bias60 của Ridge sang Prophet.

**Độ chắc chắn:** mọi CI chênh MSE Prophet−Ridge năm 2026 đều chứa 0. Ví dụ returns6 raw so Ridge raw: **[−0,00002633; +0,000002]**; returns6+bias so Ridge+bias: **[−0,00001177; +0,000006]**. Đây là block-bootstrap mô tả, khối 20 origin, 2.000 lần lấy mẫu; có chọn cấu hình trên lịch sử đã xem, không phải bằng chứng thống kê độc lập cho hiệu năng live.

### C. Đối chứng đệ quy h=5 và h=22

**Cùng 121 origin 06/04–29/09/2026**, giữ weights train ≤2025. Mỗi origin khởi đầu bằng 21 Close thật đã có; về sau chỉ dùng Close mô phỏng để tính feature. Chỉ lịch **ngày quan sát** tương lai được dùng để ghép nhãn lịch sử, không đưa giá thật tương lai vào predictor. Chấm cumulative return từ origin đến target, khác h=1. Các origin chồng lấp nên 121 không phải 121 mẫu độc lập. `h=22` là 22 quan sát giao dịch, không đồng nhất một tháng lịch.

| Model / cách cộng bias | RMSE h=5 ↓ | RMSE h=22 ↓ |
| --- | ---: | ---: |
| Ridge raw | 0,04066729 | 0,08574680 |
| Ridge first_step | 0,04056349 | 0,08507933 |
| Ridge every_step — cách cũ của UI | 0,04281251 | 0,10019942 |
| Prophet calendar raw | 0,03993713 | **0,07168325** |
| Prophet calendar first_step | 0,04031379 | 0,07251090 |
| Prophet calendar every_step | 0,04300468 | 0,10074741 |
| Prophet returns6 raw | **0,03969265** | 0,07170778 |
| Prophet returns6 first_step | 0,04006332 | 0,07254476 |
| Prophet returns6 every_step | 0,04284816 | 0,10077112 |
| Zero Return | 0,03999874 | 0,07685135 |
| Train Mean | 0,04069473 | 0,08551471 |

**Kết luận nhiều bước:** raw Prophet có RMSE tốt hơn Ridge/baseline trong cohort này; thêm bias từng bước làm cả hai family kém rõ ở h=22. Calendar/returns6 raw và first_step đoán giảm toàn bộ ở các horizon này: Hit **59,48% tại h=5 (116 nhãn khác 0)**, **65% tại h=22 (120 nhãn khác 0)** nhưng **Balanced 50%**. Vì vậy không dùng Hit cao để tuyên bố đã học tốt cả tăng và giảm. Các CI chênh MSE nhiều bước vẫn chứa 0; chưa chọn model/bias chính sách mới từ đoạn đã xem. UI/API giữ nguyên trong lượt nghiên cứu này.

Phép so này **chỉ kiểm tra đường điểm**: `uncertainty_samples=0`, không so band native Prophet với residual bootstrap Ridge hoặc khẳng định coverage. Ridge raw/first_step h=1/h=5/h=22 đã được tính lại từ artifact và khớp forecast cũ, nhằm kiểm tra rằng đối chứng không đổi cách tính của Ridge.

### D. Candidate, kiểm chứng và quyết định

Hai candidate train tới **29/10/2026** có 746 mẫu, lưu JSON trong `models/research/prophet_20261125T095057251991Z/` và [ZIP weights](reports/prophet_comparison/20261125T095057251991Z/weights_snapshot.zip). Ước lượng raw tại snapshot: calendar **52.446 VND**, returns6 **52.479 VND**; Ridge+bias hiện tại **52.471 VND**. Đây là các ước lượng as-of được tạo sau sự kiện, **không gán điểm accuracy hoặc xem là forward forecast**. Candidate Prophet không được gắn bias từ residual in-sample và không nạp vào API.

**Giữ Ridge cho demo theo tiêu chí Validation; giữ Prophet làm challenger nghiên cứu.** Cần một giao thức và các nhãn mới chưa xem, dự báo ghi trước target, rồi so độ ổn định trước khi quyết định thay model. Nếu nghiên cứu Prophet tiếp, cần tách câu hỏi dự báo trực tiếp mức giá khỏi bài toán return đang so; không mở rộng cấu hình để tìm số đẹp trên 2026.

![Đối chứng Prophet/Ridge theo năm và horizon](reports/prophet_comparison/20261125T095057251991Z/comparison.png)

**Bằng chứng:** [protocol trước fit](reports/prophet_comparison/20261125T095057251991Z/protocol.json) · [lưới Validation](reports/prophet_comparison/20261125T095057251991Z/validation_trials.csv) · [cấu hình đã khóa](reports/prophet_comparison/20261125T095057251991Z/selection.json) · [metric](reports/prophet_comparison/20261125T095057251991Z/metrics.csv) · [dự báo từng ngày](reports/prophet_comparison/20261125T095057251991Z/predictions.csv.gz) · [CI](reports/prophet_comparison/20261125T095057251991Z/paired_loss_ci.csv) · [manifest 36 fit](reports/prophet_comparison/20261125T095057251991Z/manifest.json) · [kiểm chứng](reports/prophet_comparison/20261125T095057251991Z/verification.json).

Kiểm chứng: JSON lưu/nạp lại của cả 36 fit cho kết quả khớp; dữ liệu/model/report cũ và output của bundle serving giữ nguyên. Toàn bộ **160 unit/regression test đạt**, gồm 4 test mới về cutoff nhãn, chọn cấu hình chỉ bằng Validation, feature đệ quy và quy tắc bias. Mã chạy `src/models/prophet_comparison.py`, config `configs/prophet_comparison_v1.json`; dependencies Prophet chỉ thuộc môi trường nghiên cứu. [Quyết định có số liệu](reports/prophet_comparison/20261125T095057251991Z/decision.json). Không commit hoặc push trong lượt này.

## 17b. Đợt 10: train lại Ridge, LSTM và Prophet trên cùng giao thức — 25/11/2026

**Mục tiêu:** kiểm tra lại đề xuất dùng LSTM bằng một đối chứng mới trên cùng nguồn FPT. LSTM lần này được train mới trên Vietcap; không lấy artifact LSTM/Yahoo cũ để gắn vào bảng. Ridge và Prophet cũng fit lại. Tên thuật toán phổ biến không phải tiêu chí chốt model; quyết định phải dựa trên cùng nhãn, thời gian và baseline.

### A. Khóa cấu hình và tách Train/Validation đúng thời gian

| Thành phần | Cấu hình / vai trò trong đợt này |
| --- | --- |
| Dữ liệu, nhãn | Snapshot Vietcap tới 29/10/2026, có hash; `y_t = log(Close_next / Close_t)`, cùng 6 định nghĩa feature lợi suất |
| Ridge | `StandardScaler → Ridge(alpha=100)` như cấu hình hiện giữ; nhận vector 6 feature ở origin |
| Prophet | `Prophet_returns6`, prior changepoint 0,05, weekly bậc 3, không yearly/daily; cấu hình đã chọn ở đợt 9, không mở rộng lưới |
| LSTM nhỏ | Chuỗi **20 phiên × 6 feature**, LSTM16 → Dropout0,3 → Dense8 ReLU → Dense1; **1.617 tham số** |
| LSTM đối chứng | Chuỗi **30 phiên × 6 feature**, LSTM32 → Dropout0,2 → Dense8 ReLU → Dense1; **5.265 tham số** |
| Huấn luyện LSTM | TensorFlow/Keras CPU; Adam0,001, clipnorm1, Huber trên target đã chuẩn hóa, L2 kernel0,0001, batch32, không shuffle, tối đa 50 epoch |
| Seed và dự báo chính | Cố định **42/123/2026**; lấy trung bình **log return** của 3 seed. Giữ cả kết quả từng seed, không chọn seed tốt nhất sau khi xem 2026 |
| Cửa sổ, cutoff | Cùng cửa sổ 3 năm; chỉ fit hàng có nhãn ≤cutoff. Val 2022–2025: train tới cuối năm trước, cùng **248/248/249/248 = 993 cặp** |
| Chọn kiến trúc LSTM | Mean RMSE theo năm của **dự báo trung bình 3 seed** thấp nhất trên Val 2022–2025; khóa trước khi tạo forecast 2026 |

**Cách chọn epoch để tránh nhìn trước:** trong mỗi tập Train 3 năm, giữ 20% hàng cuối làm *inner validation*, pilot chỉ fit phần trước đó; bỏ hàng có nhãn vượt mốc inner Train. Fit scaler feature/target chỉ trên inner Train. EarlyStopping patience7 chọn số epoch, sau đó khởi tạo lại cùng seed, fit scaler lại trên **toàn bộ Train 3 năm** và huấn luyện đúng số epoch vừa chọn. Không dùng nhãn năm đem ra chấm để dừng sớm.

Ví dụ khi chấm 2026: toàn bộ Train có 747 mẫu, nhãn ≤31/12/2025. Ba seed chọn **23/12/18 epoch** bằng đoạn inner validation vẫn thuộc dữ liệu tới 2025, rồi refit cả 747 mẫu. Nhãn 2026 chỉ dùng tính metric và hiệu chỉnh bias theo thời gian sau đó. Tài liệu chính thức: [LSTM](https://keras.io/api/layers/recurrent_layers/lstm/), [EarlyStopping](https://keras.io/api/callbacks/early_stopping/), [tái lập theo seed](https://keras.io/examples/keras_recipes/reproducibility_recipes/).

**Đếm fit:** Val có 24 cặp pilot/refit LSTM = 48 fit; chẩn đoán 2026 thêm 3 cặp = 6 fit; candidate tới 29/10 thêm 3 cặp = 6 fit. Cộng 6 Ridge + 6 Prophet = **72 lời gọi fit thật**. Trong đó có **42 model fit trên full Train** và 30 pilot trên inner Train; không gọi tất cả 72 là 72 model ứng viên độc lập. Smoke test dữ liệu giả không tính vào số fit FPT.

### B. Kết quả Validation để chọn cấu hình

| Validation | Ridge raw | LSTM trung bình 3 seed | Prophet returns6 raw | Zero Return |
| --- | ---: | ---: | ---: | ---: |
| 2022 | 0,02104458 | 0,02100012 | **0,02094349** | 0,02106447 |
| 2023 | 0,01239677 | 0,01246169 | 0,01296685 | **0,01237560** |
| 2024 | **0,01521566** | 0,01528320 | 0,01522505 | 0,01540231 |
| 2025 | 0,01965547 | 0,01966013 | 0,02040403 | **0,01953806** |
| **Mean RMSE ↓** | **0,01707812** | 0,01710129 | 0,01738485 | 0,01709511 |

LSTM20/16 được chọn với mean **0,01710129**, so LSTM30/32 **0,01711597**. LSTM được chọn tốt hơn Ridge ở 2022, nhưng kém ba năm còn lại; mean cao hơn Ridge chỉ **0,136%**. Chênh lệch nhỏ: CI mô tả chênh MSE LSTM−Ridge **[−0,000002739; +0,000003581]** chứa 0. Không kết luận Ridge luôn tốt hơn LSTM, cũng không gọi LSTM đã thắng chỉ vì một năm tốt hơn. Zero Return và Train Mean (**0,01708643**) vẫn là đối thủ rất sát.

### C. Kết quả h=1 năm 2026 — cùng 202 cặp / 197 nhãn khác 0

Model lịch sử của cả ba family chỉ fit nhãn ≤31/12/2025. Target **06/01–29/10/2026**; mỗi dự báo neo vào Close thật tại origin của chính nó. Các hàng +bias dùng tối đa 60 sai số dự báo trước đã có nhãn, tối thiểu 20 nhãn; không dùng residual fit toàn tập để làm đẹp điểm.

| Model | RMSE log return ↓ | MAE giá VND ↓ | Hit ↑ | Balanced ↑ |
| --- | ---: | ---: | ---: | ---: |
| Ridge raw | 0,02011907 | 1.080,94 | 50,76% | 54,20% |
| **Ridge+bias60 — phương án đang giữ** | 0,02011163 | 1.064,12 | **60,91%** | **56,62%** |
| LSTM trung bình 3 seed | 0,02020475 | 1.082,54 | 51,78% | 56,44% |
| LSTM+bias60 | 0,02022728 | 1.070,01 | 55,84% | 52,35% |
| Prophet returns6 raw | **0,01978407** | **1.050,63** | 57,36% | 54,02% |
| Prophet returns6+bias60 | 0,02004172 | 1.060,59 | 55,84% | 51,95% |
| Zero Return | 0,02011574 | 1.081,70 | N/A | N/A |
| Train Mean | 0,02023819 | 1.094,53 | 40,61% | 50,00% |

**Ý nghĩa:** LSTM raw có RMSE cao hơn Ridge+bias khoảng **0,46%**; Balanced gần Ridge+bias nhưng Hit thấp hơn. Prophet raw tốt nhất RMSE/MAE trong cohort này; Ridge+bias tốt nhất Hit/Balanced trong các hàng phương án chính bên trên. Thêm bias cho LSTM làm RMSE kém hơn bản raw, dù MAE giá giảm; vì vậy phải đọc nhiều cột, không chỉ tìm một chỉ số cao nhất. Baseline luôn giảm đã có Hit **117/197 = 59,39%**, Balanced50%; Hit cao một mình chưa chứng minh có lợi thế.

| LSTM riêng từng seed | RMSE 2026 ↓ | Hit ↑ | Balanced ↑ |
| --- | ---: | ---: | ---: |
| Seed42 | 0,02038597 | 52,79% | 57,49% |
| Seed123 | 0,02016372 | 49,24% | 51,93% |
| Seed2026 | 0,02016744 | 46,70% | 50,98% |

Không lấy riêng seed42 vì Balanced cao hơn Ridge+bias; seed này lại có RMSE kém nhất trong ba seed. Chính sách lấy trung bình seed đã khóa trước 2026. Tất cả CI chênh MSE của LSTM/Prophet so Ridge tại 2026 trong study này đều chứa 0; CI dùng block22, 2.000 lần lấy mẫu, có tính mô tả trên lịch sử đã xem và không bao phủ đầy đủ bất định do quá trình phát triển model.

### D. Đệ quy h=5 và h=22 — cùng 121 origin

Khởi đầu từ giá thật tại từng origin **06/04–29/09/2026**, rồi chỉ append Close dự báo. Ridge/Prophet tính lại 6 feature; LSTM dựng lại cả chuỗi 20 vector feature từ context đã mô phỏng. Chỉ dùng ngày quan sát tương lai để ghép target lịch sử, không đưa giá thật tương lai vào predictor. Có 116/120 nhãn khác 0 cho h5/h22; các origin chồng lấp không độc lập.

| Model / chính sách bias | RMSE h=5 ↓ | RMSE h=22 ↓ |
| --- | ---: | ---: |
| Ridge raw | 0,04066729 | 0,08574680 |
| Ridge first_step | 0,04056349 | 0,08507933 |
| Ridge every_step | 0,04281251 | 0,10019942 |
| LSTM raw | 0,03995382 | 0,08102438 |
| LSTM first_step | 0,04002024 | 0,08099923 |
| LSTM every_step | 0,04314290 | 0,10661619 |
| Prophet returns6 raw | **0,03969265** | **0,07170778** |
| Prophet returns6 first_step | 0,04006332 | 0,07254476 |
| Prophet returns6 every_step | 0,04284816 | 0,10077112 |
| Zero Return | 0,03999874 | 0,07685135 |

LSTM raw/first_step có RMSE tốt hơn Ridge cùng chế độ ở nhiều bước; nhưng h22 vẫn kém Zero Return. H5 raw LSTM chỉ tốt hơn Zero Return rất ít. Prophet raw có sai số tốt hơn, nhưng đoán giảm toàn bộ nên Balanced50%; LSTM raw h22 Balanced **42,95%**. Cộng bias mọi bước làm h22 kém đi ở cả ba family. Không dùng độ dốc đường dự báo làm tiêu chí chính xác. Các CI nhiều bước vẫn chứa 0. Chỉ chấm **đường điểm**, không so coverage/P10–P90 của LSTM/Prophet và không đổi UI hoặc chính sách band trong lượt này.

### E. Quyết định, bằng chứng và giới hạn

**Giữ Ridge+bias60 cho API; giữ LSTM và Prophet làm model nghiên cứu.** LSTM có kết quả cạnh tranh, đặc biệt so Ridge ở nhiều bước raw, nhưng chưa có lợi thế h=1/Validation đủ để thay bản hiện tại. Prophet là challenger về sai số ở đoạn 2026; kết quả kém hơn trên Val và CI rộng chưa hỗ trợ thay model. Đây là kết luận cho **các cấu hình đã thử**, không phải khẳng định LSTM không phù hợp với mọi bài toán cổ phiếu.

So sánh này giữ cùng nguồn, nhãn và cutoff nhưng **không phải phép tách riêng thuật toán**: LSTM có thêm chuỗi 20/30 vector, cách regularization/loss khác Ridge và có ensemble 3 seed. Chỉ có một mã FPT, số mẫu ngày ít, lịch sử đã xem nhiều lần; chưa đối chiếu toàn bộ giá điều chỉnh theo point-in-time. Muốn xác nhận cải thiện cần forecast được ghi trước target trên dữ liệu mới, không tiếp tục chọn bằng 2026.

Các candidate tới **29/10/2026** lưu riêng; Ridge fit mới có SHA-256 **khớp đúng weights serving hiện tại**. Tất cả file dữ liệu/model/evidence cũ và output API giữ nguyên. Kiểm tra độc lập đủ 72 fit: cutoff nhãn, các ngày inner validation, mean scaler đúng trên Train, hash artifact và chuỗi feature đệ quy khớp builder. Toàn bộ **166 test đạt**; không commit/push.

![Đối chứng mới Ridge, LSTM và Prophet](reports/joint_model_comparison/20261125T103911825555Z/comparison.png)

![Chọn epoch LSTM bên trong Train, không dùng nhãn 2026](reports/joint_model_comparison/20261125T103911825555Z/lstm_inner_learning_curves.png)

Loss trong hình thứ hai là Huber trên target chuẩn hóa, gồm regularization; không phải RMSE return ở bảng hay phần trăm accuracy. Đường dọc đánh dấu epoch được chọn cho từng seed; sau đó model được khởi tạo lại để fit toàn bộ Train.

**Tái lập:** `python -B -m src.models.joint_model_comparison`, config `configs/joint_model_comparison_v1.json`; mỗi lần chạy tạo study mới và 72 fit. [Protocol trước fit](reports/joint_model_comparison/20261125T103911825555Z/protocol.json) · [selection](reports/joint_model_comparison/20261125T103911825555Z/selection.json) · [Val summary](reports/joint_model_comparison/20261125T103911825555Z/validation_summary.csv) · [metrics](reports/joint_model_comparison/20261125T103911825555Z/metrics.csv) · [forecast từng ngày](reports/joint_model_comparison/20261125T103911825555Z/predictions.csv.gz) · [seed](reports/joint_model_comparison/20261125T103911825555Z/seed_stability_2026.csv) · [CI](reports/joint_model_comparison/20261125T103911825555Z/paired_loss_ci.csv) · [manifest](reports/joint_model_comparison/20261125T103911825555Z/manifest.json) · [ZIP weights](reports/joint_model_comparison/20261125T103911825555Z/weights_snapshot.zip) · [kiểm chứng](reports/joint_model_comparison/20261125T103911825555Z/verification.json) · [quyết định](reports/joint_model_comparison/20261125T103911825555Z/decision.json).

### F. Ghi chú sau đối chứng: vì sao thử LSTM nhưng vẫn giữ Ridge?

**Đây là phần phân tích bổ sung ngày 25/11/2026, 0 fit mới.** Hai đợt thực nghiệm đã được ghi riêng ở mục 17a (Prophet, 36 fit) và 17b (train lại ba family, 72 fit gồm pilot/refit). Phần giải thích này không tạo thêm một đợt training hoặc thay kết quả đã lưu.

- **Vì sao LSTM là lựa chọn hợp lý để thử:** LSTM xử lý chuỗi theo thứ tự, duy trì trạng thái bộ nhớ và có thể học quan hệ phi tuyến. Nó đã được nghiên cứu cho dự báo tài chính; chẳng hạn Fischer–Krauss dùng dữ liệu các cổ phiếu S&P 500 giai đoạn 1992–2015. Quy mô và mục tiêu của nghiên cứu đó khác bài toán một mã FPT của nhóm. [LSTM trong Keras](https://keras.io/api/layers/recurrent_layers/lstm/) · [Nghiên cứu Fischer–Krauss](https://www.sciencedirect.com/science/article/pii/S0377221717310652).
- **Ridge vẫn sử dụng thông tin thời gian:** Ridge không có trạng thái bộ nhớ như LSTM, nhưng 6 feature của nhóm đã chứa return trễ và return cộng dồn 5/20 phiên. LSTM nhận cả chuỗi vector, còn Ridge nhận lịch sử đã biểu diễn qua feature. Ridge là hồi quy có phạt L2; không có căn cứ từ thử nghiệm này để khẳng định Ridge ít được sử dụng trong thực tế. [Tài liệu Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html).
- **Một cách giải thích có thể có cho kết quả FPT:** tập Train khi chấm 2026 chỉ có 747 mẫu; Ridge học 6 hệ số hồi quy và intercept, còn LSTM nhỏ có 1.617 tham số. Các cửa sổ LSTM chồng lấp nên số mẫu không tương đương số quan sát độc lập. Đây là giả thuyết về vai trò của lượng dữ liệu và độ phức tạp; chưa có phép thử tách riêng để chứng minh ít dữ liệu là nguyên nhân LSTM chưa vượt Ridge.
- **Cần phân biệt dự báo mức giá và dự báo biến động:** nếu hôm nay giá 50.000 VND, ngày mai thật là 50.100 VND, baseline giữ nguyên giá đã chỉ sai 100 VND nhưng chưa nhận biết được phiên tăng. Một đường dự báo bám sát giá cần được đối chiếu với baseline. Nhóm hiện train return phiên kế tiếp rồi quy ra giá, nên không so trực tiếp metric với ví dụ LSTM khác mục tiêu, nguồn hoặc ngày đích.
- **Lý do chốt theo số liệu:** Ridge raw có mean Validation thấp nhất; LSTM chỉ kém 0,136% và CI chênh MSE chứa 0, nên không tuyên bố Ridge luôn hơn LSTM. Trong 2026, Prophet returns6 raw tốt nhất RMSE/MAE, Ridge+bias60 tốt nhất Hit/Balanced trong các phương án chính. LSTM raw có lợi thế so Ridge raw ở một số phép chấm nhiều bước nhưng chưa vượt h=1 của bản đang giữ. Độ phổ biến, độ phức tạp hoặc đường dự báo dốc hơn đều không thay thế được các đối chứng này.

**Cách trình bày với giảng viên:** “Nhóm đã thử LSTM vì đây là kiến trúc phù hợp để học chuỗi thời gian. Nhóm train mới trên cùng dữ liệu FPT, thử hai cấu hình với ba seed và chọn epoch bằng validation bên trong Train. Kết quả LSTM cạnh tranh nhưng chưa cải thiện đủ rõ so Ridge đang giữ; Prophet có sai số tốt hơn ở đoạn 2026 nhưng kém hơn trên Validation. Vì vậy nhóm giữ Ridge cho demo, lưu LSTM và Prophet để đối chứng, đồng thời không kết luận thuật toán nào luôn tốt nhất.”

## 18. Chốt model: chọn gì, dựa vào đâu, vì sao và như thế nào?

### Cấu hình cuối và phạm vi sử dụng

| Thành phần | Cấu hình đã giữ |
| --- | --- |
| Bài toán / horizon train | Hồi quy có giám sát; dự báo log return **phiên hợp lệ kế tiếp, h=1** |
| Nguồn / snapshot | Vietcap FPT; dữ liệu và nhãn train đến **29/10/2026** |
| Đầu vào | **6 feature:** `Log_Return`, `Return_Lag_1`, `Return_Lag_2`, `Return_Lag_5`, `Return_5`, `Return_20` |
| Pipeline / tham số | **StandardScaler → Ridge(alpha=100)** |
| Cửa sổ train | **3 năm**; candidate cùng cutoff có **746 mẫu có nhãn** |
| Hiệu chỉnh demo | **Ridge+bias60** từ sai số đã có nhãn; calibration đóng băng trong bundle |
| Đối chứng giữ lại | Ridge không bias; Zero Return; XGBoost/LSTM/Prophet và 5y/all2018 giữ để nghiên cứu |
| Phục vụ | Bundle `models/local_demo/ridge6_20261029/`; API/UI suy luận, không train trong request |
| Nhiều bước | Lặp model h=1; công bố riêng bias_mode, band và giới hạn; không phải model direct tuần/tháng |

### Bảng 1. Đối chứng các model để giải thích lựa chọn Ridge

**Cùng 104 cặp dự báo một phiên, ngày đích 01/06–29/10/2026**, dùng cùng nhãn Vietcap. RMSE và MAE tính trên cả 104 cặp; Hit/Balanced trên **99 nhãn có biến động**, bỏ 5 nhãn đứng giá. Đây là đối chứng hồi cứu hỗ trợ lựa chọn demo; bảng Validation ở dưới mới là căn cứ chốt cửa sổ train.

| Model lịch sử | RMSE return ↓ | MAE giá — VND ↓ | Hit rate /99 ↑ | Balanced Accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| **Ridge refit ≤2025 + bias60** | 0,0167760 | **767,28** | **62,63%** | **57,95%** |
| LSTM tham chiếu | 0,0168315 | 786,38 | 47,47% | 50,83% |
| XGBoost tham chiếu | 0,0172463 | 810,83 | 38,38% | 41,99% |
| Zero Return | **0,0167746** | 773,51 | N/A | N/A |

**Các model trong bảng là gì?**

- **Ridge Regression:** hồi quy tuyến tính có phạt L2 để hạn chế hệ số quá lớn. Trong bản cuối, Ridge nhận vector **6 feature lợi suất**, dự báo log return phiên kế tiếp rồi quy đổi thành giá. Dùng **scikit-learn**, pipeline `StandardScaler → Ridge(alpha=100)`.
- **Ridge refit + bias60:** vẫn là Ridge; `refit` là fit lại bằng dữ liệu đến cutoff mới hơn. `bias60` bổ sung mức hiệu chỉnh từ tối đa 60 sai số dự báo gần nhất đã có nhãn. Ở bảng này, weights lịch sử học đến cuối 2025; bias chỉ dùng thông tin đã biết tại từng origin. Bundle demo tháng 10 đóng băng cả weights và calibration.
- **XGBoost:** tập hợp các cây quyết định được xây nối tiếp, cây mới giúp giảm sai số của cả hệ. Có thể học quan hệ phi tuyến trên các feature; dùng thư viện **XGBoost**. Đây là bản hồi quy tham chiếu, khác nhánh XGBoost phân loại tăng/giảm đã thử ở đợt 6.
- **LSTM:** mạng nơron hồi quy có cơ chế bộ nhớ, học từ một chuỗi quan sát. Bản tham chiếu dùng **30 quan sát × 16 feature**, triển khai bằng **TensorFlow/Keras**. Ridge hiện tại nhận vector 6 feature, không nhận chuỗi LSTM này.
- **Zero Return:** baseline đặt return dự báo bằng 0, tức giá dự báo phiên sau bằng giá origin. Không có weights cần học và không phát tín hiệu tăng/giảm; vì vậy Hit/Balanced để N/A.

**Các thông số đánh giá bên trên nói gì?**

- **RMSE return ↓:** căn bậc hai của trung bình bình phương sai số log return; sai số lớn bị phạt mạnh hơn. Số nhỏ hơn tốt hơn. `0,0167760` không có nghĩa accuracy bằng `98,32%`.
- **MAE giá ↓:** trung bình độ lệch tuyệt đối giữa giá dự báo và giá thật cùng basis điều chỉnh. `767,28 VND` nghĩa là sai lệch tuyệt đối trung bình khoảng 767 đồng trong 104 cặp này, không phải mức sai số tối đa.
- **Hit rate ↑:** số lần đoán đúng dấu tăng/giảm chia số nhãn có biến động. Ridge đạt **62/99 ≈ 62,63%**; đây là thống kê của đoạn đã chấm, không phải xác suất chắc chắn đúng của một dự báo mới.
- **Balanced Accuracy ↑:** trung bình tỷ lệ nhận diện đúng lớp tăng và lớp giảm, giúp đọc kết quả khi số phiên tăng/giảm không bằng nhau. Luôn đoán một hướng đạt Balanced 50% khi tập có đủ hai lớp.
- **Ký hiệu ↓ / ↑:** lần lượt là thấp hơn / cao hơn tốt hơn trong phép đối chứng này. Cần xem đồng thời sai số, hướng và baseline; không chọn chỉ bằng một cột cao nhất.

**Vì sao giữ Ridge?** Trong bảng này, bản Ridge cập nhật+bias có MAE giá thấp nhất và Balanced cao nhất; RMSE gần baseline và thấp hơn LSTM/XGBoost tham chiếu. Kết hợp các study robustness, feature và refinement, nhóm giữ cấu hình tuyến tính 6 feature vì gọn, dễ kiểm tra và tích hợp API. Ridge không thắng mọi phép thử: ở pipeline v2 ban đầu, Train Mean tốt nhất Validation và LSTM tốt nhất Test RMSE (mục 2); ngay bảng này Zero Return vẫn có RMSE thấp nhất.

**Giới hạn so sánh:** nhóm tham chiếu dùng nguồn/context Yahoo và cutoff cũ hơn, còn Ridge refit dùng Vietcap và nhãn train tới 2025. Cùng ngày đích và nhãn giúp so các phương án đã xây dựng, nhưng không chứng minh riêng thuật toán Ridge tốt hơn khi giữ mọi yếu tố khác giống nhau. Không dùng điểm này làm điểm tương lai của bundle `ridge6_20261029`.

[Nguồn bảng 1 — summary và từng chỉ số](reports/period_comparison/20261030T024048531444Z/summary.csv) · [dự báo từng ngày](reports/period_comparison/20261030T024048531444Z/predictions.csv.gz) · [manifest nhóm tham chiếu](models/experiments/20261025T124951351761Z/manifest.json).

### Bảng 2. Validation chọn cửa sổ train 3 năm, 5 năm hay toàn bộ lịch sử

Giữ cùng nguồn Vietcap, 6 feature, `StandardScaler → Ridge(alpha=100)` và h=1; chỉ thay cửa sổ train. Walk-forward **2022–2025**: mỗi năm train tới cuối năm trước rồi chấm cùng ngày/nhãn của năm sau. Số cặp từng năm **248 / 248 / 249 / 248**, tổng **993**. Quy tắc chọn được ghi trước fit: **RMSE raw Ridge trung bình theo năm thấp nhất**, mỗi năm trọng số bằng nhau; không dùng điểm 2026 để chọn lại window.

| Năm Validation | 3 năm | 5 năm | Toàn bộ từ 2018 |
| --- | ---: | ---: | ---: |
| 2022 | **0,021045** | 0,021112 | 0,021112 |
| 2023 | 0,012397 | **0,012371** | **0,012371** |
| 2024 | **0,015216** | 0,015220 | 0,015269 |
| 2025 | **0,019655** | 0,019678 | 0,019680 |
| **Mean RMSE ↓** | **0,01707812** | 0,01709506 | 0,01710787 |
| **Worst-fold RMSE ↓** | **0,02104458** | 0,02111200 | 0,02111200 |

**Các cấu hình và thông số trong bảng là gì?**

- **Cửa sổ 3 năm / 5 năm:** tại mỗi cutoff, lấy các mẫu có nhãn trong 3 hoặc 5 năm gần nhất để fit. Đây là độ dài lịch sử huấn luyện, không phải số phiên đầu vào của một mẫu hoặc số năm dự báo.
- **Toàn bộ từ 2018:** dùng tất cả mẫu hợp lệ có sẵn từ lịch sử 2018 đến cutoff của từng fold; không lấy dữ liệu sau cutoff.
- **Fold / năm Validation:** một lượt học trên quá khứ rồi chấm năm kế tiếp. Ví dụ, khi chấm 2025 chỉ fit bằng nhãn có sẵn tới cuối 2024.
- **RMSE ở từng năm:** sai số log return trên đúng các ngày Validation của năm đó, đơn vị và cách đọc giống bảng 1. Scaler được fit lại chỉ trên Train của từng cấu hình/fold.
- **Mean RMSE ↓:** trung bình cộng RMSE của bốn năm; mỗi năm một trọng số bằng nhau, không phải gộp 993 sai số rồi tính một RMSE chung. **Đây là chỉ số chọn window trong protocol.**
- **Worst-fold RMSE ↓:** RMSE lớn nhất trong bốn năm, dùng xem kết quả ở năm khó nhất. Thấp hơn là tốt hơn ở những fold đã chấm; không bảo đảm ổn định trong tương lai.
- **CI 95%:** khoảng tin cậy mô tả từ block-bootstrap của chênh lệch MSE giữa các window. CI chứa 0 nghĩa là kết quả chưa đủ phân biệt chắc chắn lợi thế; không diễn giải thành xác suất 95% model thắng trong tương lai.

**Vì sao chọn cửa sổ 3 năm?**

1. **Đúng tiêu chí đã khóa:** Mean RMSE **0,01707812** thấp nhất, giảm khoảng **0,099% so 5 năm** và **0,174% so toàn bộ từ 2018**.
2. **Có hỗ trợ từ các năm riêng:** 3 năm thấp nhất **3/4 năm** và có Worst-fold RMSE thấp nhất. Năm 2023 cửa sổ dài hơn tốt hơn, nên không nói 3 năm luôn thắng.
3. **Giữ cấu hình đã kiểm chứng:** candidate 3 năm train tới 29/10/2026 có 746 mẫu và khớp SHA256 weights đang phục vụ. Vì vậy nhóm giữ bundle hiện tại, không thay model chỉ để đổi phiên bản.
4. **Lợi thế còn nhỏ:** cả hai CI chênh MSE trong mục 14 đều chứa 0. Chọn 3 năm để thống nhất bản demo theo protocol; chưa chứng minh dữ liệu cũ luôn có hại. All2018 tốt hơn 3y ở một số phép chấm nhiều bước nhưng vẫn chưa vượt Zero Return.

`alpha=100` là độ mạnh phạt L2 của Ridge, không phải số epoch hoặc độ chính xác 100%. Lượt refinement trước đó đã thử lưới alpha/window và đưa alpha100/3y thành cấu hình fold mới nhất; lượt so window cuối giữ alpha100 cố định để so lịch sử train. Cấu hình này không được tuyên bố tối ưu cho mọi giai đoạn.

[Nguồn bảng 2 — mean/worst RMSE](reports/final_window_comparison/20261101T014607720130Z/validation_summary.csv) · [metric từng năm](reports/final_window_comparison/20261101T014607720130Z/metrics.csv) · [quy tắc chọn trước fit](reports/final_window_comparison/20261101T014607720130Z/protocol.json) · [CI](reports/final_window_comparison/20261101T014607720130Z/paired_validation_ci.csv) · [quyết định](reports/final_window_comparison/20261101T014607720130Z/decision.json).

**Lời trình bày ngắn:** “Nhóm dùng bảng đối chứng để xem cả sai số giá, khả năng đoán hướng và baseline. Ridge cập nhật kèm bias có kết quả cạnh tranh trong các phương án đã thử, nên nhóm chọn cấu hình gọn để phục vụ demo. Riêng cửa sổ train, nhóm so 3 năm, 5 năm và toàn bộ lịch sử trên cùng các năm Validation 2022–2025. Cửa sổ 3 năm có Mean RMSE thấp nhất, thắng 3/4 năm và khớp bộ weights đang dùng nên nhóm giữ nguyên. Chênh lệch còn nhỏ, vì vậy nhóm tiếp tục cần dự báo và nhãn mới để kiểm tra chất lượng tương lai.”

### Cách nhóm đi từ thực nghiệm đến bộ phục vụ

**Cập nhật sau Prophet 25/11:** giữ nguyên hai bảng đối chứng ban đầu ở trên. Bổ sung mục 17a: Ridge raw vẫn có mean Validation **0,01707812**, thấp hơn Prophet calendar **0,01722927** và returns6 **0,01738485**. Prophet có RMSE tốt hơn ở 2026, nhất là nhiều bước raw, nhưng các CI 2026 chứa 0 và hướng nhiều bước thiên một lớp. Do đó Prophet được giữ làm challenger, không tự thay `ridge6_20261029`; kết luận này không phủ nhận ưu điểm sai số của Prophet trong cohort đã chấm.

**Cập nhật sau train lại ba family 25/11:** mục 17b đã fit mới cả Ridge/LSTM/Prophet, cùng Vietcap và cutoff; LSTM chọn epoch trong Train, thử 2 cấu hình × 3 seed. Mean Validation LSTM **0,01710129**, so Ridge **0,01707812**; LSTM h=1 năm 2026 RMSE **0,02020475**, so Ridge+bias **0,02011163**. Chênh lệch nhỏ và CI chứa 0; không chọn LSTM chỉ vì phổ biến, cũng không kết luận thuật toán LSTM kém nói chung. Giữ bản demo và lưu cả hai challenger để nghiên cứu, không dùng đoạn 2026 đã xem làm tiêu chí đổi model.

1. **Chuẩn bị dữ liệu và nhãn:** kiểm tra OHLCV, loại/cách ly quan sát không hợp lệ; feature chỉ dùng thông tin đến origin, nhãn là `log(Close_next / Close_t)`.
2. **Khóa giao thức theo thời gian:** Train học tham số, Validation chọn cấu hình; scaler fit trên Train, không để nhãn vượt cutoff. Các nghiên cứu sau dùng walk-forward; lịch sử đã xem không còn là holdout mới.
3. **So bằng nhiều chỉ số và baseline:** đối chiếu cùng ngày/nhãn; xem RMSE, MAE, Hit, Balanced và CI, giữ cả trường hợp baseline thắng. Chọn alpha/feature qua các study; chọn cửa sổ cuối bằng raw Ridge Validation 2022–2025.
4. **Chốt cấu hình và giữ bundle:** đối chứng mới nhất ủng hộ giữ 3y; candidate 3y tới 29/10 khớp weights hiện có nên không thay file chỉ để đổi timestamp. Điểm backtest của model train ≤2025 được tách khỏi bundle hiện tại.
5. **Đánh giá tiếp bằng dữ liệu mới:** ghi forecast trước khi biết target, chờ nhãn rồi chấm; chỉ thay model nếu cải thiện phù hợp trên cùng giao thức. Thử nghiệm/đóng gói API không tự tạo bằng chứng forward.

**Kết luận dùng khi báo cáo:** Nhóm giữ Ridge6 alpha100, cửa sổ 3 năm và bias60 cho bản demo vì cấu hình gọn, có chuỗi đối chứng giải thích được và cải thiện so Ridge cũ ở giai đoạn đã chấm. Nhóm không chọn vì một con số Hit cao: baseline luôn giảm đã đạt 59,39% Hit và sai số Ridge vẫn gần Zero Return. Chưa chứng minh ưu thế dự báo tương lai ổn định; tuần/tháng còn là mô phỏng, cần đọc riêng chế độ bias và kết quả kiểm định. Các model nghiên cứu được giữ để tái lập, không tự đưa vào phục vụ.
