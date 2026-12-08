# Ôn báo cáo đồ án dự báo FPT

**Mở đầu:** “Nhóm dự báo lợi suất phiên kế tiếp của FPT, quy đổi thành giá đóng cửa và hiển thị trên dashboard. Nhóm kiểm tra dữ liệu, so nhiều model với baseline, rồi giữ Ridge6+bias60 cho demo.”

## 1. Đồ án làm gì

```text
OHLCV FPT → làm sạch → feature X và nhãn y → chia theo thời gian
→ train → chọn bằng Validation → đối chứng → bundle → FastAPI → Streamlit
```

- **Dữ liệu:** so Yahoo/Vietcap/KBS, chọn Vietcap; bỏ phiên không giao dịch, cách ly nến sai, không điền giá cho ngày nghỉ.
- **6 feature, chỉ 1 nhãn:** X gồm log return hiện tại, return trễ 1/2/5 phiên, return tích lũy 5/20 phiên. Nhãn `y_t = ln(C_next / C_t)` lấy từ phiên hợp lệ kế tiếp trong lịch sử. Ridge tính được X từ 21 Close gần nhất.
- **Train** học scaler/trọng số; **Validation** chọn cấu hình; **Test** đánh giá lựa chọn đã khóa. Không chia ngẫu nhiên, không để nhãn vượt cutoff; scaler chỉ fit Train.
- **Đầu ra:** `giá dự báo = C_t × exp(return dự báo)`. D1 là cả ngày giao dịch; h=1 là một phiên kế tiếp, không phải một giờ.
- **Stack:** Python/pandas/NumPy; scikit-learn cho Ridge, XGBoost cho cây tăng cường, TensorFlow/Keras cho LSTM, Prophet cho đối chứng; FastAPI và Streamlit/Plotly cho demo. Không dùng CNN.

## 2. Mỗi đợt thực nghiệm đóng góp gì

**8 đợt ban đầu + 2 đợt bổ sung theo đề nghị thầy.** Một đợt có nhiều lần fit; candidate, điều kiện chấm và fit mới không phải cùng đơn vị.

| Đợt | Điểm khác biệt | Kết quả → chốt |
| --- | --- | --- |
| 1 | Pipeline v2; CPU/Colab; LSTM lookback 10/30/60 | Train Mean thắng Val; LSTM30 có Test RMSE 0,0198583. Giữ baseline và tính tái lập, chưa chốt Ridge từ đây. |
| 2 | 63 candidate theo feature/seed/fold | Bộ 6 return tốt hơn bộ 16 feature trong lượt này, nhưng chưa thắng baseline ổn định. Ưu tiên đầu vào gọn. |
| 3 | Audit ba nguồn; 112 điều kiện so Yahoo/Vietcap | Yahoo có 147 Volume=0, 4 thiếu Close, 1 nến lỗi. Chọn Vietcap sạch hơn trong snapshot audit 2018–2025. |
| 4 | Cửa sổ train và lưới alpha; 56 + 48 fit mới | RMSE giảm nhẹ khi tinh chỉnh. Đưa Ridge6, alpha100, window3y vào các đối chứng tiếp theo. |
| 5 | 13 fit mới; model cũ/refit/bias60 | Refit giảm RMSE 2,83% so Ridge cũ; bias giảm MAE giá. Giữ refit+bias, vẫn phải so Zero Return. |
| 6 | Phân loại và bỏ qua tín hiệu yếu | Classifier sau hiệu chỉnh đoán giảm toàn bộ năm 2026: Hit 59,39%, Balanced 50%. Giữ hồi quy. |
| 7 | A/B tách return thành Gap mở cửa và Body thân nến | RMSE 2026 tăng 0,0201191 → 0,0204083. Giữ A với 6 feature. |
| 8 | Train 3 năm/5 năm/toàn bộ từ 2018 | Trên 993 cặp Val 2022–2025, mean RMSE 3 năm thấp nhất. Giữ 3 năm; lợi thế nhỏ, CI chứa 0. |
| 9 | Prophet calendar/returns6; 36 fit mới | Kém Ridge về mean Val, nhưng có sai số 2026 tốt hơn. Giữ làm challenger nghiên cứu. |
| 10 | Train lại Ridge/LSTM/Prophet cùng Vietcap/cutoff; 72 fit | LSTM thử 2 cấu hình × 3 seed, chọn epoch bên trong Train. Chưa đủ bằng chứng thay Ridge phục vụ. |

[Thông số và minh chứng từng đợt](../../TRAINING_HISTORY.md).

## 3. Model cuối và lý do chọn

**Giữ `StandardScaler → Ridge(alpha=100)` + bias60, 6 feature, cửa sổ train 3 năm.** Bundle `ridge6_20261029` có nhãn train cuối 29/10/2026. API nạp model đã fit; bấm dự báo không train lại.

**Bias60** là trung bình tối đa 60 sai số thô đã có nhãn, cần ít nhất 20 sai số; cộng vào return Ridge để bù lệch gần đây. Trong bundle hiện tại, hiệu chỉnh đã đóng băng.

**Chọn window bằng Validation:** mean RMSE bốn năm 2022–2025: **3 năm 0,01707812; 5 năm 0,01709506; toàn bộ 0,01710787**. Chọn 3 năm theo tiêu chí đã khóa, không kết luận dữ liệu cũ luôn có hại.

**Đối chứng model mới nhất:** cùng Vietcap, 202 cặp h=1 năm 2026; chỉ số hướng dùng 197 nhãn khác 0.

| Model lịch sử | RMSE return ↓ | MAE giá VND ↓ | Hit ↑ | Balanced ↑ |
| --- | ---: | ---: | ---: | ---: |
| Ridge+bias60 | 0,02011163 | 1.064,12 | **60,91%** | **56,62%** |
| LSTM trung bình 3 seed | 0,02020475 | 1.082,54 | 51,78% | 56,44% |
| Prophet returns6 raw | **0,01978407** | **1.050,63** | 57,36% | 54,02% |
| Zero Return | 0,02011574 | 1.081,70 | N/A | N/A |

**Câu chốt:** Ridge raw có mean Val thấp nhất trong ba họ đã thử; bản +bias có Hit/Balanced tốt ở nhóm chính trên và cấu hình gọn. **Prophet thắng sai số 2026**, nên không nói Ridge tốt nhất mọi chỉ số. CI chênh MSE ở 2026 chứa 0; giữ bản demo, không chọn lại bằng đoạn đã xem nhiều lần.

RMSE phạt mạnh sai số lớn; MAE giá là lệch giá tuyệt đối trung bình; Hit là đúng dấu; Balanced là trung bình recall tăng/giảm. **RMSE 0,02 không phải accuracy 98%.** Điểm trên thuộc model lịch sử fit trước năm chấm, không phải điểm forward của bundle refit tháng 10.

**Baseline** là mốc so tối thiểu: Zero Return giữ nguyên giá, Train Mean dùng return trung bình trên Train.

## 4. Trả lời ngắn các câu hỏi của thầy

**Hồi quy hay phân loại, có nhãn không?** Chính là hồi quy có giám sát: X là 6 feature, y là return phiên kế tiếp. Nhãn tự tính từ lịch sử vẫn là nhãn. Phân loại là nhánh đã thử bằng cách đổi y thành tăng/giảm.

**Train/Val/Test trong project?** Ví dụ Colab: Train tới 2022, Val 2023–2024, Test 2025. Các study sau dùng walk-forward: muốn chấm 2025 chỉ fit nhãn tới hết 2024. Tập đã xem nhiều lần không còn là Test độc lập mới.

**Các model là gì, tại sao không mặc định chọn LSTM?** Ridge là hồi quy tuyến tính có phạt L2; XGBoost cộng nhiều cây sửa sai; LSTM đọc chuỗi có bộ nhớ; Prophet mô tả xu hướng/mùa vụ và biến hồi quy. Phải chấm trên dữ liệu cụ thể, không chọn theo độ phổ biến. `alpha=100` là độ phạt, không phải accuracy hoặc số epoch.

**Đã so Prophet/LSTM công bằng chưa?** Đợt 10 giữ cùng nguồn/cutoff/ngày đích và nhãn return; LSTM thử ba seed, chọn epoch trong Train. Prophet cũng dự báo return, không so lỗi giá với lỗi return. LSTM nhận chuỗi feature, Ridge/Prophet nhận vector cuối, nên đây là so pipeline, chưa cô lập riêng thuật toán.

**Nhóm train bằng dữ liệu thật hay mô phỏng?** Train dùng giá lịch sử và nhãn đã quan sát. Huấn luyện học trọng số; dự báo dùng model đã học để ước lượng return chưa biết. Phần mô phỏng dựng đường nhiều bước/kịch bản sai số, không tạo giá giả để train Ridge cuối.

**Cụ thể mô phỏng dự đoán thế nào?** Giá thật tại origin → tính X → dự báo bước 1 → đưa Close vừa dự báo vào chuỗi → tính lại X → bước 2… Tuần/tháng **lặp model h=1**, không phải model train trực tiếp h=5/h=22. Dashboard mặc định cộng cùng bias mỗi bước; API thiếu `bias_mode` mặc định chỉ cộng bước đầu. Đường dốc hơn không chứng minh chính xác hơn.

**P10–P90 là gì?** Căn tâm pool sai số, lấy mẫu theo block5 để tạo 512 đường rồi lấy phân vị 10%/90% ở từng ngày. Vùng chứa khoảng 80% **giá mô phỏng**, không bảo đảm 80% giá thật tương lai nằm trong vùng. Coverage cần chấm bằng giá thật; band factor active hiện 1×.

**Ngày đã qua sao vẫn có đường dự báo?** Snapshot dừng 29/10/2026. Đoạn sau đó vẫn là mô phỏng nếu chưa nạp giá thật; chart Vietcap bổ sung để đối chiếu là phần riêng. API không tự đổi snapshot/calibration hoặc train lại.

**Hit trên 50% đã tốt chưa?** Trong cùng 197 nhãn 2026, luôn giảm đã đúng 59,39% nhưng Balanced chỉ 50%. Ridge+bias đạt 60,91%/56,62%; cần đọc cả lỗi, baseline, CI và nhiều giai đoạn. Hit lịch sử không phải xác suất đúng của từng forecast.

**Bao nhiêu lần train là đủ, bài học lớn nhất?** Không có số cố định: mỗi đợt phải có câu hỏi và đối chứng, lưu cả kết quả không cải thiện. Dữ liệu, nhãn và cách đánh giá quyết định chất lượng kết luận; model phức tạp không tự thắng baseline. Chưa chứng minh lợi nhuận/lợi thế tương lai ổn định.

## 5. Mạch trình bày và demo 5 phút

1. **0:00–1:00:** mục tiêu một mã FPT, hồi quy return D1, luồng dữ liệu → model → API → UI.
2. **1:00–2:00:** làm sạch, 6 feature/1 nhãn, chia thời gian và scaler chỉ fit Train.
3. **2:00–3:15:** mỗi đợt giải quyết gì; chỉ bảng chốt, thừa nhận điểm mạnh của Prophet.
4. **3:15–5:00:** chỉ ngày snapshot; mở Dự báo giải thích đường điểm/band, rồi Đối chứng để so cùng ngày với baseline. Chốt giới hạn và hướng kiểm chứng bằng nhãn mới.

API giới hạn 23 bước ngày làm việc từ snapshot. Nếu ngày demo vượt khung, mở `http://127.0.0.1:8000/docs`, gọi `POST /api/v1/predict` với `{}` để minh họa **phiên kế tiếp từ snapshot**, không gọi là dự báo ngày mai theo lịch hiện tại.

Chạy từ thư mục gốc, hai terminal:

```powershell
# Terminal 1
.\venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2
$env:PYTHONPATH = "."
$env:FPT_API_URL = "http://127.0.0.1:8000"
.\venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

**Phân công trong báo cáo:** Phúc nắm pipeline/đệ quy và đợt 1, 8; Đạt nắm API và đợt 2, 6; Nguyên nắm UI và đợt 3, 7; Nam nắm data/feature và đợt 4, 5. Cả nhóm hiểu đợt 9–10 và giới hạn; báo cáo đóng góp đúng công việc thực tế.

Tra cứu: [chỉ số và bằng chứng](../../TRAINING_HISTORY.md) · [kiến trúc](../../ARCHITECTURE.md) · [README vận hành](../../README.md).
