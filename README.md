# FPT Stock Forecasting

**Phân tích và dự báo lợi suất, giá đóng cửa quan sát kế tiếp của cổ phiếu FPT bằng học máy.** Đồ án gồm notebook nghiên cứu, REST API FastAPI và dashboard Streamlit gọi API.

Hiện chốt **Ridge với 6 feature lợi suất, alpha 100, cửa sổ train 3 năm** làm hướng chính. Demo local mặc định `Ridge+bias60`; giữ Ridge chưa hiệu chỉnh và Zero Return để đối chứng. LSTM được giữ trong thực nghiệm lịch sử. Chưa chứng minh lợi thế dự báo tương lai ổn định.

Đối chứng ngày 01/11 đã so cửa sổ 3 năm, 5 năm và toàn bộ từ 2018 trên cùng ngày: Validation walk-forward 2022–2025 chọn 3 năm, nhưng lợi thế RMSE chỉ 0,10–0,17% và CI chứa 0. Năm 2026 đã xem chỉ dùng chẩn đoán; toàn bộ lịch sử có lợi ở vài chỉ số nhiều phiên nhưng chưa vượt baseline. Ba candidate tới 29/10 được lưu riêng, không thay API; tái fit 3y khớp đúng SHA của weights đang chạy. Bảng/biểu đồ và kết luận ở [TRAINING_HISTORY.md](TRAINING_HISTORY.md).

**Bổ sung 25/11/2026 — Prophet theo đề nghị của giảng viên:** đã thực hiện **36 fit mới**, so cùng snapshot/ngày đích với Ridge. Prophet có sai số thấp hơn ở đối chứng hồi cứu 2026, nhưng kém Ridge về mean Validation 2022–2025; chưa thay bundle API. Xem [thử nghiệm Prophet và kết luận](TRAINING_HISTORY.md#17a-đợt-9-prophet-đối-chứng-với-ridge--25112026).

**Đối chứng tiếp theo cùng ngày:** đã train lại cả **Ridge, LSTM và Prophet** trên cùng Vietcap, h=1, cửa sổ 3 năm; LSTM thử 2 cấu hình × 3 seed, chọn epoch bên trong Train. Tổng **72 lời gọi fit**, gồm pilot/refit. LSTM chưa vượt Ridge hiện tại về Validation/h=1 trong lượt này; API giữ nguyên. [Bảng và biểu đồ ba model](TRAINING_HISTORY.md#17b-đợt-10-train-lại-ridge-lstm-và-prophet-trên-cùng-giao-thức--25112026).

![Luồng dự án](docs/assets/pipeline.svg)

## Chạy demo trên máy

Mở hai terminal tại thư mục repo, dùng môi trường đã cài dependencies:

```powershell
# Terminal 1: API, chỉ lắng nghe trên máy local
.\venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2: dashboard gọi API
.\venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

- Dashboard: [http://127.0.0.1:8501](http://127.0.0.1:8501)
- Swagger / thử JSON: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Dữ liệu bundle local dừng ở **29/10/2026**, nguồn Vietcap. Không tự download khi mở app.
- Bundle train nhãn đến 29/10/2026 chỉ dùng cho quan sát tiếp theo; không dùng nó chấm lại quá khứ rồi gọi là ngoài mẫu.
- Trang **Dự báo** có thêm biểu đồ **Giá thực tế sau snapshot so với dự báo**. Bấm **Cập nhật giá đóng cửa từ Vietcap** để lấy riêng các phiên D1 trước ngày hiện tại; đường liền xanh dương là giá đã quan sát, nét đứt vàng là mô phỏng từ snapshot. Nguồn có thể chậm cập nhật; chart ghi ngày dữ liệu cuối và chỉ ghép đúng ngày có giá thật, không điền ngày thiếu.
- Dữ liệu đối chiếu nằm trong cache `.cache/observed-prices/`, không ghi đè bundle hoặc tự train lại. API `GET /api/v1/fpt/observed` chỉ đọc cache; `POST /api/v1/fpt/observed/refresh` tải Vietcap khi người dùng yêu cầu. Nếu giá lịch sử chồng lấp đã thay đổi basis điều chỉnh, biểu đồ chỉ hiện nguồn mới và không tính sai số trực tiếp. Đây là đối chiếu hồi cứu, không phải forecast đã được ghi trước sự kiện.
- API demo đã deploy lên Render tại [https://fpt-stock-forecasting.onrender.com](https://fpt-stock-forecasting.onrender.com); hệ thống không tự retrain hoặc tự thay model trong request.

Đổi địa chỉ backend nếu cần bằng biến môi trường `FPT_API_URL`. UI không load weights hoặc tự tính prediction. Môi trường mới có thể cài `requirements-local.txt` để chạy demo nhẹ, hoặc `requirements.txt` để nghiên cứu đầy đủ, gồm TensorFlow/XGBoost.

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-local.txt
```

Bundle phục vụ local được lưu cùng code, giữ nguyên bytes để kiểm tra SHA256 sau clone. Xem [model đang dùng và model nghiên cứu](#model-đang-dùng-và-model-nghiên-cứu) trước khi thay artifact hoặc bàn giao cho thành viên khác.

## Kiểm thử API đã deploy (Render Cloud)

Backend FastAPI hiện được deploy trên Render tại:
- **Base URL:** [https://fpt-stock-forecasting.onrender.com](https://fpt-stock-forecasting.onrender.com)
- **Cấu hình Render:** `Build Command`: `pip install -r requirements-local.txt`, `Start Command`: `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`, `PYTHON_VERSION`: `3.13.15`, `Health Check Path`: `/health`.

> **Lưu ý khi sử dụng bản deploy Free trên Render:**
> - Đường dẫn gốc `/` trả về `404 Not Found` là bình thường vì FastAPI không gắn trang chủ ở `/`; hãy truy cập `/docs`, `/health` hoặc `/api/v1/...`.
> - Gói Free tự tạm ngủ (*spin down*) sau 15 phút không có request. Lần gọi đánh thức server có thể mất khoảng 30–60 giây, nên hãy mở [`/health`](https://fpt-stock-forecasting.onrender.com/health) trước khi bấm test trên Swagger hoặc mở Streamlit (do [streamlit_app.py](src/app/streamlit_app.py#L18) dùng `timeout=30`).

### Cách 1: Test trực tiếp trên trình duyệt (Swagger UI & GET JSON)

1. Mở giao diện tài liệu tương tác **Swagger UI**: [https://fpt-stock-forecasting.onrender.com/docs](https://fpt-stock-forecasting.onrender.com/docs)
2. Các endpoint `GET` xem trực tiếp JSON trên trình duyệt:
   - Trạng thái server & giới hạn ngày dự báo: [`/health`](https://fpt-stock-forecasting.onrender.com/health)
   - Danh sách model phục vụ (`Ridge+bias60`, `Ridge`, `Zero-Return`): [`/api/v1/models`](https://fpt-stock-forecasting.onrender.com/api/v1/models)
   - Chỉ số đánh giá: [`/api/v1/metrics`](https://fpt-stock-forecasting.onrender.com/api/v1/metrics)
   - Kiểm định chất lượng dữ liệu & allowlist đặc trưng: [`/api/v1/data-quality`](https://fpt-stock-forecasting.onrender.com/api/v1/data-quality)
   - Lịch sử các giai đoạn huấn luyện: [`/api/v1/training-history`](https://fpt-stock-forecasting.onrender.com/api/v1/training-history)
   - Kết quả đối chứng năm 2026: [`/api/v1/backtest`](https://fpt-stock-forecasting.onrender.com/api/v1/backtest)
3. Thao tác nhanh các endpoint `POST` ngay trên `/docs` (**Try it out** → điền Request body → **Execute**):
   - **Dự báo 1 phiên kế tiếp (`POST /api/v1/predict`):** nhập `{}` để dùng snapshot đóng băng tại `2026-10-29`.
   - **Dự báo quỹ đạo nhiều ngày kèm 512 đường Bootstrap (`POST /api/v1/forecast`):**
     - Theo khung 1 tuần: `{"horizon": "week"}`
     - Theo ngày đích tùy chỉnh (tối đa `MAX_STEPS = 23` phiên từ `2026-10-29`, ngày hiệu lực tối đa của snapshot là `2026-12-01`): `{"horizon": "custom", "target_date": "2026-12-01"}`
     *(Lưu ý: nếu tính từ thời điểm gọi mà số phiên vượt quá `23` bước từ `2026-10-29`, API chủ động trả về HTTP `422` để chặn suy giảm sai số đệ quy; khung Responses `422` hiển thị sẵn bên dưới Swagger UI chỉ là mô tả schema, kết quả chạy thực tế nằm ở mục `Server response → Code 200`).*

### Cách 2: Test bằng Terminal / PowerShell (Windows)

Dùng khối here-string `@' ... '@` đẩy thẳng vào Python để tránh lỗi thoát dấu ngoặc `\"` của PowerShell (`pwsh`), đồng thời đặt `timeout=90` cho lần gọi `/health` đầu tiên để chờ Render thức dậy nếu đang ngủ:

```powershell
cd d:\Dev\Subject_Uni\Machine_Learning\Stock_Prediction_Project
@'
import requests
base = "https://fpt-stock-forecasting.onrender.com"
h = requests.get(base + "/health", timeout=90)
print("1. Health:", h.status_code, h.json()["status"])
p = requests.post(base + "/api/v1/predict", json={}, timeout=30).json()
ci = p["interval"]
print(f"2. Predict: {p['model']} -> {p['predicted_close_adjusted']:,.2f} VND (80% CI: [{ci['lower_close_adjusted']:,.2f}, {ci['upper_close_adjusted']:,.2f}])")
f = requests.post(base + "/api/v1/forecast", json={"horizon": "week"}, timeout=30)
print("3. Forecast (week):", f.status_code, f.json().get("effective_target_date") or f.json().get("detail"))
'@ | .\venv\Scripts\python.exe -
```

### Cách 3: Kết nối giao diện Streamlit (`FPT Forecast Studio`) thẳng lên API Render

Giao diện Streamlit đọc biến môi trường `FPT_API_URL`, nên có thể chạy UI ở máy local và gọi thẳng lên backend Render mà không cần bật server FastAPI local. Cần đặt `$env:PYTHONPATH = "."` và gọi qua `python -m streamlit run` để Python nhận diện đúng package `src` (tránh lỗi `ModuleNotFoundError: No module named 'src'`):

```powershell
cd d:\Dev\Subject_Uni\Machine_Learning\Stock_Prediction_Project
$env:PYTHONPATH = "."
$env:FPT_API_URL = "https://fpt-stock-forecasting.onrender.com"
.\venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Mở trình duyệt tại [http://127.0.0.1:8501](http://127.0.0.1:8501) để sử dụng đầy đủ 4 trang trên dữ liệu trả về từ Render (giữ cửa sổ terminal chạy trong lúc demo, nhấn `Ctrl + C` để dừng).

## Model đang dùng và model nghiên cứu

### Bộ đang phục vụ API/dashboard

**API hiện nạp bộ `ridge6_20261029` tại `models/local_demo/ridge6_20261029/`, mặc định dùng `Ridge+bias60`.** Cấu hình chính là Ridge alpha 100, 6 feature lợi suất, cửa sổ train 3 năm; nhãn train và snapshot Vietcap đến **29/10/2026**.

Luồng nạp model hiện tại:

```text
src/api/main.py
  → LocalRidgeService trong src/models/local_demo.py
  → models/local_demo.json
  → models/local_demo/ridge6_20261029/manifest.json
  → kiểm tra hash và nạp ridge.pkl, calibration.json, raw.csv, backtest.csv.gz
```

| Thành phần trong bundle | Vai trò |
| --- | --- |
| `ridge.pkl` | Pipeline **StandardScaler → Ridge** đã fit; chứa cả scaler và weights |
| `calibration.json` | Bias và các residual đã có nhãn, dùng hiệu chỉnh dự báo và mô phỏng band |
| `raw.csv` | Snapshot OHLCV Vietcap FPT để dựng feature/context; không phải giá realtime |
| `backtest.csv.gz` | Forecast của **model lịch sử** cho trang Đối chứng; không dùng bundle cuối tháng 10 chấm ngược quá khứ |
| `manifest.json` | Version, cấu hình, cutoff và SHA256 các artifact; được kiểm tra khi khởi động API |

Ba lựa chọn ở trang Dự báo có quan hệ như sau:

| Lựa chọn | Cách sử dụng | Vai trò |
| --- | --- | --- |
| **Ridge+bias60** | Dùng `ridge.pkl` và hiệu chỉnh bias từ calibration. Dashboard cho chọn cách cộng bias khi dự báo nhiều bước | Mặc định của demo hiện tại |
| Ridge | Dùng **cùng file weights/scaler**, bỏ hiệu chỉnh bias | Đối chứng với bản hiệu chỉnh |
| Zero Return | Giả định return bằng 0, giữ giá origin; không có weights riêng hoặc band residual của Ridge | Baseline so sánh |

Vì vậy, đây **không phải ba model được train độc lập**. LSTM/XGBoost không được nạp để dự báo tương lai trong API hiện tại; LSTM ở trang Đối chứng dùng forecast lịch sử đã lưu. Cấu hình band recursive nằm riêng tại `configs/recursive_band_calibration.json`.

### Các bộ giữ để nghiên cứu và tái lập

| Vị trí | Nội dung / mục đích | API có dùng để dự báo hiện tại? |
| --- | --- | --- |
| `models/experiments/20261025T124951351761Z/` | CPU reference v2: baseline, Linear Regression, Ridge, XGBoost và LSTM; kèm manifest, scaler và các cấu hình đã thử | Không |
| `models/experiments/20261025T132243824425Z/` | Lượt Colab/GPU đối chiếu với CPU reference trên cùng dữ liệu, split và cấu hình | Không |
| `models/research/` | Weights của các study sau đó: robustness, nguồn dữ liệu, window train, Ridge refinement, bias/recency, classifier/selective và gap/thân nến | Không nạp trực tiếp; bộ được chọn đã đóng gói riêng vào `local_demo/` |
| `models/research/final-window_20261101T014607720130Z/` | Đối chứng train cuối: 3 năm, 5 năm và toàn bộ từ 2018; giữ candidate riêng, không tự thay bundle đang chạy | Không |
| `models/research/prophet_20261125T095057251991Z/` | 36 model Prophet serialize bằng JSON; gồm các fold chọn cấu hình và candidate nghiên cứu tới 29/10. Bản nén được lưu cùng report để tái lập | Không; API vẫn chỉ nạp bundle Ridge đã chọn |
| `models/research/joint_20261125T103911825555Z/` | Đối chứng mới Ridge/LSTM/Prophet trên Vietcap: LSTM nhiều seed, scaler theo từng Train, pilot chọn epoch và full refit; có ZIP weights trong report | Không; đây là các artifact nghiên cứu riêng |

`experiments/` và `research/` được giữ để tái lập, so sánh và giải thích quyết định chọn model, kể cả những lượt không cải thiện. Các study dùng model, nguồn và cohort khác nhau; không lấy metric của chúng gắn cho bundle serving hiện tại.

### Ba file trỏ model cần phân biệt

| File trỏ | Đích hiện tại | Ai sử dụng? |
| --- | --- | --- |
| `models/local_demo.json` | `models/local_demo/ridge6_20261029/` | **API/dashboard đang chạy** |
| `models/latest_experiment.json` | `models/experiments/20261025T124951351761Z/` | Pipeline v2 cũ và công cụ nghiên cứu/tái lập |
| `models/reference_experiment.json` | Cùng CPU reference `20261025T124951351761Z` | Đối chứng với bản reference đã khóa |

Tên `latest_experiment.json` thuộc pipeline cũ: **không có nghĩa đó là model mới nhất đang phục vụ**, và sửa file này không thay model của API hiện tại. Khi team làm API/UI, dùng bundle `local_demo/` và các endpoint hiện có; khi nghiên cứu, đọc manifest/protocol của study tương ứng.

`models/research/` được gitignore nên clone repo không tự có toàn bộ weights nghiên cứu trên máy tác giả. Nếu cần tái chạy một study, phải bàn giao đúng artifact và kiểm tra hash của study đó. `src.models.local_demo` có thể đóng gói từ artifact research đã có; lệnh không train/download và từ chối ghi đè một version.

## Bài toán và input/output

Đây là **học có giám sát, cụ thể là hồi quy**:

- Input Ridge tại origin `t`: `Log_Return`, `Return_Lag_1`, `Return_Lag_2`, `Return_Lag_5`, `Return_5`, `Return_20`, đều chỉ dùng dữ liệu đến sau đóng cửa `t`.
- Nhãn: `y_t = log(Close_next / Close_t)` của quan sát hợp lệ kế tiếp.
- Output: log return, phần trăm lợi suất và `Close_t × exp(predicted_log_return)`.
- Giá là giá điều chỉnh của nhà cung cấp, không phải giá khớp lệnh live.

Ridge nhận **vector 6 feature**, không phải chuỗi 60 phiên. LSTM đối chứng v2 dùng **30 quan sát × 16 feature**; 60 là một lookback từng thử và là context chung để đối chiếu một số benchmark. Ridge tối ưu squared error có phạt L2; LSTM v2 dùng Huber, không mặc định mọi model đều train bằng MSE.

```mermaid
---
config:
  look: classic
---
flowchart LR
    S[Snapshot FPT OHLCV có hash] --> Q[Kiểm tra ngày, giá, volume và nến]
    Q --> F[Feature nhân quả và nhãn next observation]
    F --> T[Temporal train / validation / evaluation]
    T --> B[Baseline + Ridge + model đối chứng]
    B --> E[Metric cùng ngày + dự báo từng origin + decision]
    E --> P[Bundle local đã chọn, không train trong request]
    P --> A[FastAPI JSON]
    A --> U[Streamlit]
```

Xem [kiến trúc và khái niệm ML](ARCHITECTURE.md) để phân biệt supervised, classification, clustering, split, leakage và drift.

## Huấn luyện, dự đoán và mô phỏng khác nhau thế nào?

**Project có cả dự đoán và mô phỏng. Huấn luyện diễn ra offline trên dữ liệu thật; API dùng model đã học để dự đoán.** Việc lặp model và lấy mẫu sai số mới là phần mô phỏng. Bấm nút trên dashboard không huấn luyện lại model.

| Khái niệm | Trong project này làm gì? | Ví dụ / vị trí |
| --- | --- | --- |
| **Huấn luyện — training** | Dùng các cặp đầu vào và nhãn lịch sử để học tham số. Ridge học scaler, 6 hệ số và intercept; Validation dùng chọn cấu hình | Các script trong `src/models/`; kết quả ở `TRAINING_HISTORY.md` |
| **Dự đoán một bước — prediction** | Từ thông tin có đến sau đóng cửa origin `t`, ước lượng return của phiên hợp lệ kế tiếp rồi quy ra giá đóng cửa | `/predict`, `LocalRidgeService.predict()`; model được train đúng mục tiêu **h=1** |
| **Dự báo đệ quy nhiều bước — recursive forecast** | Lấy Close vừa dự báo làm đầu vào tính feature cho bước kế tiếp. Đây là dự báo nhiều bước được xây bằng một model h=1, đồng thời là một kịch bản mô phỏng có điều kiện | `/forecast`, đường dự báo tuần/tháng/chọn ngày trong `forecast_path.py` |
| **Mô phỏng ngẫu nhiên — residual bootstrap** | Lấy mẫu sai số lịch sử để tạo nhiều đường giá có thể xảy ra quanh dự báo điểm | 512 đường, khối 5 quan sát; lấy P10/P90 tại từng bước để vẽ vùng kịch bản |
| **Backtest / rolling-origin** | Giả lập đang đứng tại từng ngày trong quá khứ, chỉ dùng thông tin đã có ở ngày đó, rồi đối chiếu với nhãn xuất hiện sau | Trang Đối chứng và các study; model train ≤2025 được dùng chấm 2026 |
| **Quan sát thực tế** | Hiển thị giá đã được nhà cung cấp trả về cho ngày đã qua | Nến/đường giá lịch sử; chart riêng **Giá thực tế sau snapshot so với dự báo** |

**Điểm khác nhau:** dự đoán là **ước lượng một đại lượng chưa biết**; mô phỏng là **chạy một quá trình theo giả định**. Hai khái niệm có thể xuất hiện cùng lúc: tuần/tháng ở đây là dự báo đệ quy, thực hiện bằng cách mô phỏng các bước tương lai. Một đường mô phỏng trông hợp lý chưa chứng minh dự báo chính xác; phải so với giá thật trên đúng ngày đích và giao thức không nhìn trước.

### Từ dữ liệu thật đến model đã học

1. **Lấy snapshot FPT:** lưu OHLCV, nguồn, thời gian và SHA-256 để biết chính xác bộ dữ liệu nào được dùng. Yahoo phục vụ reference ban đầu; nghiên cứu sau dùng snapshot Vietcap đã đối chiếu nguồn.
2. **Kiểm tra/làm sạch:** kiểm tra trùng ngày, thiếu giá, Volume và hình học nến; loại/cách ly dòng không hợp lệ theo contract. Không tự chèn phiên ngày lễ hoặc điền giá tương lai. Chỉ giữ các quan sát hợp lệ có giao dịch để tạo nhãn next observation.
3. **Tạo feature và nhãn:** 6 đầu vào Ridge được tính từ Close đã biết đến `t`; nhãn `y_t = log(Close_next / Close_t)` được tính khi phiên kế tiếp đã có dữ liệu. Nhãn nằm **sau** origin, không đưa vào feature. Đầu pipeline vẫn bỏ 49 phiên warm-up để giữ cohort tương thích; vector Ridge6 có thể tính từ 21 Close gần nhất.
4. **Chia theo thời gian:** Train đứng trước Validation và phần đánh giá. Ví dụ fold chấm 2025: train cửa sổ 3 năm với **nhãn ≤31/12/2024**, sau đó chấm 2025. Scaler chỉ fit trên Train; hàng có origin trước cutoff nhưng nhãn sau cutoff vẫn bị loại khỏi Train.
5. **Fit và chọn:** Ridge dùng scikit-learn; XGBoost dùng thư viện XGBoost; LSTM dùng TensorFlow/Keras. So cùng ngày đích với Zero Return/Train Mean, xem RMSE, MAE, Hit và Balanced. Validation chọn cấu hình; phần đã xem nhiều lần chỉ là đối chứng hồi cứu, không gọi là holdout mới.
6. **Đóng gói:** giữ weights, scaler, calibration, snapshot và manifest. API nạp bundle và suy luận, không tải dữ liệu mới hoặc fit trong request. `ridge6_20261029` hiện có 746 mẫu train trong cửa sổ 3 năm; không lấy điểm của model train ≤2025 gắn cho bundle này.

### Model dự đoán giá như thế nào?

Tại origin `t`, gọi `x_t` là vector 6 feature. Ridge tính `r̂_t = Ridge(StandardScaler(x_t))`; bản hiệu chỉnh cộng `bias60` để được `r̂_t + b`. Giá dự báo một bước là:

```text
Close dự báo = Close origin × exp(log return dự báo)
```

Ví dụ với snapshot **29/10/2026**, Close **52.700 VND**, Ridge+bias60 cho log return khoảng **−0,004349**, tức simple return **−0,434%**, tương ứng khoảng **52.471 VND** cho quan sát kế tiếp. Đây là ước lượng từ snapshot đã đóng băng, không phải báo giá live hay forecast mới phát trước phiên ở thời điểm đang mở web.

### Mô phỏng tuần/tháng và P10–P90 làm thế nào?

**Đường điểm:** bước 1 dùng 21 Close thật đến origin. Sau đó append Close vừa dự báo, tính lại 6 feature từ chuỗi mới và gọi lại **cùng weights Ridge**; tiếp tục đến ngày đích. Từ bước 2, một phần đầu vào là giá dự báo, nên sai số có thể tích lũy. Không giả lập Open/High/Low/Volume tương lai, không train thêm model tuần/tháng.

**Cách cộng bias:** API mặc định `first_step` chỉ cộng bias60 ở bước 1; dashboard cho chọn cả `every_step` — cách cũ cộng cùng bias ở mọi bước. Cách thứ hai có thể làm đường giảm/tăng rõ hơn vì hiệu chỉnh tích lũy; độ dốc lớn hơn không đồng nghĩa chính xác hơn. Hai chế độ phải được ghi rõ khi so sánh. Các backtest h=5/h=22 đã lưu chủ yếu kiểm tra chế độ `first_step` trên model lịch sử; không tự xác nhận mọi khung lịch/bundle hiện tại.

**Vùng kịch bản:** từ sai số lịch sử đã có nhãn, trừ trung bình của pool sai số để căn tâm; lấy mẫu lại theo khối 5 quan sát, rồi cộng nhiễu vào từng bước trên 512 đường riêng. Tại mỗi ngày, sắp xếp 512 mức giá: **P10** là phân vị 10%, **P90** là phân vị 90%. Khoảng giữa chứa khoảng 80% **giá mô phỏng ở ngày đó**, không bảo đảm 80% giá thật tương lai hoặc 80% toàn bộ đường thật nằm trong vùng. Đây không phải “độ chính xác 80%”. Hiện hệ số band giữ 1×.

`/predict` một phiên dùng phân vị residual lịch sử trực tiếp; `/forecast` dùng residual **block-bootstrap** để tạo đường nhiều bước. Không gọi mọi khoảng giá của hai endpoint là cùng một quy trình bootstrap.

```mermaid
---
config:
  look: classic
---
flowchart LR
    R[Close thật đến origin t] --> X[6 feature đã biết]
    X --> M[Ridge đã fit và bias theo chế độ]
    M --> P[Return và Close dự báo bước 1]
    P --> C[Append Close dự báo vào context]
    C --> X2[Tính lại feature và lặp đến ngày đích]
    E[Sai số lịch sử đã có nhãn] --> B[Căn tâm và lấy mẫu theo khối]
    P --> S[512 đường có nhiễu và context riêng]
    B --> S
    S --> Q[P10 và P90 tại từng bước]
```

### Đọc đúng các đường trên dashboard

- **Nến/đường lịch sử:** dữ liệu thật đến cuối snapshot **29/10/2026**. Nến xanh/đỏ mô tả Open/High/Low/Close thật, không phải nến dự báo.
- **Đường xám nét đứt:** mô phỏng từ snapshot tới trước khoảng ngày được chọn. Ngày đó đã qua theo lịch vẫn chưa biến đường này thành giá thật; snapshot chưa được thay.
- **Đường xanh nét đứt trong khoảng chọn:** phần dự báo điểm của cùng quá trình đệ quy; màu đổi theo khoảng hiển thị, không phải một model khác.
- **Hai biên P10/P90 và vùng tô:** phạm vi kịch bản bootstrap, không phải hai model dự báo độc lập; hover để xem nhãn/giá trị biên.
- **Hình thoi vàng:** giá dự báo điểm ở ngày đích. Chart riêng bên dưới mới lấy bổ sung giá quan sát từ Vietcap để đối chiếu; dữ liệu này không tự thay weights hoặc snapshot mô phỏng.

**Câu nói khi demo:** “Nhóm huấn luyện thật trên các cặp dữ liệu và nhãn lịch sử. Ridge dự đoán lợi suất phiên kế tiếp rồi quy ra giá đóng cửa. Với tuần/tháng, nhóm lặp cùng model trên giá đã dự báo và mô phỏng thêm sai số để tạo vùng P10–P90. Vì vậy, h=1 là mục tiêu đã train; nhiều bước là kịch bản cần đánh giá riêng, còn giá quan sát bổ sung là dữ liệu thật để đối chiếu.”

## Đối chứng Prophet với model hiện tại

**Prophet** là mô hình dự báo chuỗi thời gian với thành phần xu hướng, mùa vụ và biến hồi quy bổ sung; không phải CNN/LSTM. Thư viện nhận bảng `ds` (ngày), `y` (đại lượng cần học), gọi `fit()` rồi `predict()`. Tham khảo [Quick start chính thức](https://meta.github.io/prophet/docs/quick_start.html) và [quy tắc dùng regressor](https://meta.github.io/prophet/docs/seasonality,_holiday_effects,_and_regressors.html).

Trong lượt này, **`ds = ngày origin t`, `y = log(Close_next / Close_t)`**, cùng mục tiêu h=1 của Ridge; không đưa trực tiếp Close vào Prophet để dự báo mức giá dài hạn. Hai nhánh:

- **Prophet_calendar:** học từ lịch sử nhãn return và ngày origin; không nhận 6 feature Ridge.
- **Prophet_returns6:** thêm đúng 6 feature lợi suất đã biết sau đóng cửa origin. Scaler regressor do Prophet fit trên Train. Khi chạy đệ quy, feature tương lai được tính từ Close đã dự báo, không lấy OHLCV tương lai thật.

Giữ cửa sổ train **3 năm**, cùng các cutoff và **993 cặp Validation 2022–2025**. Mỗi nhánh thử 4 cấu hình: changepoint prior 0,01/0,05 × không có/có mùa vụ năm Fourier bậc 3; giữ mùa vụ tuần bậc 3, không mùa vụ ngày hoặc danh sách ngày lễ. Cả hai chọn **prior 0,05, không mùa vụ năm** theo mean RMSE bằng trọng số từng năm. Đếm đủ **32 fit Validation + 2 fit train ≤2025 để chấm 2026 + 2 candidate tới 29/10/2026 = 36 fit**; Ridge dùng lại artifact đã kiểm tra hash, không fit mới.

| Model | Mean RMSE Validation 2022–2025 ↓ | RMSE h=1 năm 2026 ↓ | Hit 2026 ↑ | Balanced 2026 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Ridge thô | **0,01707812** | 0,02011907 | 50,76% | 54,20% |
| Ridge+bias60 | Không dùng hiệu chỉnh để chọn cấu hình | 0,02011163 | **60,91%** | 56,62% |
| Prophet_calendar thô | 0,01722927 | 0,01985860 | **60,91%** | **57,61%** |
| Prophet_returns6 thô | 0,01738485 | **0,01978407** | 57,36% | 54,02% |
| Zero Return | 0,01709511 | 0,02011574 | N/A | N/A |

Năm 2026 có **202 cặp**, Hit/Balanced tính trên **197 nhãn khác 0**; model lịch sử đều chỉ fit nhãn ≤31/12/2025. Prophet_returns6 giảm RMSE khoảng **1,63%** và MAE giá **1,27%** so Ridge+bias60 trong đoạn này, nhưng mean Validation lại **cao hơn Ridge 1,80%**. Không dùng điểm 2026 đã xem để đổi quy tắc chọn; CI chênh MSE năm 2026 vẫn chứa 0. Thử thêm bias60 cho Prophet không giúp bằng bản thô ở RMSE; không mặc định hiệu chỉnh tốt cho mọi model.

Đã so cả **h=5/h=22 trên cùng 121 origin**, tách raw/first_step/every_step; Prophet có ưu điểm sai số ở chế độ raw/first_step nhưng xu hướng đoán giảm gần hết khiến Balanced chỉ 50%. **Giữ Ridge phục vụ; Prophet là challenger nghiên cứu, chưa deploy.** Chi tiết từng fold, mọi chế độ bias và giới hạn nằm ở [TRAINING_HISTORY.md](TRAINING_HISTORY.md#17a-đợt-9-prophet-đối-chứng-với-ridge--25112026).

![Đối chứng Prophet và Ridge](reports/prophet_comparison/20261125T095057251991Z/comparison.png)

**Tái chạy offline** (tạo một study mới và 36 fit mới, không thay model API):

```powershell
.\venv\Scripts\python.exe -m pip install prophet==1.5.0 cmdstanpy==1.3.2
.\venv\Scripts\python.exe -B -m src.models.prophet_comparison
```

Prophet chỉ thêm vào `requirements.txt` nghiên cứu; `requirements-local.txt` cho API/dashboard giữ nguyên. Giao thức ở `configs/prophet_comparison_v1.json`; [report](reports/prophet_comparison/20261125T095057251991Z/) có protocol, dữ liệu/model/source snapshot, dự báo từng ngày, metric, CI và kiểm chứng. Native uncertainty của Prophet bị tắt trong phép so này; **chưa so chất lượng band Prophet với P10–P90 Ridge**.

## Train lại Ridge, LSTM và Prophet trên cùng giao thức

Đợt **25/11/2026** dùng cùng snapshot Vietcap, nhãn next-session return, cửa sổ 3 năm và ngày đích. Ridge giữ alpha100; Prophet dùng returns6 đã chọn ở đợt trước. **LSTM được train mới**, nhận chuỗi 20/30 phiên × 6 feature; không dùng lại artifact LSTM/Yahoo tham chiếu cũ. Ba seed cố định 42/123/2026, chọn cấu hình bằng dự báo trung bình seed trên Val 2022–2025.

**Chống nhìn trước khi chọn epoch:** lấy 20% cuối bên trong mỗi Train làm inner validation; pilot chọn epoch, rồi khởi tạo lại để refit toàn bộ Train. Năm đem ra chấm không dùng dừng sớm. Cấu hình được chọn là **LSTM16, lookback20, Dropout0,3, Dense8, 1.617 tham số**. Tổng 72 fit gồm **6 Ridge + 6 Prophet + 30 pilot LSTM + 30 full refit LSTM**.

| Model | Mean RMSE Val 2022–2025 ↓ | RMSE h=1 năm 2026 ↓ | Hit 2026 ↑ | Balanced 2026 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Ridge raw | **0,01707812** | 0,02011907 | 50,76% | 54,20% |
| **Ridge+bias60 đang giữ** | Không dùng bias để chọn cấu hình | 0,02011163 | **60,91%** | **56,62%** |
| LSTM trung bình 3 seed | 0,01710129 | 0,02020475 | 51,78% | 56,44% |
| Prophet returns6 raw | 0,01738485 | **0,01978407** | 57,36% | 54,02% |
| Zero Return | 0,01709511 | 0,02011574 | N/A | N/A |

Chấm 2026 trên **202 cặp / 197 nhãn khác 0**, weights lịch sử fit nhãn ≤2025; năm này đã xem, không phải holdout mới hoặc điểm của bundle tháng 10. LSTM có mean Val cao hơn Ridge chỉ **0,136%**, RMSE 2026 cao hơn Ridge+bias **0,46%**; CI chênh MSE chứa 0 nên không kết luận Ridge luôn tốt hơn LSTM. Prophet tốt hơn về sai số ở 2026 nhưng kém hơn trên Val. Đã chấm thêm h5/h22 và cả bias first_step/every_step: LSTM raw tốt hơn Ridge raw ở nhiều bước, nhưng h22 vẫn kém Zero Return. Chưa có cơ sở thay bản phục vụ chỉ từ đoạn đã xem.

**Giữ Ridge cho API; giữ LSTM/Prophet làm challenger nghiên cứu.** “LSTM thường được dùng cho chuỗi thời gian” là lý do thử mô hình, không phải bằng chứng nó luôn dự báo cổ phiếu tốt hơn. Chi tiết từng năm, từng seed, hiệu chỉnh bias, learning curves và giới hạn đầu vào nằm ở [TRAINING_HISTORY, mục 17b](TRAINING_HISTORY.md#17b-đợt-10-train-lại-ridge-lstm-và-prophet-trên-cùng-giao-thức--25112026).

![Đối chứng mới Ridge, LSTM và Prophet](reports/joint_model_comparison/20261125T103911825555Z/comparison.png)

Chạy lại offline: `.\venv\Scripts\python.exe -B -m src.models.joint_model_comparison`; config `configs/joint_model_comparison_v1.json`. [Report](reports/joint_model_comparison/20261125T103911825555Z/) giữ protocol trước fit, source/input/weights ZIP, forecast, metric, seed và kiểm chứng. **166 test đạt; model API và dữ liệu cũ giữ nguyên.**

## Nguồn dataset

| Nguồn | Vai trò |
| --- | --- |
| [Yahoo Finance — FPT.VN](https://finance.yahoo.com/quote/FPT.VN/history/) | Pipeline gốc tải bằng yfinance, `auto_adjust=True`; giữ làm reference |
| [Vietcap — FPT](https://trading.vietcap.com.vn/iq/company?ticker=FPT&tab=overview&isIndex=false) | Nguồn nghiên cứu mới, bundle Ridge local và nhãn đánh giá 2026 |
| KBS | Kiểm tra chéo nguồn trong audit; không thêm mã khác làm feature |

Vietcap được lấy bằng POST `https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart`, body gồm `timeFrame`, `symbols:["FPT"]`, `to`, `countBack`. Snapshot gốc, request, response và hash ở [evaluation 2026](reports/evaluation_2026/20261030T014012158951Z/acquisition.json). Không coi việc mở endpoint bằng GET là cách tải dataset.

Không forward-fill ngày lễ, không điền giá giả, không loại biến động thật chỉ để tăng điểm. Audit nguồn không chứng nhận lịch HOSE hoặc lịch sử point-in-time. `data/raw/` và hai pointer experiment cũ vẫn giữ để tái lập; demo local dùng bundle riêng, tránh ghi đè reference.

## Kết quả và cách đọc

Cùng **202 cặp Vietcap năm 2026 đến 29/10**, 197 actual khác 0:

| Model lịch sử | RMSE log return ↓ | Hit (%) | Balanced (%) |
| --- | ---: | ---: | ---: |
| Ridge train đến cuối 2025 | 0,0201191 | 50,76 | 54,20 |
| Ridge đó + bias nhân quả | 0,0201116 | 60,91 | 56,62 |
| Zero Return | 0,0201157 | N/A | N/A |

Nguồn: [recency/bias metrics](reports/recency_bias/20261030T022440928507Z/metrics.csv). Đây là **backtest hồi cứu của model lịch sử**, không phải điểm của bundle cập nhật đến 29/10. Bias trong backtest cập nhật từ nhãn đã biết; bias của bundle demo được đóng băng. Lợi thế RMSE so Zero Return rất nhỏ; CI mô tả chưa chứng minh edge ổn định. Luôn đoán giảm cũng đạt 59,39% Hit và 50% balanced trên cùng tập.

![Đối chiếu trên cùng tập 2026](docs/assets/training/01_recency_bias.png)

[Nhật ký training có biểu đồ](TRAINING_HISTORY.md) ghi cả lượt tốt hơn, kém hơn và lỗi export, cùng bằng chứng. Không so trực tiếp điểm khác nguồn/tập ngày, không gọi các năm đã xem là holdout mới.

## Dashboard và API local

Dashboard **FPT Forecast Studio** có 4 mục: tổng quan OHLCV, dự báo, đối chứng và hành trình model. Phương pháp/lộ trình nằm trong ba tài liệu gốc. Có tải JSON/CSV. LSTM xuất hiện trong cohort chung 104 cặp tháng 6–10, dùng forecast đã lưu; không âm thầm train/load lại LSTM khi mở dashboard.

**Chọn ngày đích:** vào Dự báo → Chọn ngày, chọn một ngày từ hôm nay tới một tháng sau. Lịch bị giới hạn thêm bởi tối đa 23 bước ngày làm việc từ snapshot; dữ liệu quá cũ sẽ rút ngắn khoảng hoặc từ chối. Cuối tuần chuyển sang weekday kế tiếp, ngày chọn và ngày đích thực hiện được hiển thị riêng; chưa xác minh nghỉ lễ HOSE. Đường xám nối snapshot tới trước khoảng yêu cầu cũng là mô phỏng, không phải giá hôm nay đã quan sát. Đường xanh kéo tới ngày đích, có bảng từng bước và xuất CSV/JSON.

**Kiểu biểu đồ:** trong trang Dự báo, chọn **Đường giá** hoặc **Nến Nhật**. Nến dùng OHLC điều chỉnh của các phiên FPT đã quan sát. Sau phiên cuối trong snapshot, biểu đồ hiển thị đường giá đóng cửa dự báo và vùng kịch bản của model đã chọn.

**Cách cộng bias60:** dashboard mặc định dùng **Mỗi bước · cách cũ** khi chọn Ridge+bias60. Giá dự báo sẽ phản ánh cùng mức hiệu chỉnh ở từng bước. Có thể chuyển sang **Chỉ bước đầu** để đối chiếu. Hai chế độ chia sẻ dự báo một bước. Backtest h=5/h=22 bên dưới áp dụng cho **Chỉ bước đầu**. Cách cũ dùng residual bootstrap đã căn tâm và không áp dụng hệ số nới từ backtest đó.

**Phân tích đường dự báo:** thêm cột tăng/giảm từng bước, biểu đồ thay đổi tích lũy so origin kèm band, các thẻ biên tại ngày đích và đồ thị độ rộng band theo thời gian. Dữ liệu lấy từ cùng response dự báo; có công tắc ẩn/hiện. Return từng bước được đổi từ log return bằng `exp(r) − 1`; band không phải xác suất tăng/giảm hoặc giới hạn lỗ.

**Giải thích dự báo:** dưới biểu đồ giá có mục “Hiểu cách model dự báo”, gồm 3 sơ đồ: lịch sử → 6 feature → scaler/Ridge → giá; vòng lặp nhiều bước; residual bootstrap → vùng kịch bản. Ví dụ tính giá lấy trực tiếp từ kết quả đang xem; nội dung đổi theo Ridge hiệu chỉnh, Ridge thô hoặc Zero Return. Có thể thu gọn cả mục.

**Tổng quan/phân tích:** chọn khung 1 tháng / 3 tháng / 6 tháng / 1 năm / 3 năm / toàn bộ, đồ thị nến hoặc Close, bật/tắt SMA20/50/200 và Bollinger20. Có khối lượng, RSI14, MACD12–26/Signal9, gap/thân nến, ATR14, drawdown, phân bố return và heatmap tháng; công thức/cỡ mẫu được chú thích. Chỉ báo tính trên toàn bộ lịch sử rồi mới thu khung để không mất warm-up. Có công tắc ẩn phân tích chi tiết và tải bảng chỉ báo. Đây là phân tích mô tả snapshot, không thêm feature hoặc train lại Ridge, không gán tỷ lệ phiên tăng thành accuracy và không dùng Bollinger thay band dự báo.

Trang dự báo chọn **hôm nay, ngày mai, 1 tuần hoặc 1 tháng**. Model vẫn chỉ được train cho h=1. Từ bước thứ hai, API cập nhật 6 feature từ chính Close dự báo và chạy Ridge tiếp: đây là **dự báo đệ quy / kịch bản mô phỏng nhiều bước**, không phải model tháng đã train. Đã có backtest h=5/h=22 trên model lịch sử, nhưng chưa kiểm chứng forward cho bundle đang phục vụ và mọi khung lịch. Ngày chỉ bỏ cuối tuần, chưa trừ nghỉ lễ HOSE. Chọn hôm nay/ngày mai rơi cuối tuần sẽ dời sang ngày làm việc dự kiến kế tiếp; tuần/tháng lấy các weekday trong khung lịch. Giới hạn 23 bước từ origin, từ chối khi snapshot quá cũ.

Vùng P10–P90 là residual block-bootstrap mô tả (512 đường, block5, seed cố định). Bản `recursive-ridge6-v4` giữ bias ở bước 1, từ bước 2 dùng Ridge thô; center residual như v3 và bổ sung cấu hình độ rộng cho h5/h22. **Hệ số active hiện là1×**: calibration cố định/rolling đã thử nhưng chưa đạt điều kiện để nới band. Không thay dự báo điểm hoặc bảo đảm coverage80%. Đã backtest chính hàm forecast trên121origin lịch sử, tách62origin đến sau để chấm calibration: Ridge+bias coverage h5=74,19%, h22=67,74%; chưa hơn baseline về RMSE. Xem [TRAINING_HISTORY.md](TRAINING_HISTORY.md), gồm cả thử nghiệm5/21 cũ và5/22 mới, khác cohort nên không so trực tiếp. Đây không phải điểm của bundle đang phục vụ;5/22quan sát cũng khác tuần/tháng theo lịch. Zero Return không được gắn vùng sai số của Ridge. Bấm “hôm nay” không chứng minh forecast phát trước phiên. Chi tiết và tiêu chí chốt1–2model: [ARCHITECTURE.md, mục Forecast Studio](ARCHITECTURE.md#forecast-studio).

| Endpoint | Chức năng |
| --- | --- |
| `GET /health` | Version, default model, cutoff train và ngày snapshot |
| `GET /api/v1/models` | Các model local có thể gọi |
| `POST /api/v1/predict` | `{}` dùng snapshot; hoặc gửi OHLCV điều chỉnh đầy đủ |
| `POST /api/v1/forecast` | `horizon: today/tomorrow/week/month/custom`, custom cần `target_date: YYYY-MM-DD`. Mặc định API là `bias_mode: first_step`; Ridge+bias60 có thể yêu cầu `every_step`. |
| `GET /api/v1/fpt/history` | Lịch sử snapshot |
| `GET /api/v1/fpt/ohlcv` | OHLCV thật cho biểu đồ nến và khối lượng |
| `GET /api/v1/data-quality` | Chất lượng snapshot, feature allowlist và caveats |
| `GET /api/v1/backtest?scope=full_2026` | Metric và forecast cùng 202 cặp |
| `GET /api/v1/backtest?scope=jun_oct_2026&month=2026-10` | Cùng ngày trong tháng, có LSTM reference |
| `GET /api/v1/training-history` | Các giai đoạn và evidence |

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/predict -Method Post -ContentType 'application/json' -Body '{"model":"Ridge+bias60"}'
```

Input custom cần ít nhất 51 OHLCV hợp lệ để vượt warm-up builder hiện tại, đơn vị VND, cùng basis điều chỉnh xuyên suốt chuỗi. Chỉ nhận ngày đã qua, không nhận nến ngày hiện tại/tương lai. Origin phải từ cutoff train/calibration trở đi. API không xác nhận được nguồn hoặc basis do caller khai báo; không tự suy ra ngày đích theo lịch sàn.

## Cấu trúc thư mục và vai trò

Cây dưới đây mô tả cấu trúc hiện tại; các thư mục study trong `research/` và `reports/` được rút gọn. Không đổi tên hoặc di chuyển artifact đã có manifest/hash.

```text
Stock_Prediction_Project/
├── README.md                          Hướng dẫn chạy, model đang dùng và bản đồ project
├── TRAINING_HISTORY.md                Nhật ký train/đối chứng, kết quả và biểu đồ
├── ARCHITECTURE.md                    Khái niệm ML, contract và luồng hệ thống
├── requirements-local.txt            Dependencies chạy API/dashboard nhẹ
├── requirements-colab.txt            Môi trường tái lập training trên Colab
├── requirements.txt                  Dependencies nghiên cứu đầy đủ
├── .streamlit/config.toml            Cấu hình giao diện Streamlit
├── configs/                          Giao thức nghiên cứu + chính sách band đang dùng
├── data/
│   ├── raw/                          Dữ liệu nguồn của pipeline Yahoo v2
│   ├── interim/                      Feature và metadata trước ghép nhãn
│   ├── processed/                    Mẫu có nhãn và các hàng bị loại
│   ├── snapshots/                    Snapshot v2 công khai dạng ZIP + manifest/hash
│   └── backups/                      Phiên bản cũ có giá trị nghiên cứu; gitignored
├── src/
│   ├── data/                         Download, kiểm tra dữ liệu, snapshot và audit nguồn
│   ├── features/                     Feature/nhãn nhân quả và ablation gap/thân nến
│   ├── models/
│   │   ├── local_demo.py             Đóng gói/nạp bundle Ridge đang phục vụ
│   │   ├── forecast_path.py          Inference recursive và residual bootstrap
│   │   ├── prophet_comparison.py     Train/so Prophet offline; không chọn model của API
│   │   ├── joint_model_comparison.py Đối chứng Ridge/LSTM/Prophet; epoch LSTM chọn trong Train
│   │   └── ...                       Training, evaluation, nghiên cứu và dựng báo cáo
│   ├── api/main.py                   FastAPI; nạp LocalRidgeService, trả JSON
│   └── app/
│       ├── streamlit_app.py          Entry point dashboard; gọi HTTP API
│       ├── dashboard_views.py        Bốn trang chính
│       ├── analysis_view.py          Giao diện phân tích lịch sử FPT
│       ├── market_analysis.py        Tính chỉ báo mô tả từ OHLCV
│       ├── forecast_analytics.py     Biểu đồ phân tích response dự báo
│       ├── forecast_explainer.py     Sơ đồ giải thích cách dự báo
│       ├── theme.py                  Style và biểu đồ dùng chung
│       └── check_studio.py           Kiểm tra UI với API local đang chạy
├── models/
│   ├── local_demo.json               Pointer được API hiện tại sử dụng
│   ├── local_demo/ridge6_20261029/    BUNDLE ĐANG CHẠY: weights/scaler + data + calibration
│   ├── experiments/                  REFERENCE CŨ: CPU và lượt Colab đối chứng
│   │   ├── 20261025T124951351761Z/
│   │   └── 20261025T132243824425Z/
│   ├── research/                     WEIGHTS NGHIÊN CỨU theo study/run; gitignored
│   ├── latest_experiment.json        Pointer pipeline v2 cũ; không chọn model API hiện tại
│   └── reference_experiment.json     Pointer CPU reference để tái lập
├── notebooks/                        Notebook EDA, training và đối chứng lưu tại máy local
├── reports/
│   ├── training_history/             Timeline, metric tổng hợp và ghi chú nghiên cứu
│   ├── verification/                 Bằng chứng kiểm tra artifact, API/UI và portability
│   ├── maintenance/                  Nhật ký dọn dẹp và archive hỗ trợ cũ
│   ├── prophet_comparison/           Đối chứng Prophet/Ridge: protocol, metric và weights ZIP
│   ├── joint_model_comparison/       Đối chứng ba family, độ ổn định seed và learning curves
│   └── ...                           Evidence theo study: protocol, metric, forecast,
│                                     biểu đồ, input/source snapshot và quyết định
├── docs/assets/                      Ảnh flow và biểu đồ dùng trong ba tài liệu gốc
├── docs/report/                      Báo cáo LaTeX, PDF và các bản Word
├── docs/presentation/                PPTX tổng quan/demo và ảnh xem trước
├── 3124410287_3124410239_3124410217_3124410054.zip
│                                     Bộ nộp đã duyệt; snapshot source riêng, xem bên dưới
├── examples/predict_latest.json      Ví dụ input JSON cho API hiện tại
├── tests/                            Kiểm tra dữ liệu, thời gian, model và API
└── venv/                             Môi trường Python local; gitignored
```

**Phân biệt ba nhóm:** `src/models/` là **code**, `models/` là **artifact đã train/đóng gói**, còn `reports/` là **kết quả và bằng chứng nghiên cứu**. Dữ liệu phục vụ demo nằm trong bundle `models/local_demo/.../raw.csv`; các CSV ở `data/` chủ yếu phục vụ pipeline/reference nghiên cứu. Team chạy demo chỉ cần môi trường local, code API/UI, bundle serving và những báo cáo mà dashboard đọc; tái lập training cần thêm dữ liệu/config/artifact của đúng study.

## Báo cáo, slide và bộ nộp đã duyệt

- [Báo cáo Word dùng trong bộ nộp](docs/report/bao_cao_fpt_forecasting_word.docx); bản Word lưu thêm ở [bao_cao_fpt_forecasting.docx](docs/report/bao_cao_fpt_forecasting.docx).
- [Báo cáo PDF](docs/report/bao_cao_fpt_forecasting.pdf) đã bổ sung mục 4.9 so sánh Ridge/LSTM/Prophet từ hai study ngày 25/11, với bốn bảng và biểu đồ. Bản cập nhật ngày 01/12/2026 dùng kết quả đã lưu, không train thêm.
- **Phụ lục A trong cả Word, PDF và LaTeX** tổng hợp minh chứng Colab: bảng chia tập, đủ 13 candidate Validation, kết quả Test tám model, đối chiếu CPU–Colab và hai PNG gốc. **Phụ lục B** trình bày đủ **8 cell code và 16 output** của cùng thực nghiệm, theo đúng thứ tự thực thi, kèm giải thích từng bước. Code và output được trích từ notebook đã chạy, không train lại; kết quả vẫn ghi đúng Train Mean thắng Validation và LSTM30 có RMSE Test thấp nhất trong lượt lịch sử này.
- [PowerPoint tổng quan và demo — 16 slide](docs/presentation/FPT_Stock_Forecasting_Tong_quan_va_Demo.pptx), kèm [ảnh xem trước](docs/presentation/FPT_Slides_Xem_truoc.png).
- **Notebook Colab đã thực thi** giữ nguyên 8/8 cell code và 16 output của run `20261025T132243824425Z`, nằm trong `Minh_chung_thuc_nghiem/colab_20261025_executed.ipynb` của [ZIP nộp bài](3124410287_3124410239_3124410217_3124410054.zip); bản local ở `docs/evidence/colab_20261025_executed.ipynb` được Git bỏ qua. [PDF code cùng output](docs/evidence/colab_20261025_code_va_output.pdf) có 12 trang và được lưu trên GitHub. Đây là pipeline Yahoo v2 lịch sử, không phải lượt train mới trên Vietcap ngày 25/11.
- [ZIP nộp bài](3124410287_3124410239_3124410217_3124410054.zip) cập nhật ngày **08/12/2026** chỉ có **4 mục ở cấp ngoài** trong thư mục bộ nộp: `FPT_Stock_Forecasting/`, `Minh_chung_thuc_nghiem/`, PPTX và báo cáo Word. ZIP **45,83 MB**, dưới 50 MB; các notebook vẫn giữ nguyên output. Thư mục `FPT_Stock_Forecasting/docs/report/` trong cả bản giải nén và ZIP có đủ báo cáo `.tex`, `.docx`, `.pdf` cùng bản cập nhật; PDF không đặt thêm ở cấp ngoài.

Source nền trong ZIP lấy từ GitHub `main` tại commit [`767188a9ebd6d5e3b1e553e93b73e25f05c4c636`](https://github.com/PhucTruong11/FPT_Stock_Forecasting/commit/767188a9ebd6d5e3b1e553e93b73e25f05c4c636), đã có hai study Prophet/LSTM. Bộ nộp phủ thêm báo cáo, hình và notebook được cập nhật tại máy; Word và PPTX đặt ở cấp gốc, không lồng ZIP cũ vào source. Bản PDF nằm trong `docs/report/` của project; file thông tin bộ nộp và bảng checksum không đặt ở cấp ngoài theo yêu cầu làm gọn. Notebook vẫn không được push GitHub; thư mục giải nén cùng tên giữ local và được Git bỏ qua.

## Notebook nghiên cứu tại máy local

Các file `.ipynb` và notebook đầu ra Colab được giữ ở máy local. Trong thư mục `notebooks/`, nhóm dùng các file sau:

| Notebook | Mục đích |
| --- | --- |
| `01_eda_fpt.ipynb` | Chất lượng và khám phá snapshot dữ liệu gốc |
| `02_train_deep_learning_fpt.ipynb` | Huấn luyện baseline/LSTM v2, phục vụ phần xây model của môn học; không tự promote sang API |
| `05_training_journey_fpt.ipynb` | Toàn bộ quá trình, CPU/Colab, đối chứng nguồn/window/Ridge, classifier/selective và gap/body |
| `06_compare_predictions_jun_oct_2026.ipynb` | So model lịch sử trên cùng ngày đích, phóng to theo tháng |

Giữ số notebook cũ để ổn định tham chiếu. Đánh giá v2 và demo UI cũ đã được thay bằng hành trình/đối chứng và Streamlit; hai notebook classifier/gap riêng được gom vào phần 11–12 của notebook05. CSV/JSON và source snapshot của mọi nghiên cứu vẫn giữ để tái lập, không giữ thêm bản notebook trùng chức năng.

## Kiểm chứng và kế hoạch tiếp

Đã chạy **141 unit tests** sau đối chứng train cuối;16fit mới/18điều kiện đều có reload/hash kiểm tra. API/UI vẫn giữ bundle trước đó; Studio đã được kiểm tra4mục/4khung ở lượt tích hợp gần nhất. [Kiểm chứng đối chứng window cuối](reports/final_window_comparison/20261101T014607720130Z/verification.json), [backtest/calibration](reports/horizon_calibration/20261101T012415194582Z/adaptive/verification.json), [kiểm chứng v3 trước](reports/recursive_bootstrap/20261101T011353369474Z/verification.json). Bộ kiểm thử nghiên cứu đầy đủ cần `requirements.txt`; `requirements-local.txt` dành cho chạy inference/UI.

Sau mở rộng lịch chọn ngày/phân tích: **149 unit tests đạt**, UI kiểm tra 4 preset, ngày tự chọn min/max/rỗng, khung phân tích ngắn/toàn bộ và lớp chỉ báo bật/tắt. Lượt này 0 fit, giữ nguyên bundle đã chốt; [biên bản dashboard](reports/verification/dashboard_custom_date_20261101.json).

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe -m src.models.training_review
```

Lệnh thứ hai chỉ dựng biểu đồ/timeline từ evidence đã lưu, không retrain. Hướng dẫn forward ledger: [ARCHITECTURE.md, mục Forward ledger](ARCHITECTURE.md#forward-ledger). Dự báo bấm trên dashboard **không tự ghi thành bằng chứng forward**.

Kế hoạch tương lai: thu forecast trước target và chấm khi có nhãn; xem xét drift, acceptance gate và rollback; `h=5`, regime clustering, xác suất/selective tốt hơn là các thí nghiệm đề xuất, chưa có trong bản chính. Code, bundle phục vụ và báo cáo đã được đưa lên GitHub (nhánh `main` và `feature/train-model`), đồng thời backend FastAPI đã được deploy demo công khai lên Render tại [https://fpt-stock-forecasting.onrender.com](https://fpt-stock-forecasting.onrender.com). Các nhật ký ghi “không commit/push” hoặc “chưa deploy” phản ánh trạng thái tại thời điểm nghiên cứu trước yêu cầu bàn giao và triển khai này.

## Ba tài liệu duy nhất

- [README.md](README.md): cách chạy, nguồn và hiện trạng sản phẩm.
- [TRAINING_HISTORY.md](TRAINING_HISTORY.md): quá trình train, đối chứng và các kết luận có biểu đồ.
- [ARCHITECTURE.md](ARCHITECTURE.md): khái niệm ML, data/feature contract, recursive forecast và forward ledger.

Chi tiết báo cáo cũ được gom thành [research_notes.json](reports/training_history/research_notes.json); giữ nguyên hash/nội dung gốc. File CSV/JSON, input/source ZIP và outputs notebook là evidence, không phải dữ liệu rác. Các Markdown cũ có thể xem lại từ Git history, không giữ thêm thư mục tài liệu archive.
