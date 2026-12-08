# Kiến trúc tối thiểu của FPT Forecast Studio

Ôn báo cáo: [hướng dẫn nhóm](docs/report/HUONG_DAN_NHOM_FPT.md). Minh chứng chọn model: [TRAINING_HISTORY](TRAINING_HISTORY.md). Đây là mô tả code/bundle, không xác nhận trạng thái cloud đang chạy.

## Luồng hệ thống

```text
Offline: OHLCV FPT → kiểm tra/lọc → X và y → chia thời gian
       → fit Train → chọn bằng Val → đánh giá/ghi evidence → bundle

Demo: Streamlit → HTTP/JSON → FastAPI → bundle → predict h=1
                                 → forecast đệ quy + bootstrap
     ← giá/return/band ← kết quả suy luận
```

| Phần | Mã cần đọc |
| --- | --- |
| Kiểm tra OHLCV, feature và nhãn | `src/data/contracts.py`, `src/features/build_features.py` |
| Pipeline đối chứng | `src/models/experiment.py` |
| Nạp model/calibration đóng băng | `src/models/local_demo.py` |
| Đệ quy, bootstrap và band | `src/models/forecast_path.py` |
| Endpoint/request | `src/api/main.py` |
| Gọi API và hiển thị | `src/app/streamlit_app.py`, `src/app/dashboard_views.py` |

## Hợp đồng học máy và bundle

- Hồi quy có giám sát, một mã FPT, D1. Nhãn `y_t = ln(C_next / C_t)` tính từ lịch sử; khi inference không đọc giá target chưa xuất hiện.
- X của Ridge là `Log_Return`, `Return_Lag_1/2/5`, `Return_5`, `Return_20`, tính từ 21 Close. Đây là **6 feature, 1 nhãn**, khác chuỗi 60 phiên của LSTM lịch sử.
- Không chia ngẫu nhiên; scaler chỉ fit Train; loại nhãn vượt cutoff; chọn cấu hình bằng Val. Lịch sử đã xem không thành Test mới.
- Đầu ra là return và `C_t × exp(return dự báo)`. Phân loại là nhánh nghiên cứu; clustering/PCA/HMM không phải model phục vụ.

`models/local_demo.json` → `models/local_demo/ridge6_20261029/`: `ridge.pkl` có scaler/Ridge alpha100 đã fit; `calibration.json` có bias/residual; `raw.csv` là snapshot; `manifest.json` ghi feature/cutoff/hash; `backtest.csv.gz` phục vụ đối chứng. Train 3 năm, nhãn cuối 29/10/2026. API kiểm tra bundle, không train theo request.

Ridge raw/+bias dùng cùng trọng số; Zero Return là baseline. `src/models/` là code; `models/experiments/` và `models/research/` là artifact nghiên cứu; `reports/` là evidence. LSTM/XGBoost/Prophet chưa thay bundle chính.

## Forecast Studio

- `POST /api/v1/predict`: h=1; `{}` dùng snapshot. `POST /api/v1/forecast`: lặp h=1, không sinh OHLCV tương lai thật.
- D1 là cả ngày giao dịch. Preset/chọn ngày quy ra weekday, tối đa **23 bước từ snapshot**; chưa xác minh đủ lịch nghỉ HOSE. Snapshot cũ có thể khiến ngày yêu cầu vượt giới hạn.
- **Train** học từ lịch sử thật; **dự báo** ước lượng return chưa biết; **mô phỏng** đưa Close dự báo vào bước sau và lấy mẫu sai số để dựng kịch bản. Không dùng các đường mô phỏng để fit Ridge cuối.
- Dashboard mặc định `every_step`; API bỏ trống `bias_mode` mặc định `first_step`. Một bên lặp cùng bias đóng băng, bên kia chỉ cộng bước đầu; phải chấm riêng hai chính sách.
- P10–P90 từ **512** đường circular block-bootstrap, block **5**, pool residual đã căn tâm. Khoảng 80% giá mô phỏng nằm trong band tại từng ngày; không bảo đảm coverage thật 80% hay toàn đường giá nằm trong band.
- Band factor active **1×**; every-step không áp dụng calibration theo horizon. Backtest h=5/h=22 thuộc model lịch sử, chưa chứng minh độ chính xác forward của bundle hiện tại.
- Chart giá Vietcap bổ sung chỉ để đối chiếu, không sửa snapshot/calibration hay train lại. Nến là OHLC thật đã có; nét đứt là dự báo/mô phỏng.

UI đọc `FPT_API_URL`, có thể gọi API local hoặc Render. Lệnh chạy/cấu hình ở [README](README.md); demo local không cần deploy.

## Forward ledger

`src/models/forward_ledger.py` ghi forecast/outcome theo hash-chain vào `reports/forward_shadow/forecasts.jsonl`. Phát forecast trước khi biết target, giữ version/input hash, chờ nhãn rồi chấm; không backdate. Bấm dự báo trên UI không tự ghi ledger.

Model mới phải được so cùng ngày/nhãn/baseline trên dữ liệu mới trước khi cân nhắc đổi version. Hash-chain local không chứng nhận thời gian bên thứ ba. API/UI hoạt động không đồng nghĩa đã có lịch tự cập nhật data, retrain hoặc auto-promotion.
