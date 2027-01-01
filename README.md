<!-- This file is generated from docs/*.md by scripts/generate_readme.sh. Do not edit it directly. -->

# Quant AutoML Pipeline

> **End-to-End Autonomous Quantitative AutoML Pipeline** — Hệ thống tự động hóa xây dựng, tinh tuyển đặc trưng, huấn luyện tổ hợp mô hình GBDT, đóng gói ONNX siêu nhẹ (`< 5 ms/row`) và kiểm thử mù có tính chi phí ma sát (Friction-Aware Blind OOS Backtesting) cho dữ liệu chuỗi thời gian tài chính.

![Quant AutoML Pipeline Architecture](docs/diagrams/architecture.svg)

---

## Điểm Nổi Bật & Quy Tắc Bất Biến (Core Hard Gates)

| Mã Quy Tắc | Tên Quy Tắc | Bản Chất Kỹ Thuật & Ngưỡng Ràng Buộc |
| :--- | :--- | :--- |
| **RULE-1** | **Zero Look-Ahead Leakage** | `fit()` chỉ được gọi trên tập **Train**. Không xáo trộn dữ liệu (`shuffle=False`). Áp dụng **Purging & Embargo** $h$ nến giữa mọi phân vùng thời gian (`Train`, `Cal-A`, `Cal-B`, `Val`, `OOS`). |
| **RULE-2** | **Decoupled Inference Engine** | Script suy luận `bundle/predictor.py` hoàn toàn độc lập (chỉ import `numpy`, `onnxruntime` và thư viện chuẩn), độ trễ $< 5.0\text{ ms/row}$, tích hợp cảnh báo `DistributionShiftWarning` khi $|z\text{-score}| > 3.0$. |
| **RULE-3** | **Dual-Tier Friction Backtest** | Nghiệm thu độc lập trên tập `OOS` với phí giao dịch (`fee_bps`) + trượt giá (`slippage_bps`), dải đệm trễ **Hysteresis Buffer Bands** (Tier 1 NumPy) và khớp lệnh thực chiến tại `Open[t+1]` qua `backtesting.py` (Tier 2). |

---

# Quick Start & Hướng Dẫn Sử Dụng (`QUICKSTART`)

Tài liệu này hướng dẫn cách cài đặt môi trường, sinh file cấu hình `config.toml` bằng `scripts/generate_config.py` (bao gồm cách đổi nhãn mục tiêu `selected`), chạy toàn bộ pipeline và sử dụng mô hình ONNX xuất xưởng.

---

## 1. Yêu Cầu Hệ Thống & Cài Đặt

- **Hệ điều hành:** Linux / macOS / Windows (WSL2)
- **Python:** $\ge 3.12$
- **Trình quản lý gói:** [`uv`](https://docs.astral.sh/uv/)

```bash
# Cài đặt toàn bộ dependencies (bao gồm cả dev group và backtesting.py)
uv sync
```

---

## 2. Sinh File Cấu Hình `config.toml` Tự Động (`scripts/generate_config.py`)

Dự án cung cấp sẵn script [`scripts/generate_config.py`](scripts/generate_config.py) để tự động quét header của file dữ liệu (`datasets/feature.parquet`, `datasets/label.csv`) và sinh ra file `config.toml` hoàn chỉnh cho cả 5 Phase (có thể chạy được ngay).

### 2.1. Sinh cấu hình mặc định (nhãn nhị phân `is_peak_10`)

```bash
uv run python scripts/generate_config.py --force
```

### 2.2. Đổi nhãn mục tiêu sang nhãn giao dịch có hướng (`allow_entry`)

Khi bạn chọn nhãn dạng chữ có hướng như `allow_entry` (`"Yes - Buy"`, `"Yes - Sell"`, `"No - None"`, `"No - Sideway"`) hoặc `direction_filter` (`"Long"`, `"Short"`, `"None"`), script sẽ **tự động**:
1. Bật `ignore_other_columns = true` trong `[labels]` để bỏ qua các cột nhãn phụ không phải kiểu số trong `datasets/label.csv`.
2. Sinh bảng ánh xạ `[labels.mapping]` chuẩn (`+1` cho Buy/Long, `-1` cho Sell/Short, `0` cho None/Sideway).

```bash
# Đổi sang nhãn allow_entry và ghi đè vào config.toml
uv run python scripts/generate_config.py --selected-label allow_entry --force

# Hoặc xuất ra một file config riêng cho từng thí nghiệm
uv run python scripts/generate_config.py --selected-label allow_entry --output config_allow_entry.toml --force
uv run python scripts/generate_config.py --selected-label direction_filter --output config_direction.toml --force
uv run python scripts/generate_config.py --selected-label entry_filter --output config_entry_filter.toml --force
```

### 2.3. Tùy chỉnh kỳ hạn (`horizon-h`, `target-horizon`) và số lượng Trials

```bash
uv run python scripts/generate_config.py \
  --selected-label allow_entry \
  --horizon-h 21 \
  --target-horizon 5 \
  --tournament-trials 30 \
  --tuning-trials 50 \
  --output config.toml \
  --force
```

### 2.4. Sinh cấu hình cho bài toán Không giám sát (Unsupervised Mode)

```bash
uv run python scripts/generate_config.py --labels-path "" --output config_unsupervised.toml --force
```

### 2.5. Bảng tham số CLI của `scripts/generate_config.py`

| Tham số CLI | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `-o`, `--output` | `config.toml` | Đường dẫn file cấu hình TOML đầu ra. |
| `--features-path` | `datasets/feature.parquet` | Đường dẫn tới file đặc trưng (`.parquet` hoặc `.csv`). |
| `--labels-path` | `datasets/label.csv` | Đường dẫn tới file nhãn (truyền `""` nếu chạy Unsupervised). |
| `--timestamp-col` | Auto-detect (`Date`) | Tên cột thời gian chung giữa file features và labels. |
| `--price-col` | Auto-detect (`Close`) | Tên cột giá dùng để tự suy `fwd_ret_*` và tính P&L trong backtest. |
| `--min-match-ratio` | `0.95` | Tỷ lệ khớp timestamp tối thiểu khi inner-join features và labels. |
| `--selected-label` | Auto (`is_peak_10`) | Tên cột nhãn mục tiêu cần huấn luyện (`is_peak_10`, `allow_entry`, `direction_filter`, ...). |
| `--keep-all-labels` | `False` | Nếu bật cờ này, sẽ đặt `ignore_other_columns = false` (yêu cầu mọi cột trong file nhãn đều là số). |
| `--horizon-h` | `21` | Số nến Purging & Embargo giữa các tập dữ liệu (phải $\ge$ kỳ hạn lớn nhất trong `ic_horizons`). |
| `--target-horizon` | `5` | Kỳ hạn mục tiêu chính (nến) để tính ICIR và lọc đặc trưng ở Phase 2. |
| `--tournament-trials` | `30` | Số lượt thử ngẫu nhiên cho mỗi mô hình GBDT ở vòng đấu loại. |
| `--tuning-trials` | `50` | Số lượt tối ưu sâu bằng Optuna Bayesian TPE. |
| `--force` | `False` | Ghi đè file cấu hình đã tồn tại mà không hỏi xác nhận. |

---

## 3. Chạy Toàn Bộ Pipeline

```bash
# Chạy với config.toml mặc định và xuất toàn bộ báo cáo + model bundle vào runs/default
uv run quantautoml run --config config.toml --out runs/default

# Hoặc chạy với cấu hình nhãn allow_entry
uv run quantautoml run --config config_allow_entry.toml --out runs/allow_entry
```

---

## 4. Sử Dụng Gói Suy Luận Độc Lập (`bundle/predictor.py`)

Sau khi chạy xong pipeline, thư mục `runs/default/bundle/` chứa trọn bộ mô hình ONNX và file `predictor.py` **không phụ thuộc vào thư viện `quantautoml` hay bất kỳ framework huấn luyện nào** (chỉ cần `numpy` và `onnxruntime`):

```python
import numpy as np
from runs.default.bundle.predictor import Predictor

# 1. Khởi tạo Predictor từ thư mục bundle
predictor = Predictor("runs/default/bundle")

# 2. Chuẩn bị ma trận đặc trưng thô X (shape: [N, n_raw_features], dtype: np.float32)
X_live = np.zeros((1, 824), dtype=np.float32)

# 3. Dự báo điểm tín hiệu đã hiệu chuẩn Temperature Scaling
# - Bài toán nhị phân: trả về xác suất lớp 1 P(y=1)
# - Bài toán đa lớp có hướng (-1, 0, +1): trả về kỳ vọng lớp có hướng
scores = predictor.predict(X_live)

# 4. Hoặc lấy toàn bộ ma trận xác suất của từng lớp [N, n_classes]
probs = predictor.predict_proba(X_live)
```

---

# Configuration (`config.toml`)

Pipeline được cấu hình bằng file TOML, được kiểm tra hợp lệ chặt chẽ bằng Pydantic v2 (`quantautoml.common.config.PipelineConfig`, `load_config(path)`). Mọi khóa lạ (extra fields) hoặc sai kiểu dữ liệu đều bị từ chối ngay khi nạp.

---

## Tổng Hợp Toàn Bộ Tham Số Thời Gian & Cửa Sổ Nến (Time & Horizon Parameters)

Tất cả các tham số thời gian trong `config.toml` đều được tính theo đơn vị **số lượng cây nến (bars/candles)**. Bảng dưới đây tổng hợp ý nghĩa của từng tham số và quy đổi tương đương trên **khung nến 5 phút** (giả định ~51 nến/ngày giao dịch như VN30F1M hoặc 288 nến/ngày với thị trường 24/7):

| Tham số trong `config.toml` | Mặc định | Đơn vị | Quy đổi trên nến 5 phút (VN30 ~51 nến/ngày) | Ý nghĩa & Vai trò trong Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| `split.horizon_h` | `21` | Nến (bars) | ~105 phút (~2 giờ giao dịch) | **Khoảng đệm Purging & Embargo:** Số cây nến bị cắt bỏ tại ranh giới giữa các tập (`Train`, `Cal-A`, `Cal-B`, `Val`, `OOS`) và giữa các fold Walk-Forward để triệt tiêu rò rỉ nhãn tương lai. **Bắt buộc $\ge$ kỳ hạn lớn nhất trong `ic_horizons` và $\ge$ số NaN ở cuối của mọi cột nhãn.** |
| `features.ic_horizons` | `{1, 5, 10, 21}` | Nến $\to$ Cột | 5 phút, 25 phút, 50 phút, 105 phút | **Cấu trúc kỳ hạn đa chiều (Term Structure):** Ánh xạ từ độ trễ $h$ nến sang cột lợi suất tương lai `fwd_ret_h = Close[t+h]/Close[t] - 1`. Dùng ở tầng `F3_num` để kiểm tra tính đơn điệu suy giảm của tín hiệu theo thời gian, và `h=1` dùng ở `F5b` (`f5_regime_synergy`) để gán nhãn chế độ thị trường nhân quả. |
| `features.target_horizon` | `5` | Nến (bars) | 25 phút (5 nến 5 phút) | **Kỳ hạn mục tiêu chính ($h_{\text{target}}$):** Kỳ hạn chuẩn (phải thuộc khóa của `ic_horizons`) dùng để tính `ICIR`, kiểm định `Benjamini-Hochberg FDR` (`F3_num`), ưu tiên khử đa cộng tuyến (`F4_num_spearman`, `F4_num_dcor`) và gom cụm hành vi IC (`F4_num_cluster`). |
| `features.rolling_window` | `63` | Nến (bars) | ~315 phút (~1.2 phiên giao dịch) | **Cửa sổ trượt tính đặc trưng (Feature Rolling Window):** Độ dài cửa sổ cuộn để tính: (1) Peak Rolling Variance ở tầng `F2_num`; (2) Chuỗi Rolling Spearman IC & ICIR ở tầng `F3_num` và `F4_num_cluster`; (3) Phân vùng 3 pha thị trường Bull/Bear/Sideways ($\pm 0.5\sigma$) ở tầng `F5b`. |
| `backtest.rank_window` | `2000` | Nến (bars) | ~39 phiên (~2 tháng giao dịch) | **Cửa sổ xếp hạng phân vị nhân quả (Causal Percentile Window):** Tại mỗi nến OOS $t$, điểm dự báo `scores[t]` được xếp hạng phần trăm so với `2000` cây nến quá khứ gần nhất $[t - 1999, t]$ để quyết định vào/thoát lệnh qua `HysteresisBuffer`. (`2000 - 1` nến đầu tiên của OOS sẽ ở trạng thái đứng ngoài `pos = 0` để tích lũy đủ cửa sổ). |
| `backtest.ic_window` | `500` | Nến (bars) | ~10 phiên (~2 tuần giao dịch) | **Cửa sổ đánh giá rủi ro OOS (OOS Rolling IC & Stress Window):** Dùng trong `OOSBacktestRunner` cho 2 mục đích: (1) Tính chuỗi Rolling Rank IC trên tập OOS để suy ra chỉ số `ICIR`; (2) Tính lợi suất thị trường trượt `500` nến để xác định các cây nến sụt giảm mạnh nhất (`downside_quantile` 20% thấp nhất) khi đo `Downside IC`. |

---

## Phase 1 — Ingestion, Labels & Adaptive Temporal Split (`[data]`, `[labels]`, `[split]`)

```toml
[data]
features_path   = "datasets/feature.parquet"
labels_path     = "datasets/label.csv"   # bỏ trống / lược bỏ -> Unsupervised
timestamp_col   = "Date"
min_match_ratio = 0.95
# date_from     = "2022-01-01"           # tùy chọn: cắt dữ liệu từ mốc này (ISO-8601, inclusive)
# date_to       = "2024-12-31"           # tùy chọn: cắt dữ liệu tới mốc này (inclusive hết ngày nếu YYYY-MM-DD)

[labels]
selected             = "is_peak_10"      # cột nhãn mục tiêu; hoặc "allow_entry", "direction_filter"
ignore_other_columns = true              # true: bỏ qua các cột nhãn phụ khác trong labels_path

[split]
horizon_h = 21                           # số nến Purging & Embargo ở mọi ranh giới tập dữ liệu; >= 1
static_ratios = [75, 5, 5, 5, 10]        # tùy chọn: tỷ lệ [Train, Cal-A, Cal-B, Val, OOS] khi N >= 10,000 (mặc định [60, 10, 10, 10, 10])
```

| Khóa | Mặc định | Bắt buộc | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `data.features_path` | — | Có | Đường dẫn tới file ma trận đặc trưng (`.parquet` hoặc `.csv`). |
| `data.labels_path` | `None` | Không | Đường dẫn tới file nhãn (`.parquet` hoặc `.csv`); nếu lược bỏ $\to$ chạy chế độ `UNSUPERVISED`. |
| `data.timestamp_col` | `"timestamp"` | Không | Tên cột thời gian ở cả hai file. Được chuẩn hóa tự động về UTC `datetime64[us]` và kiểm tra tăng dần nghiêm ngặt. |
| `data.min_match_ratio` | `0.95` | Không | Tỷ lệ khớp timestamp tối thiểu `(0.0, 1.0]` khi inner-join `features` và `labels`. Nếu thấp hơn sẽ ném `TimestampAlignmentError`. |
| `data.date_from` | `None` | Không | Mốc thời gian bắt đầu (ISO-8601 `YYYY-MM-DD` hoặc `YYYY-MM-DDTHH:MM:SS[Z]`, inclusive). Cắt ngay đầu bước Ingestion trước mọi xử lý (encode/join/`fwd_ret_h`). |
| `data.date_to` | `None` | Không | Mốc thời gian kết thúc (ISO-8601, inclusive; nếu dạng `YYYY-MM-DD` thì tính tới `23:59:59.999999` UTC). Đảm bảo `date_from <= date_to`. |
| `labels.selected` | `None` | Có (nếu có `labels_path`) | Tên cột nhãn dùng để suy luận loại bài toán (`binary_classification` hoặc `multiclass_classification`) và huấn luyện mô hình. |
| `labels.ignore_other_columns` | `false` | Không | Khi đặt `true`, bộ nạp dữ liệu chỉ giữ lại đúng cột `labels.selected` và bỏ qua mọi cột khác trong file nhãn (rất hữu ích khi file `label.csv` chứa nhiều cột chữ/boolean khác không dùng tới). Các cột `fwd_ret_*` cho Phase 2 sẽ được tự động tính từ cột giá `Close`. |
| `labels.mapping` | `None` | Không | Bảng `[labels.mapping]` ánh xạ nhãn dạng **chuỗi văn bản** sang **số có hướng** trước khi suy luận bài toán (xem mục `[labels.mapping]` bên dưới). |
| `split.horizon_h` | — | Có | Số cây nến Purging & Embargo bị loại bỏ tại mỗi ranh giới giữa các tập `Train`, `Cal-A`, `Cal-B`, `Val`, `OOS` ($\ge 1$). |
| `split.static_ratios` | `[60, 10, 10, 10, 10]` | Không | Tỷ lệ 5 phần nguyên dương `[Train, Cal-A, Cal-B, Val, OOS]` có tổng bằng `100` khi chạy chế độ `STATIC_5WAY` ($N \ge 10{,}000$). Script `scripts/generate_config.py` sinh mặc định `[75, 5, 5, 5, 10]`. |

### Nhãn có hướng (`[labels.mapping]`)

Khi huấn luyện trên các nhãn văn bản có hướng như `allow_entry` hoặc `direction_filter`, khai báo thêm bảng `[labels.mapping]`:

```toml
[labels]
selected = "allow_entry"
ignore_other_columns = true

[labels.mapping]
"Yes - Buy"    = 1
"Yes - Sell"   = -1
"No - None"    = 0
"No - Sideway" = 0
"NaN"          = 0        # Tùy chọn: gán các dòng trống giữa chuỗi (mid-series NaN/null) về lớp 0
```

- Nhiều nhãn chữ có thể ánh xạ về cùng một con số (ví dụ `"No - None"` và `"No - Sideway"` cùng gộp về lớp trung tính `0`).
- **Ánh xạ giá trị trống (`"NaN" = 0` hoặc `NaN = 0`):** Nếu trong `[labels.mapping]` có khai báo khóa `"NaN"` (hoặc `"nan"`, `""`, `"null"`, `"None"`), toàn bộ các dòng bị trống nhãn ở giữa chuỗi (`mid-series NaN`, ví dụ 2 cây nến cuối mỗi phiên giao dịch trong `allow_entry`) sẽ được gán thẳng về lớp `0` thay vì tạo ra mã `UNLABELED = -1`, trong khi các dòng `NaN` ở cuối toàn bộ chuỗi dữ liệu (`trailing NaN` do forward-looking horizon) vẫn được bảo toàn để cắt bỏ an toàn.
- Mô hình GBDT sẽ huấn luyện trên mã lớp `0..K-1` theo thứ tự tăng dần của số đã map (`-1` $\to$ lớp `0` Sell, `0` $\to$ lớp `1` Flat, `+1` $\to$ lớp `2` Buy).
- Khi suy luận trong `predictor.py` và chạy Backtest, điểm dự báo (`score`) của bài toán đa lớp được tính bằng kỳ vọng lớp $\sum_{c=0}^{K-1} c \cdot P(y=c) = 1 + P(\text{Buy}) - P(\text{Sell})$, đồng biến 100% với hiệu xác suất có hướng $P(\text{Buy}) - P(\text{Sell})$ mà `HysteresisBuffer` sử dụng để vào lệnh Long/Short.

### Quy tắc chia phân vùng tự động (`AdaptiveTimeSeriesSplitter`)
- **Khi $N \ge 10,000$ dòng (`STATIC_5WAY`):** Chia tĩnh 5 tập liên tiếp theo thời gian: **Train (60%) $\to$ Cal-A (10%) $\to$ Cal-B (10%) $\to$ Val (10%) $\to$ OOS (10%)**, mỗi ranh giới cách nhau đúng `horizon_h` nến.
- **Khi $500 \le N < 10,000$ dòng (`OOF_ASSISTED`):** Chia **Train (80%) $\to$ Val (10%) $\to$ OOS (10%)** và tự động tạo 5-fold Expanding Walk-Forward OOF trên Train để cấp dữ liệu cho `Cal-A` và `Cal-B`.

---

## Phase 2 — Dual-Branch Leakage-Free Feature Funnel (`[features]`, v1.9)

```toml
[features]
# Chung & Fail-fast gates
ic_horizons = { 1 = "fwd_ret_1", 5 = "fwd_ret_5", 10 = "fwd_ret_10", 21 = "fwd_ret_21" }
target_horizon = 5
price_col = "Close"
min_features = 20
max_features = 50
exclude_patterns = []

# F0: Type Router
cat_max_unique = 32

# F1: Triage theo nhánh
num_max_nan_ratio = 0.60
cat_max_nan_ratio = 0.9999
# winsorize_quantiles = [0.005, 0.995]   # tùy chọn (mặc định None = tắt; xuất node Clip vào preprocessor.onnx)

# F2 (Numeric): Degenerate Variance & Stationarity
max_top_freq_ratio = 0.995
min_cv = 1e-6
min_unique_ratio = 0.0
# max_peak_var_ratio = 5.0               # tùy chọn (mặc định None = tắt)
max_lag1_autocorr = 0.995
max_temporal_drift = 1.5
stationarity_blocks = 4
# max_unconditional_drift = 1.2          # tùy chọn (mặc định None = tắt)
# max_block_std_ratio = 3.5              # tùy chọn (mặc định None = tắt)
# max_adjacent_equal_ratio = 0.85        # tùy chọn (mặc định None = tắt)
# max_temporal_eta2 = 0.5                # tùy chọn (mặc định None = tắt)
temporal_eta2_blocks = 8

# F3 (Numeric): ICIR & BH-FDR
rolling_window = 63
icir_min = 0.30
fdr_alpha = 0.05
monotonic_tolerance = 0.05
# min_ic_sign_consistency = 0.75         # tùy chọn (mặc định None = tắt)

# F4: Intra-branch Redundancy & Clustering
spearman_threshold = 0.90
dcor_threshold = 0.85
cluster_distance = 0.30
cluster_keep_ratio = 0.50
cat_su_threshold = 0.85

# F5: Merge, Cross-Branch SU, Regime Causal & Cross-Type Synergy
cross_su_threshold = 0.85
cat_max_bins = 32
mi_floor = 0.0
min_surviving_regimes = 1
synergy_delta = 0.01
synergy_top_k_per_branch = 30

# F6: JMI
jmi_cat_max_bins = 16
```

Toàn bộ **39 khóa** hợp lệ trong `FeaturesConfig(_Strict)` (các khóa v1.8 cũ như `max_nan_ratio`, `max_features_ratio`, `synergy_top_ratio`, `regime_max_ratio`, `regime_mi_ir_min`, `regime_f3_max_ratio`, `gbdt_mix_*` đã bị xóa và sẽ bị từ chối với `extra="forbid"`):

| Khóa | Mặc định | Ràng buộc | Tầng lọc | Ý nghĩa chi tiết |
| :--- | :--- | :--- | :--- | :--- |
| `features.ic_horizons` | `{}` | Bắt buộc (không rỗng) | **F3_num, F5b** | Ánh xạ kỳ hạn (số nến $h$) sang tên cột lợi suất tương lai. `DataIngestion` tự suy `fwd_ret_h = Close[t+h]/Close[t] - 1` từ `price_col` nếu thiếu. |
| `features.target_horizon` | `None` | Bắt buộc, thuộc `ic_horizons` | **F3_num, F4_num** | Kỳ hạn mục tiêu chính ($h_{\text{target}}$) dùng để tính ICIR, BH-FDR và ưu tiên khử trùng lặp. |
| `features.price_col` | `"Close"` | Tên cột trong `X` | Ingestion | Tên cột giá đóng cửa trong file features dùng để tự suy `fwd_ret_*`. |
| `features.min_features` | `20` | `>= 1`, `<= max_features` | **Validate #1 & #2** | Ngưỡng số đặc trưng tối thiểu (kiểm định 2 lần tại `01_data` và cuối `02_features`; dừng pipeline bằng `FeatureSelectionError`). |
| `features.max_features` | `50` | `>= 1`, `>= min_features` | **F6 (JMI)** | Số lượng đặc trưng tối đa được chốt bởi bộ chọn tham lam `f6_jmi`. |
| `features.exclude_patterns` | `[]` | `list[str]` | **F1_num, F1_cat** | Danh sách chuỗi con loại trừ tên cột (`pattern in name`) ngay ở bước triage của cả 2 nhánh. |
| `features.cat_max_unique` | `32` | `>= 2` | **F0 (Router)** | Số giá trị nguyên duy nhất tối đa trên `Train` để định tuyến cột vào nhánh `categorical`. |
| `features.num_max_nan_ratio` | `0.60` | `(0.0, 1.0]` | **F1_num** | Ngưỡng tỷ lệ `NaN` tối đa cho nhánh `numeric` trên tập `Train`. |
| `features.cat_max_nan_ratio` | `0.9999` | `(0.0, 1.0]` | **F1_cat** | Ngưỡng tỷ lệ khuyết tối đa cho nhánh `categorical` (giữ các cờ sự kiện thưa `{1, NaN}`). |
| `features.winsorize_quantiles` | `None` | `0 < lo < hi < 1` hoặc `None` | **F1_num** | Fit cận phân vị trên `Train` để cắt ngoại lai (bảo toàn `NaN`) và biên dịch thành node `Clip` trong `preprocessor.onnx`. |
| `features.max_top_freq_ratio` | `0.995` | `(0.0, 1.0]` | **F2_num** | Tỷ lệ xuất hiện tối đa của một giá trị đơn lẻ (lọc cột gần hằng số bất biến theo $N$). |
| `features.min_cv` | `1e-6` | `>= 0.0` | **F2_num** | Hệ số biến thiên `\|std / max(\|mean\|, 1e-12)\|` tối thiểu. |
| `features.min_unique_ratio` | `0.0` | `[0.0, 1.0]` | **F2_num** | Tùy chọn opt-in: tỷ lệ `n_unique / n_valid` tối thiểu (chỉ áp khi `> 0.0` và `n_unique > 2`). |
| `features.max_peak_var_ratio` | `None` | `> 0.0` hoặc `None` | **F2_num** | Tùy chọn: tỷ số tối đa giữa `P90(rolling_var)` và phương sai toàn tập `Train`. |
| `features.max_lag1_autocorr` | `0.995` | `(0.0, 1.0)` | **F2_num** | Ngưỡng tự tương quan bậc 1 cho cổng AND unit-root (đi cùng `max_temporal_drift`). |
| `features.max_temporal_drift` | `1.5` | `> 0.0` hoặc `None` | **F2_num** | Ngưỡng độ trôi trung bình giữa `stationarity_blocks` khối thời gian cho cổng AND unit-root (`None` = tắt). |
| `features.stationarity_blocks` | `4` | `>= 2` | **F2_num, F3_num** | Số khối thời gian liên tiếp dùng tính `temporal_drift`, `block_std_ratio` và `block_sign_consistency`. |
| `features.max_unconditional_drift` | `None` | `> 0.0` hoặc `None` | **F2_num** | Tùy chọn: loại biến trôi trung bình độc lập với `lag1_autocorr`. |
| `features.max_block_std_ratio` | `None` | `> 1.0` hoặc `None` | **F2_num** | Tùy chọn: loại biến drift phương sai (`max(std_block) / min(std_block)` vượt ngưỡng). |
| `features.max_adjacent_equal_ratio` | `None` | `(0.0, 1.0)` hoặc `None` | **F2_num** | Tùy chọn: loại biến bậc thang/lịch có tỷ lệ nến liền kề bằng nhau vượt ngưỡng. |
| `features.max_temporal_eta2` | `None` | `(0.0, 1.0)` hoặc `None` | **F2_num** | Tùy chọn: loại biến time-proxy theo ANOVA $\eta^2$ qua `temporal_eta2_blocks` khối. |
| `features.temporal_eta2_blocks` | `8` | `>= 2` | **F2_num** | Số khối thời gian liên tiếp tính ANOVA $\eta^2$. |
| `features.rolling_window` | `63` | `>= 2` | **F2_num–F5b** | Cửa sổ trượt (bars) tính Rolling Variance, Rolling Rank IC, hành vi cụm và Regime nhân quả. |
| `features.icir_min` | `0.30` | `float` | **F3_num** | Ngưỡng `\|ICIR(target_horizon)\| > icir_min`. |
| `features.fdr_alpha` | `0.05` | `(0.0, 0.05]` | **F3_num** | Mức kiểm soát Benjamini-Hochberg FDR trên p-value Rolling Rank IC không chồng lấn. |
| `features.monotonic_tolerance` | `0.05` | `>= 0.0` | **F3_num** | Dung sai kiểm tra suy giảm đơn điệu `\|ICIR\|` qua các kỳ hạn $h \ge h_{\text{target}}$. |
| `features.min_ic_sign_consistency` | `None` | `(0.0, 1.0]` hoặc `None` | **F3_num** | Tùy chọn: tỷ lệ khối thời gian tối thiểu cùng dấu IC với toàn `Train`. |
| `features.spearman_threshold` | `0.90` | `(0.0, 1.0]` | **F4_num_spearman** | Ngưỡng `\|Spearman rho\|` tối đa khi khử đa cộng tuyến đơn điệu tham lam. |
| `features.dcor_threshold` | `0.85` | `(0.0, 1.0]` | **F4_num_dcor** | Ngưỡng Fast AVL Distance Correlation tối đa khi khử đa cộng tuyến phi tuyến. |
| `features.cluster_distance` | `0.30` | `(0.0, 1.0)` | **F4_num_cluster** | Ngưỡng cắt cây `fcluster(..., method="average")` trên khoảng cách hành vi `1 - \|corr(RollingIC)\|`. |
| `features.cluster_keep_ratio` | `0.50` | `(0.0, 1.0]` | **F4_num_cluster** | Tỷ lệ giữ lại mỗi cụm: `max(1, ceil(cluster_keep_ratio * len(members)))` xếp theo `(-MI_MM, -\|ICIR\|, j)`. |
| `features.cat_su_threshold` | `0.85` | `(0.0, 1.0]` | **F4_cat_dedup** | Ngưỡng Symmetric Uncertainty tối đa khi khử trùng lặp nội bộ nhánh `categorical`. |
| `features.cross_su_threshold` | `0.85` | `(0.0, 1.0]` | **F5a (`f5_cross_su`)** | Ngưỡng Symmetric Uncertainty tối đa giữa 2 cột khác nhánh (`numeric` vs `categorical`). |
| `features.cat_max_bins` | `32` | `>= 2` | **F4_cat_dedup, F5a** | Số mức hữu hạn tối đa khi rời rạc hóa biến `categorical` để tính `MI_MM` và `SU`. |
| `features.mi_floor` | `0.0` | `>= 0.0` | **F5b** | Ngưỡng sàn MI hiệu chỉnh $\chi^2_{0.99}$ trong mỗi chế độ thị trường Bull/Bear/Sideways. |
| `features.min_surviving_regimes` | `1` | `[1, 3]` | **F5b** | Số chế độ tối thiểu vượt `mi_floor` (bị kẹp theo `n_valid_regimes`). |
| `features.synergy_delta` | `0.01` | `>= 0.0` | **F5b** | Lợi ích tương tác tối thiểu sau trừ $\chi^2_{0.99}/(2N)$ (nats) để bảo vệ cặp Synergy. |
| `features.synergy_top_k_per_branch` | `30` | `>= 2` | **F5b** | Số cột top theo `MI_MM` từ **mỗi nhánh** ghép vào pool xét cặp Synergy. |
| `features.jmi_cat_max_bins` | `16` | `>= 2` | **F6 (`f6_jmi`)** | Số mức hữu hạn tối đa cho cột `categorical` khi tính Miller-Madow JMI. |

---

## Phase 3 — Modern GBDT Tournament & Deep Optuna Tuning (`[models]`)

```toml
[models]
tournament_trials        = 30
tuning_trials            = 50
n_wf_folds               = 5
diversity_threshold      = 0.88
marginal_gain_threshold  = 0.015
wf_consistency_threshold = 0.60
complexity_penalty       = 0.25
# ic_window              = 500             # tùy chọn (mặc định None = thích ứng tối đa 500 nến)
random_state             = 42
device                   = "auto"        # "auto" (GPU cho XGBoost/CatBoost nếu có CUDA), "cpu", hoặc "cuda"
refit_on_train_cal       = false         # true: refit model cuối trên Train+Cal-A+Cal-B sau khi khóa trọng số & T
enabled_models            = ["lightgbm", "xgboost", "catboost"]
multiclass_mode           = "factorized"  # "factorized" (Regime x Direction) hoặc "flat"
regime_balance_power      = 0.5
direction_tier_power      = 1.0
balance_direction_prior   = true
tuning_objective          = "ic_sharpe"   # "ic_sharpe" (mặc định) | "dual_head" (2 Optuna study tách riêng Regime & Direction)
regime_tuning_trials      = 40
regime_complexity_penalty = 0.02
direction_logloss_weight  = 0.25
tournament_logloss_weight = 0.25
tail_inversion_penalty    = 0.0
```

| Khóa | Mặc định | Ràng buộc | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `models.tournament_trials` | `30` | `>= 1` | Ngân sách số lượt thử `RandomSampler` đồng nhất cấp cho **mỗi** họ mô hình ở vòng đấu loại. |
| `models.tuning_trials` | `50` | `>= 1` | Số lượt tối ưu hóa siêu tham số sâu bằng `TPESampler(multivariate=True)` + `HyperbandPruner` cho các mô hình được chọn (hoặc cho nhánh Direction khi `tuning_objective = "dual_head"`). |
| `models.n_wf_folds` | `5` | `>= 2` | Số fold Expanding Window Walk-Forward trên tập Train (mỗi fold đều áp dụng embargo `horizon_h` nến). |
| `models.diversity_threshold` | `0.88` | `(0.0, 1.0]` | Ngưỡng tương quan dự đoán tối đa cho phép giữa các mô hình trong Ensemble. Nếu $\max \text{corr} \ge 0.88$ $\to$ tự động fallback về Single Best Model. |
| `models.marginal_gain_threshold` | `0.015` | `>= 0.0` | Mức cải thiện Rank IC tối thiểu ($+1.5\%$) của tổ hợp so với mô hình đơn tốt nhất để chấp nhận Ensemble. |
| `models.wf_consistency_threshold` | `0.60` | `(0.0, 1.0]` | Tỷ lệ số fold Walk-Forward tối thiểu ($\ge 60\%$, tức $\ge 3/5$ folds) mà tổ hợp phải thắng mô hình đơn tốt nhất. |
| `models.complexity_penalty` | `0.25` | `>= 0.0` | Hệ số phạt độ phức tạp cây trong hàm mục tiêu Optuna: $\text{Score} = \text{IC Sharpe}_{\text{WF}} - \lambda \times \text{Complexity}$ (áp dụng cho nhánh Direction khi `tuning_objective = "dual_head"`). |
| `models.ic_window` | `None` | `>= 20` hoặc `None` | Cửa sổ rolling IC không chồng lấn trong từng fold Walk-Forward (`fold_subwindow_ics`). Khi `None`, tự động thích ứng theo cỡ fold `max(20, min(500, n // 4))`; khi chỉ định tường minh, clamp theo `n // 4` trên fold nhỏ. |
| `models.random_state` | `42` | `int` | Hạt giống ngẫu nhiên đảm bảo tính tái lập 100%. |
| `models.device` | `"auto"` | `"auto"` \| `"cpu"` \| `"cuda"` | Thiết bị huấn luyện GBDT: `"auto"` tự động bật GPU CUDA cho XGBoost & CatBoost nếu có GPU NVIDIA (giữ LightGBM trên CPU); `"cpu"` ép chạy 100% CPU. |
| `models.refit_on_train_cal` | `false` | `bool` | Tùy chọn opt-in (`STATIC_5WAY`): sau khi khóa siêu tham số, trọng số SLSQP và Temperature $T$, refit lại bản sao model cuối trên `Train + Cal-A + Cal-B` (giữ nguyên `FeatureFunnel` trên `Train`, tuyệt đối không chạm `Val`/`OOS`). |
| `models.enabled_models` | `["lightgbm", "xgboost", "catboost"]` | Tập con hợp lệ | Danh sách các họ mô hình GBDT tham gia đấu loại. Nếu chỉ chỉ định 1 mô hình duy nhất (ví dụ `["catboost"]`), bước đấu loại `ModelTournament` được tự động bỏ qua (0 trial) và đi thẳng sang bước tuning sâu. |
| `models.multiclass_mode` | `"factorized"` | `"factorized"` \| `"flat"` | Kiến trúc phân loại đa lớp: `"factorized"` tách 2 đầu Regime + Direction (`FactorizedGBDCandidate`), `"flat"` huấn luyện 1 mô hình đa lớp phẳng. |
| `models.regime_balance_power` | `0.5` | `[0.0, 1.0]` | Số mũ cân bằng tần suất $w_z \propto \pi_z^{-\alpha}$ cho đầu Regime (khi suy luận tự động Bayes-invert về $q_{\text{obs}}$). |
| `models.direction_tier_power` | `1.0` | `[0.0, 2.0]` | Số mũ trọng số cường độ $w_{\text{dir}} \propto z^{\gamma}$ trên $\{z \ge 1\}$ cho đầu Direction. |
| `models.balance_direction_prior` | `true` | `bool` | Cân bằng trọng số 50/50 dương/âm trong từng tầng độ lớn $z \ge 1$ của Direction Head nhằm triệt tiêu thiên kiến xu hướng bull/bear lịch sử của tập Train. |
| `models.tuning_objective` | `"ic_sharpe"` | `"ic_sharpe"` \| `"dual_head"` | Chế độ hàm mục tiêu Optuna: `"ic_sharpe"` (1 study chung) hoặc `"dual_head"` (tách 2 study độc lập: Study 1 Regime tối ưu $-\text{LogLoss}(q_{\text{obs}}, z)$, Study 2 Direction tối ưu $\text{IC Sharpe} - \alpha_{\text{dir}}(\text{LL}_{\text{dir}} - \ln 2)$). |
| `models.regime_tuning_trials` | `40` | `>= 1` | Số lượng trial Optuna TPE dành cho **Study 1 (Regime Head)** khi `tuning_objective = "dual_head"`. |
| `models.regime_complexity_penalty` | `0.02` | `>= 0.0` | Hệ số phạt độ phức tạp cho đầu Regime khi `tuning_objective = "dual_head"` (nhẹ hơn `complexity_penalty` để tránh underfit lớp biên). |
| `models.direction_logloss_weight` | `0.25` | `>= 0.0` | Trọng số phạt vượt chuẩn Binary LogLoss $\alpha_{\text{dir}}$ trong **Study 2 (Direction Head)** khi `tuning_objective = "dual_head"`. |
| `models.tournament_logloss_weight` | `0.25` | `>= 0.0` | Trọng số phạt vượt chuẩn Multiclass LogLoss $(\text{mean\_logloss} - \ln C)$ trong `ModelTournament` khi `tuning_objective = "dual_head"`. |
| `models.turnover_penalty` | `0.0` | `>= 0.0` | Hệ số phạt độ giật tín hiệu dự báo (`1 - lag1_autocorr`) trên fold Walk-Forward trong `DeepOptunaTuner` nhằm ưu tiên mô hình mượt, ít vòng quay sau phí. |
| `models.symmetry_penalty` | `0.0` | `>= 0.0` | Hệ số phạt lệch hiệu năng giữa chiều tăng và chiều giảm (`|Recall_+ - Recall_-|`) trên fold Walk-Forward trong `DeepOptunaTuner`. |
| `models.tail_inversion_penalty` | `0.0` | `>= 0.0` | Hệ số phạt đảo chiều đuôi cực đoan (`D9 < D7-D8` hoặc `D0 > D1-D2`, chuẩn hóa theo $\sigma_y$) trong `ModelTournament` và `DeepOptunaTuner`. |

---

## Phase 4 — Convex SLSQP Ensemble & Temperature Calibration (`[ensemble]`)

```toml
[ensemble]
min_weight             = 0.05
max_weight             = 0.60
n_bootstrap            = 200
bootstrap_sample_ratio = 0.80
bootstrap_block_size   = 20
shrinkage_factor       = 0.10
hurdle_ratio           = 0.05
max_ece_threshold      = 0.05
# ic_window            = 500               # tùy chọn (mặc định None = thích ứng tối đa 500 nến)
random_state           = 42
```

| Khóa | Mặc định | Ràng buộc | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `ensemble.min_weight` | `0.05` | `[0.0, 1.0]` | Cận dưới trọng số $w_i$ của mỗi mô hình trong bài toán tối ưu lồi SLSQP trên tập `Cal-A` (`min_weight < max_weight`). |
| `ensemble.max_weight` | `0.60` | `(0.0, 1.0]` | Cận trên trọng số $w_i$ của mỗi mô hình trong SLSQP, chống tập trung rủi ro vào một mô hình duy nhất. |
| `ensemble.n_bootstrap` | `200` | `>= 10` | Số vòng Moving Block Bootstrap trên tập `Cal-A` để giải SLSQP và lấy vector trọng số trung vị (median weights). |
| `ensemble.bootstrap_sample_ratio` | `0.80` | `(0.0, 1.0]` | Tỷ lệ kích thước mẫu trong mỗi lần lấy mẫu Moving Block Bootstrap trên `Cal-A` (80% số dòng). |
| `ensemble.bootstrap_block_size` | `20` | `>= 1` | Độ dài khối liên tiếp (bars) cho Moving Block Bootstrap nhằm bảo toàn cấu trúc tự tương quan thời gian. |
| `ensemble.shrinkage_factor` | `0.10` | `[0.0, 1.0]` | Hệ số co cụm $\lambda$ kéo trọng số trung vị về trọng số đều $1/K$: $w_{\text{shrunk}} = (1-\lambda)w_{\text{med}} + \lambda (1/K)$. |
| `ensemble.hurdle_ratio` | `0.05` | `>= 0.0` | **Hurdle Gate (Out-of-Bag):** Dự đoán OOB của SLSQP phải vượt qua cả Single Best Model và Equal Weights ($1/K$) ít nhất $+5\%$ IC Sharpe; nếu không đạt sẽ tự động fallback. |
| `ensemble.max_ece_threshold` | `0.05` | `(0.0, 1.0]` | Ngưỡng sai số hiệu chuẩn kỳ vọng tối đa (Expected Calibration Error $< 0.05$) sau khi tối ưu Temperature Scaling ($T > 0$) trên tập `Cal-B`. |
| `ensemble.ic_window` | `None` | `>= 20` hoặc `None` | Cửa sổ rolling IC không chồng lấn khi chấm `IC Sharpe` và kiểm tra cổng hurdle trong `BootstrapShrinkageEngine` (`Cal-A` / OOF). Khi `None`, tự động thích ứng `max(10, min(500, n // 10))`; khi chỉ định tường minh, clamp theo `n // 4` trên lát cắt nhỏ. |
| `ensemble.random_state` | `42` | `int` | Hạt giống ngẫu nhiên cho quá trình lấy mẫu Bootstrap. |

---

## Phase 5 — ONNX Bundle Packaging & Dual-Tier Friction Backtest (`[packaging]`, `[backtest]`)

```toml
[packaging]
precision_tol     = 1e-4
drift_z_threshold = 3.0
latency_budget_ms = 5.0
std_floor         = 1e-8
latency_repeats   = 200

[backtest]
price_col         = "Close"
open_col          = "Open"
execution_price   = "close"              # "close" (Close[t]->Close[t+1]) hoặc "next_open" (Open[t+1]->Open[t+2])
fee_bps           = 4.0
slippage_bps      = 1.0
top_pct           = 0.20
exit_pct          = 0.30
signal_ema_span   = 1                    # EMA nhân quả làm mượt score (1 = tắt; >= 1)
min_hold_bars     = 0                    # Số nến nắm giữ vị thế tối thiểu (0 = tắt; >= 0)
# eod_flat_time   = "14:25"              # tùy chọn (mặc định None): ép đóng lệnh (pos=0) từ HH:MM trở đi
rank_window       = 2000
ic_window         = 500
min_rank_ic       = 0.035
min_icir          = 0.40
min_net_sharpe    = 1.20
max_mdd           = 0.18
downside_quantile     = 0.20
min_downside_ic       = 0.0
mc_enabled            = true
mc_n_simulations      = 2000
# mc_block_size       = 6                # tùy chọn (None = tự động theo quy tắc N^(1/3))
mc_slippage_jitter_cv = 0.5
mc_drop_trade_prob    = 0.05
mc_delay_bar_prob     = 0.05
mc_random_state       = 42
```

### 1. Tham số Đóng gói ONNX (`[packaging]`)

| Khóa | Mặc định | Ràng buộc | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `packaging.precision_tol` | `1e-4` | `> 0.0` | **Precision Gate:** Độ lệch tuyệt đối tối đa cho phép $\max |\hat{y}_{\text{py}} - \hat{y}_{\text{onnx}}|$ trên toàn bộ tập `Val`. Nếu vượt ngưỡng, pipeline ném `PrecisionValidationError` và hủy xuất bundle. |
| `packaging.drift_z_threshold` | `3.0` | `> 0.0` | Ngưỡng $|z\text{-score}|$ (so với `train_mean` và `train_std` lưu trong `features_schema.json`) để `predictor.py` phát cảnh báo `DistributionShiftWarning` khi suy luận. |
| `packaging.latency_budget_ms` | `5.0` | `> 0.0` | Ngân sách độ trễ suy luận tối đa cho phép (ms/dòng) đối với batch 1 dòng. |
| `packaging.std_floor` | `1e-8` | `> 0.0` | Giá trị sàn cho độ lệch chuẩn `train_std` nhằm tránh lỗi chia cho 0 đối với các đặc trưng có phương sai cực nhỏ. |
| `packaging.latency_repeats` | `200` | `>= 1` | Số lần lặp đo thời gian suy luận batch 1 dòng (lấy trung vị median) để nghiệm thu gate độ trễ. |

### 2. Tham số Kiểm thử mù OOS & Chi phí ma sát (`[backtest]`)

| Khóa | Mặc định | Ràng buộc | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `backtest.price_col` | `"Close"` | Tên cột trong `X` | Cột giá đóng cửa trong ma trận đặc trưng thô của tập `OOS` dùng để tính lợi suất thị trường $r_t = \text{Close}_{t+1}/\text{Close}_t - 1$. |
| `backtest.open_col` | `"Open"` | Tên cột trong `X` | Cột giá mở cửa dùng khi `execution_price = "next_open"`. |
| `backtest.execution_price` | `"close"` | `"close"` \| `"next_open"` | Chế độ giá khớp lệnh ở Tier 1: `"close"` (mặc định) hoặc `"next_open"` ($r_t = \text{Open}_{t+2}/\text{Open}_{t+1} - 1$, đồng bộ với Tier 2). Báo cáo OOS luôn kèm `daily_net_sharpe` ($\times\sqrt{252}$) và `deflated_sharpe_ratio`. |
| `backtest.fee_bps` | `4.0` | `>= 0.0` | Phí giao dịch **một chiều (per-side)** (Taker fee) tính theo **Basis Points** ($1\text{ bps} = 0.01\% = 10^{-4}$), đồng bộ với `realworld.commission`. |
| `backtest.slippage_bps` | `1.0` | `>= 0.0` | Độ trượt giá khớp lệnh **một chiều (per-side)** tính theo **Basis Points**. Mỗi lần thay đổi vị thế chịu chi phí `|w_t - w_{t-1}| * (fee_bps + slippage_bps) / 10000` (`= 2 * turnover * one_way_cost`, tổng cả vòng vào–ra = `2 * (fee_bps + slippage_bps)`). |
| `backtest.top_pct` | `0.20` | `(0.0, 0.5)` | **Ngưỡng mở vị thế (Entry Percentile):** Mở Long (`+1`) khi phân vị tín hiệu $\ge 1 - \text{top\_pct}$ (`0.80`, tức Top 20%); mở Short (`-1`) khi phân vị $\le \text{top\_pct}$ (`0.20`, tức Bottom 20%). |
| `backtest.exit_pct` | `0.30` | `[top_pct, 0.5)` | **Ngưỡng đóng vị thế (Hysteresis Exit Percentile):** Đang Long chỉ đóng về Flat (`0`) khi phân vị tụt xuống $< 1 - \text{exit\_pct}$ (`0.70`); đang Short chỉ đóng khi phân vị vượt lên $> \text{exit\_pct}$ (`0.30`). Khoảng đệm `[0.20, 0.30]` giúp triệt tiêu nhiễu đảo lệnh liên tục quanh ngưỡng. |
| `backtest.signal_ema_span` | `1` | `>= 1` | **Làm mượt tín hiệu nhân quả (Causal EMA):** Hệ số $\alpha = 2 / (\text{span} + 1)$ áp lên điểm tín hiệu trước khi tính phân vị trong `HysteresisBuffer` (`1` = giữ nguyên bản; an toàn với `NaN`/`±inf`). Đánh giá `Rank IC`/`ICIR`/`Downside IC` vẫn dùng raw score gốc. |
| `backtest.min_hold_bars` | `0` | `>= 0` | **Thời gian nắm giữ tối thiểu:** Khi mở vị thế (`0 → ±1`), bắt buộc giữ tối thiểu `min_hold_bars` nến liên tiếp trước khi cho phép thoát/đảo lệnh (`0` = tắt; gặp `NaN` vẫn thoát về phẳng an toàn). |
| `backtest.rank_window` | `2000` | `>= 20` | Số cây nến quá khứ trong cửa sổ trượt nhân quả dùng để tính phân vị tín hiệu cho `HysteresisBuffer`. |
| `backtest.ic_window` | `500` | `>= 20` | Cửa sổ trượt (số nến) trên tập OOS để tính chuỗi Rolling Rank IC (cho `ICIR`) và lợi suất thị trường trượt (cho `Downside IC`). |
| `backtest.min_rank_ic` | `0.035` | float | **Hard Gate 1:** Rank IC tối thiểu trên toàn tập OOS (`rank_ic > 0.035`). |
| `backtest.min_icir` | `0.40` | float | **Hard Gate 2:** ICIR tối thiểu trên tập OOS (`icir > 0.40`). |
| `backtest.min_net_sharpe` | `1.20` | float | **Hard Gate 3 (RULE-3):** Net Sharpe thường niên hóa tối thiểu sau khi đã trừ phí giao dịch và trượt giá (`net_sharpe > 1.20`). |
| `backtest.max_mdd` | `0.18` | `> 0.0` | **Hard Gate 4:** Mức sụt giảm vốn tối đa (Max Drawdown) cho phép trên đường cong vốn ròng (`max_drawdown < 0.18` tức $< 18\%$). |
| `backtest.downside_quantile` | `0.20` | `(0.0, 0.5)` | Phân vị xác định các cây nến thị trường sụt giảm mạnh (20% các kỳ có lợi suất trượt `ic_window` thấp nhất). |
| `backtest.min_downside_ic` | `0.0` | float | **Hard Gate 5:** Rank IC tối thiểu trong các kỳ thị trường sụt giảm (`downside_ic >= 0.0`), đảm bảo mô hình không gãy khi thị trường stress. |
| `backtest.mc_enabled` | `true` | `bool` | Bật/tắt kiểm định độ bền Monte Carlo sau OOS (`07_backtest/04_monte_carlo_report.json`). |
| `backtest.mc_n_simulations` | `2000` | `[50, 50000]` | Số vòng mô phỏng Block Bootstrap (Execution Perturbation giới hạn tối đa `500`, Permutation tối đa `1000`). |
| `backtest.mc_block_size` | `None` | `>= 1` \| `None` | Độ dài khối cho Circular Block Bootstrap (`None` = tự động thích nghi theo $N^{1/3}$). |
| `backtest.mc_slippage_jitter_cv` | `0.5` | `[0.0, 5.0]` | Hệ số biến thiên (CV) nhiễu trượt giá LogNormal tỷ lệ theo biến động tức thời của tài sản. |
| `backtest.mc_drop_trade_prob` | `0.05` | `[0.0, 0.5)` | Xác suất bỏ lỡ ngẫu nhiên mỗi chuỗi giao dịch trong Execution Perturbation Monte Carlo. |
| `backtest.mc_delay_bar_prob` | `0.05` | `[0.0, 0.5)` | Xác suất trễ khớp 1 nến cho mỗi chuỗi giao dịch trong Execution Perturbation Monte Carlo. |
| `backtest.mc_random_state` | `42` | `int` | Hạt giống ngẫu nhiên cho bộ sinh số Monte Carlo (tái lập 100%). |

### 3. Tham số Mô phỏng Khớp lệnh Thực chiến Tier 2 (`[realworld]` — `backtesting.py`)

```toml
[realworld]
enabled          = false         # true: tự động chạy Tier 2 backtesting.py sau khi Tier 1 accepted
cash             = 1000000.0
commission       = 0.00025
margin           = 1.0
size             = "auto"        # "auto", "start_cash" ("_start_cash"), số nguyên >= 1 (vd: 1), hoặc tỷ lệ vốn (0, 1)
trade_on_close   = false
ohlcv_open_col   = "Open"
ohlcv_high_col   = "High"
ohlcv_low_col    = "Low"
ohlcv_close_col  = "Close"
ohlcv_volume_col = "Volume"
```

| Khóa | Mặc định | Ràng buộc | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `realworld.enabled` | `false` | `bool` | Cờ bật/tắt tầng backtest thực chiến Tier 2 (`backtesting.py`). Đặt `false` để chỉ chạy Tier 1 (NumPy vectorized); đặt `true` để tự động xuất thêm `realworld_report.json`, `trades.csv`, `backtest_report.html` và `returns_curve.png` khi Tier 1 `accepted = true`. |
| `realworld.cash` | `1_000_000.0` | `> 0.0` | Số vốn khởi tạo ban đầu (`initial_cash`) của tài khoản mô phỏng. |
| `realworld.commission` | `0.0005` | `>= 0.0` | Tỷ lệ phí giao dịch trên mỗi chiều khớp lệnh (`0.0005` = `0.05%` = `5 bps`). |
| `realworld.margin` | `1.0` | `> 0.0` | Tỷ lệ ký quỹ (`1.0` = không dùng đòn bẩy; `0.2` = đòn bẩy 5x). |
| `realworld.size` | `"auto"` | Xem các chế độ bên dưới | **Chế độ đi khối lượng lệnh (`Size`) cho mỗi giao dịch:**<br>• `"auto"`: Dùng toàn bộ vốn khả dụng hiện tại (`equity` lãi kép / compounding, hành vi mặc định của `backtesting.py`).<br>• `"start_cash"` hoặc `"_start_cash"`: Cố định ngân sách mỗi lệnh theo vốn ban đầu `cash` (không nhân lãi kép khi thắng; tự động giới hạn theo `equity` hiện có nếu tài khoản đang sụt giảm).<br>• Số nguyên $\ge 1$ (ví dụ `size = 1` hoặc `size = 5`): **Cố định số lượng hợp đồng/cổ phiếu** cho mỗi lệnh (ví dụ `size = 1` = đánh cố định 1 hợp đồng VN30F1M để cột `PnL` trong `trades.csv` phản ánh trực tiếp số điểm chỉ số).<br>• Số thực trong khoảng `(0.0, 1.0)` (ví dụ `size = 0.5`): Dùng một tỷ lệ phần trăm cố định (50%) của vốn `equity` hiện tại cho mỗi lệnh. |
| `realworld.trade_on_close` | `false` | `bool` | `false`: Tín hiệu tại nến $t$ sẽ khớp lệnh Market tại giá `Open` của nến $t+1$ (chống thiên kiến giá đóng cửa). |
| `realworld.out_html` | `None` | `str \| None` | Đường dẫn xuất biểu đồ nến HTML tương tác (`backtest_report.html`). |
| `realworld.out_trades_csv` | `None` | `str \| None` | Đường dẫn xuất nhật ký lệnh chi tiết (`trades.csv`). |
| `realworld.out_returns_curve` | `None` | `str \| None` | Đường dẫn xuất biểu đồ đường cong lợi nhuận lũy kế theo từng lệnh (`returns_curve.png`). |

---

## Phase 6 — Predict-to-Order Execution (`[execution]`)

Xem đầy đủ bảng tham số chi tiết tại [`docs/specs/06-execution.md`](specs/06-execution.md). Công tắc chọn 1 trong 3 module độc lập:

```toml
[execution]
enabled = true
module  = "meta_label"       # "meta_label" | "boosted_tree_kelly" | "nsga2"
# Module 2 (boosted_tree_kelly):
# tree_kelly_n_trees = 20, tree_kelly_max_depth = 2, tree_kelly_fraction = 0.5, tree_kelly_min_size = 0.25
# Module 3 (nsga2):
# evo_population_size = 32, evo_generations = 15, evo_pareto_val_limit = 12, evo_winrate_weight = 0.25, evo_return_weight = 0.15
```

| Khóa | Mặc định | Ràng buộc | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `execution.module` | `"meta_label"` | `"meta_label"` \| `"boosted_tree_kelly"` \| `"nsga2"` | Chọn 1 trong 3 module Execution độc lập: `"meta_label"` (Grid Search + L2-Logistic), `"boosted_tree_kelly"` (Grid Search + Shallow Boosted Trees + Fractional Kelly), hoặc `"nsga2"` (NSGA-II đa mục tiêu Pareto tối ưu Sharpe, Win Rate, Net Return và Risk/Cost trên `Cal`). |


---

# Danh Mục Báo Cáo & Artifacts Đầu Ra (`OUTPUTS`)

Khi chạy lệnh `uv run quantautoml run --config config.toml --out runs/default`, pipeline sẽ tạo ra các báo cáo JSON, tập dữ liệu phân đoạn `.npz` và gói mô hình `bundle/` trong thư mục đích. Dưới đây là ý nghĩa và cách đọc từng file:

---

## 1. Cấu Trúc Thư Mục Kết Quả (`runs/default/`)

```
runs/default/
├── 00_run_manifest.json                     # Danh mục trạng thái & artifacts của toàn bộ 7 giai đoạn
├── config.toml                              # Bản sao cấu hình chính xác đã dùng cho lần chạy
├── 01_data/
│   ├── 01_ingestion_report.json             # Báo cáo nạp dữ liệu, đồng bộ UTC, ép kiểu float32 & suy diễn fwd_ret_*
│   ├── 02_task.json                         # Loại bài toán (binary/multiclass/unsupervised), danh sách lớp & tên cột thô
│   ├── 03_split_report.json                 # Báo cáo chia tập dữ liệu (Static 5-way hoặc OOF) & số dòng Purging/Embargo
│   └── segments/
│       ├── train.npz                        # Dữ liệu phân đoạn Train (X, y, timestamps, index)
│       ├── cal_a.npz                        # Dữ liệu phân đoạn Cal-A (SLSQP Ensemble Optimization)
│       ├── cal_b.npz                        # Dữ liệu phân đoạn Cal-B (Temperature Calibration)
│       ├── val.npz                          # Dữ liệu phân đoạn Validation (kiểm tra sai số số học ONNX < 1e-4)
│       └── oos.npz                          # Dữ liệu phân đoạn Out-of-Sample (chỉ đọc bởi OOSBacktestRunner)
├── 02_features/
│   ├── 01_funnel_report.json                # Nhật ký chi tiết 14 bước phễu hai nhánh (f0_router -> f6_jmi): số cột vào/ra & lý do loại
│   └── 02_selected_features.json            # Danh sách selected_features, numeric_features & categorical_features
├── 03_models/
│   ├── 01_tournament_report.json            # Kết quả đấu loại 30 trials x N mô hình (bỏ qua nếu enabled_models chỉ có 1 mô hình)
│   ├── 02_decision_report.json              # Quyết định chọn Single Best Model hay Ensemble (Diversity, Marginal Gain, WF)
│   └── 03_tuning_report.json                # Kết quả tối ưu siêu tham số chuyên sâu bằng Optuna TPE + Hyperband
├── 04_ensemble/
│   ├── 01_ensemble_report.json              # Trọng số tối ưu SLSQP (Block Bootstrap + Shrinkage 1/K + OOB Hurdle 5%, ic_window_used)
│   ├── 02_calibration_report.json           # Tham số nhiệt độ T > 0, ECE guard, prior-power class multipliers & Rank Invariance
│   └── 03_cal_oos_predictions.npz           # Cache xác suất pre-refit trên Cal-A/Cal-B (chống refit leakage cho bước 06_execution)
├── 05_packaging/
│   └── bundle/                              # Gói mô hình ONNX độc lập sẵn sàng triển khai Production
│       ├── bundle_manifest.json             # Danh mục file trong bundle & sai số max_abs_diff thực tế trên tập Val
│       ├── ensemble_meta.json               # Trọng số mô hình, tham số nhiệt độ T, class_multipliers, ngưỡng drift_z_threshold
│       ├── features_schema.json             # Hợp đồng dữ liệu (input_features, model_features, train_mean, train_std)
│       ├── preprocessor.onnx                # Đồ thị ONNX tiền xử lý v1.9 (Opset 17: IsInf -> Gather -> Clip -> CatRemap)
│       ├── model_0.onnx                     # Mô hình GBDT ONNX (hoặc model_0_dir.onnx + model_0_regime.onnx khi bật factorized)
│       └── predictor.py                     # Engine suy luận độc lập thuần numpy + onnxruntime (predict, predict_proba, predict_class)
├── 06_execution/
│   ├── 01_policy_tournament.json            # Kết quả đấu loại policy Predict-to-Order trên Cal-A/Cal-B và đánh giá ổn định trên Val
│   ├── 02_policy_artifact.json              # Policy tốt nhất sau hurdle cùng tham số biên & risk/turnover config
│   ├── 03_oos_order_plan.npz                # Kế hoạch tỷ trọng vị thế OOS (target_weights, timestamps, index)
│   ├── 04_oos_execution_report.json         # Báo cáo hiệu năng execution trên Val & OOS (Gross/Net Sharpe, cost_drag, turnover, distribution_shift)
│   └── order_engine.py                      # Engine chuyển xác suất thành lệnh độc lập thuần numpy (RULE-2)
└── 07_backtest/
    ├── 01_backtest_report.json              # Báo cáo nghiệm thu mù OOS (Rank IC, ICIR, Gross/Net/Daily Sharpe, DSR, MDD, Gates, Classification, distribution_shift)
    ├── 02_realworld_report.json             # (Tùy chọn Tier 2) Báo cáo mô phỏng khớp lệnh Open[t+1] qua tempusonebt
    ├── 03_regime_diagnostics.json           # (Sinh bởi `quantautoml diagnose`) Chẩn đoán read-only đa segment (close vs next_open)
    ├── 04_monte_carlo_report.json           # (Tùy chọn `mc_enabled`) Kiểm định Monte Carlo OOS (Block Bootstrap, Perturbation, Permutation)
    ├── backtest_report.html                 # (Tùy chọn Tier 2) Biểu đồ nến HTML tương tác
    ├── returns_curve.png                    # (Tùy chọn Tier 2) Biểu đồ đường cong PnL lũy kế theo từng lệnh
    └── trades.csv                           # (Tùy chọn Tier 2) Nhật ký giao dịch chi tiết
```

---

## 2. File Nào Lưu Các Đặc Trưng Cuối Cùng Được Chọn?

Có **3 file** giúp bạn tra cứu và kiểm toán các đặc trưng (features) được chọn:

1. **`02_selected_features.json` (Tra cứu nhanh danh sách cuối cùng):**
   Lưu 3 mảng: `"selected_features"` (theo thứ tự đầu ra `transform()`), `"numeric_features"`, và `"categorical_features"` sau tầng chốt cuối `f6_jmi`.
   ```json
   {
     "selected_features": [
       "rvi",
       "close_vs_session_range",
       "vortex_diff",
       "kdjdk"
     ],
     "numeric_features": ["rvi", "close_vs_session_range", "vortex_diff"],
     "categorical_features": ["kdjdk"]
   }
   ```
2. **`bundle/features_schema.json` (Hợp đồng đầu vào & thống kê chuẩn hóa):**
   Lưu cả `input_features` (toàn bộ cột thô đầu vào), `model_features` (các cột sau `preprocessor.onnx`), cùng vector `train_mean` và `train_std` được tính thuần túy trên tập `Train` để kiểm tra cảnh báo trôi phân phối (`DistributionShiftWarning` khi $|z| > 3.0$).
3. **`01_funnel_report.json` (Giải thích vì sao từng đặc trưng được giữ hoặc bị loại):**
   Ghi lại đủ 14 bước theo thứ tự cố định (`f0_router` $\to$ `f1_num` $\to$ `f2_num` $\to$ `f3_num` $\to$ `f4_num_spearman` $\to$ `f4_num_dcor` $\to$ `f4_num_cluster` $\to$ `f1_cat` $\to$ `f2_cat` $\to$ `f3_cat` $\to$ `f4_cat_dedup` $\to$ `f5_cross_su` $\to$ `f5_regime_synergy` $\to$ `f6_jmi`). Với mỗi cột bị loại trong trường `"dropped"`, file ghi rõ lý do định lượng (ví dụ: `non-stationary: lag1_autocorr=0.99994 > 0.995 and temporal_drift=2.270 > 1.5`, `icir |0.154| <= icir_min 0.3`, `dcor=0.9850 > 0.85 with kept 'vortex_diff'`, hoặc `cluster 0: not in top 1/2 (...)`).

---

## 3. Cách Đọc Báo Cáo Nghiệm Thu `backtest_report.json`

File `backtest_report.json` tổng hợp toàn bộ chỉ số kiểm định mù trên tập `OOS` và kết quả kiểm tra **6 Hard Gates**:

| Trường trong `backtest_report.json` | Ý nghĩa định lượng | Điều kiện PASS Gate |
| :--- | :--- | :--- |
| `rank_ic` | Hệ số tương quan hạng Spearman giữa điểm dự báo và nhãn trên toàn tập OOS. | `> min_rank_ic` (`0.035`) |
| `icir` | Tỷ số $\text{Mean}(\text{Rolling IC}) / \text{Std}(\text{Rolling IC})$ với cửa sổ `ic_window` nến. | `> min_icir` (`0.40`) |
| `gross_sharpe` | Sharpe thường niên hóa trước khi trừ phí giao dịch và trượt giá. | *(Tham khảo đối chiếu)* |
| `net_sharpe` | Sharpe thường niên hóa **sau khi trừ phí sàn (`fee_bps`) + trượt giá (`slippage_bps`)**. | `> min_net_sharpe` (`1.20`) |
| `max_drawdown` | Mức sụt giảm vốn tối đa từ đỉnh (MDD) trên đường cong vốn ròng (`cumprod(1 + R_net)`). | `< max_mdd` (`0.18` tức 18%) |
| `downside_ic` | Rank IC tính riêng trên các cây nến thị trường sụt giảm mạnh nhất (`downside_quantile` 20% thấp nhất). | `>= min_downside_ic` (`0.0`) |
| `mean_turnover` | Vòng quay danh mục trung bình trên mỗi cây nến: $\frac{1}{2}|\text{pos}_t - \text{pos}_{t-1}|$. | *(Đo tần suất đảo lệnh)* |
| `latency_ms` | Độ trễ suy luận trung vị (median) cho 1 dòng dữ liệu qua `predictor.py`. | `< latency_budget_ms` (`5.0` ms) |
| `periods_per_year` | Số cây nến trung bình mỗi năm (suy tự động từ timestamps thực tế của tập OOS). | *(Dùng để thường niên hóa Sharpe)* |
| `n_overnight_gaps` | Số khoảng nghỉ qua đêm / cuối tuần (bước nhảy thời gian $> 3\times$ bước nến trung vị). | *(Kiểm tra tính liên tục chuỗi)* |
| `accepted` | `true` nếu và chỉ nếu **tất cả 6 gates** trong `"gates"` đều đạt `true`. | `failed_gates == []` |

---

# Feature Funnel Specification & Policies: Quant AutoML Pipeline (v1.9)

Tài liệu này mô tả kiến trúc và chính sách của **Phễu Lọc Đặc Trưng Hai Nhánh 7 tầng (`F0 -> F6`)** ở phiên bản `v1.9`. Toàn bộ trạng thái chỉ được `fit()` trên **`split.train`** (`RULE-1`), tuân thủ chuẩn `np.float32` và biên dịch trực tiếp thành đồ thị `preprocessor.onnx` (Opset 17, `RULE-2`).

---

## 1. Kiến Trúc Hai Nhánh (`Numeric` / `Categorical`)

Ở `v1.9`, các phễu đơn nhánh 9 tầng cũ (`GBDT Mix`, `BarrierRegimeScorer`, cột `is_nan_*` và `bool_fill`) đã được thay thế hoàn toàn bằng kiến trúc **Dual Sub-Pipelines**:
- Khâu khử `±Inf -> NaN` và chuyển `bool`/`text` sang mã số rời rạc diễn ra ngay tại **Phase 01 (`DataIngestion`)** (và `FeatureFunnel.transform()` cùng `preprocessor.onnx` giữ chốt phòng thủ `±Inf -> NaN`).
- **F0 (`TypeRouter`)** tách ma trận `X` thành hai luồng `X_num` và `X_cat` dựa trên metadata và thống kê `Train`.
- `F1..F4` xử lý chuyên biệt theo đúng bản chất toán học của từng kiểu dữ liệu (`f2_cat` và `f3_cat` được bỏ qua có ghi log).
- **F5** hợp nhất hai nhánh bằng Symmetric Uncertainty liên luồng và kiểm định Regime / Cross-Type Synergy; **F6** chốt tập tinh tuyển bằng **Miller-Madow JMI**.

```mermaid
flowchart TD
    Ing["Phase 01: DataIngestion\n±Inf -> NaN | bool/text -> float32 ordinal\nValidate #1: n_initial >= min_features (20)"] --> F0["F0: TypeRouter (f0_router)\nTách X -> X_num & X_cat trên Train"]

    F0 --> F1N["F1_num: Triage\nexclude_patterns · nan_ratio <= 0.60 · optional Clip"]
    F1N --> F2N["F2_num: Quality\nVariance + Stationarity (unit-root AND + opt-in gates)"]
    F2N --> F3N["F3_num: ICIR & BH-FDR\nRolling Rank IC · |ICIR| > 0.30 · FDR <= 0.05 · monotonic"]
    F3N --> F4N["F4_num: Redundancy\nSpearman (0.90) -> Fast dCor (0.85) -> IC Cluster (top 50%)"]

    F0 --> F1C["F1_cat: Triage & Remap\nexclude_patterns · nan_ratio <= 0.9999\nTrain -> 0..K-1 (giữ NaN, unseen -> NaN), < 2 states drop"]
    F1C --> F23C["F2_cat / F3_cat\nBỏ qua (skipped: categorical branch)"]
    F23C --> F4C["F4_cat_dedup\nGreedy SU <= 0.85 (rank Miller-Madow MI)"]

    F4N --> F5["F5: Merge\nf5_cross_su (num x cat SU <= 0.85)\nf5_regime_synergy (chi2 0.99 · top 30/branch)"]
    F4C --> F5
    F5 --> F6["F6: JMI Selector (f6_jmi)\nMiller-Madow JMI <= max_features (50)\nValidate #2: n_out >= min_features (20)"]
```

---

## 2. Chính Sách Từng Giai Đoạn (`F0 -> F6`)

### 2.1. `F0` — `TypeRouter` (`base/router.py`)
Đưa cột vào nhánh **`categorical`** nếu:
1. Nằm trong `bool_columns_cast` hoặc `string_columns_encoded` từ `IngestionReport`, **HOẶC**
2. Trên `Train`, có ít nhất 1 giá trị hữu hạn, mọi giá trị hữu hạn đều là số nguyên chính xác (`v == round(v)`), và số giá trị duy nhất `<= cat_max_unique` (mặc định `32`).

Các cột còn lại (gồm cột toàn `NaN` không phải bool/string) đi vào nhánh **`numeric`**.

### 2.2. Nền Tảng Lý Thuyết Thông Tin Công Bằng (`base/_binning.py`)
- **`numeric`:** Rời rạc hóa `quantile_bin_codes_with_missing` giữ `NaN` ở một bin `MISSING` riêng thay vì điền median.
- **`categorical`:** Dùng trực tiếp mã `0..K-1` + bin `MISSING` cho `NaN`; khi $K > \text{max\_bins}$ (`cat_max_bins = 32` ở F4/F5, `jmi_cat_max_bins = 16` ở F6) chỉ nhóm phần đuôi ít gặp vào `OTHER` **trong lúc chấm điểm** (giữ nguyên giá trị thật cho GBDT).
- **Miller-Madow MI:** $I_{\text{MM}}(A; Y) = \max\left(0,\; I_{\text{plugin}}(A; Y) - \frac{(B_{\text{eff}} - 1)(C_{\text{eff}} - 1)}{2 N}\right)$ khử thiên lệch số mức.
- **Symmetric Uncertainty:** $\text{SU}(A, B) = \text{clip}\!\left(\frac{2 I_{\text{plugin}}(A; B)}{H(A) + H(B)},\; 0,\; 1\right)$.

### 2.3. Nhánh `numeric` (`numeric/`)
- **`F1_num` (`numeric/triage.py`):** Loại theo chuỗi con `exclude_patterns`, loại cột toàn `NaN` hoặc `nan_ratio > num_max_nan_ratio` (`0.60`). Tùy chọn `winsorize_quantiles` fit cận `(lo, hi)` trên `Train`, bảo toàn `NaN` và biên dịch thành node `Clip` trong ONNX. Không sinh cột `is_nan_*`.
- **`F2_num` (`numeric/quality.py`):** Gom kiểm tra phương sai suy biến (`n_unique >= 2`, `top_freq_ratio <= 0.995`, `|CV| >= 1e-6`, tùy chọn `min_unique_ratio` / `max_peak_var_ratio`) và tính dừng (cổng AND `lag1_autocorr > 0.995 & temporal_drift > 1.5`, cùng các cổng opt-in `max_adjacent_equal_ratio`, `max_unconditional_drift`, `max_block_std_ratio`, `max_temporal_eta2`).
- **`F3_num` (`numeric/icir.py`):** Tính Rolling Rank IC không chồng lấn đa kỳ hạn (`rolling_window = 63`). Yêu cầu `|ICIR(target_horizon)| > icir_min` (`0.30`), đồng nhất dấu qua các kỳ hạn, vượt **Benjamini-Hochberg FDR** (`fdr_alpha <= 0.05` từ t-test 1 mẫu), suy giảm đơn điệu `|ICIR|` với $h \ge h_{\text{target}}$ (dung sai `0.05`), và (opt-in) `min_ic_sign_consistency`.
- **`F4_num` (`numeric/redundancy.py`):** Thực thi 3 bước liên tiếp (tái sử dụng `|ICIR|`, `|Rank IC|` từ F3):
  1. `f4_num_spearman`: khử đa cộng tuyến đơn điệu tham lam (`|rho| > 0.90`).
  2. `f4_num_dcor`: khử đa cộng tuyến phi tuyến bằng Fast AVL Distance Correlation (`dCor > 0.85`).
  3. `f4_num_cluster`: phân cụm phân cấp `d = 1 - |Pearson(RollingIC)|` (`average linkage`, ngưỡng `0.30`), giữ **top `max(1, ceil(cluster_keep_ratio * m))`** (mặc định `50%`) mỗi cụm theo `(-MI_MM, -|ICIR|, j)`.

### 2.4. Nhánh `categorical` (`categorical/`)
- **`F1_cat` (`categorical/triage.py`):** Loại theo `exclude_patterns`, loại cột toàn khuyết hoặc `nan_ratio > cat_max_nan_ratio` (`0.9999`, bảo toàn các cờ sự kiện thưa `{1, NaN}`). Chuẩn hóa `-0.0 -> +0.0`, ánh xạ giá trị quan sát trên `Train` $\to$ `0..K-1`, giữ `NaN`, chuyển unseen category $\to$ `NaN` (`RULE-1`), và loại cột có `< 2` trạng thái hiệu dụng.
- **`F2_cat` & `F3_cat`:** Bỏ qua có chủ đích (phương sai liên tục, tính dừng AR(1) và Rank IC vô nghĩa với biến rời rạc).
- **`F4_cat_dedup` (`categorical/dedup.py`):** Xếp hạng theo `Miller-Madow MI` giảm dần và khử trùng lặp tham lam bằng `SU > cat_su_threshold` (`0.85`).

### 2.5. Hợp Nhất & Chốt Tập (`merged/`)
- **`f5_cross_su` (`merged/merge_synergy.py`):** Ghép `[X_num | X_cat]`, xếp hạng theo `MI_MM`, chỉ kiểm tra `SU > cross_su_threshold` (`0.85`) giữa các cặp **khác nhánh** (`num x cat`). Pass-through nếu chỉ còn 1 nhánh.
- **`f5_regime_synergy` (`merged/merge_synergy.py`):** Phân chế độ nhân quả `Bull/Bear/Sideways` từ `ret_h1[:t]` (dịch 1 nến, `window = rolling_window`, `band = 0.5`). Giữ đặc trưng nếu:
  - Đạt cổng **Regime Causal Survival**: ít nhất `min(min_surviving_regimes, n_valid_regimes)` chế độ (mặc định `1`) có `MI_corr` (đã trừ $\chi^2_{0.99}/(2n_r)$) `> mi_floor` (`0.0`), **HOẶC**
  - Thuộc cặp **Synergy** (`gain` sau trừ $\chi^2_{0.99}/(2N)$ `> synergy_delta = 0.01`) trên pool cân bằng gồm top `synergy_top_k_per_branch` (`30`) cột từ mỗi nhánh.
- **`f6_jmi` (`merged/jmi.py`):** Chọn tham lam tối đa `min(p, max_features)` (mặc định `50`) bằng **Miller-Madow JMI** $J(f) = \sum_{s \in S} I_{\text{MM}}(f, s; Y)$ trên `y != -1` (`num_bins = 10`, `jmi_cat_max_bins = 16`).

---

## 3. Báo Cáo Phễu Lọc & Kiểm Định `min_features`

- `02_features/01_funnel_report.json` luôn ghi đủ **14** đối tượng `FilterReport` theo thứ tự cố định:
  `f0_router` $\to$ `f1_num` $\to$ `f2_num` $\to$ `f3_num` $\to$ `f4_num_spearman` $\to$ `f4_num_dcor` $\to$ `f4_num_cluster` $\to$ `f1_cat` $\to$ `f2_cat` $\to$ `f3_cat` $\to$ `f4_cat_dedup` $\to$ `f5_cross_su` $\to$ `f5_regime_synergy` $\to$ `f6_jmi`.
- `02_features/02_selected_features.json` ghi 3 khóa: `selected_features`, `numeric_features`, và `categorical_features`.
- Pipeline kiểm định ngưỡng `min_features` (mặc định `20`) đúng **2 lần** (ném `FeatureSelectionError` để dừng sớm):
  1. **Lần 1 (`stages/data.py` & đầu `FeatureFunnel.fit()`):** nếu `n_initial < min_features`.
  2. **Lần 2 (cuối `02_features`, sau khi lưu báo cáo):** nếu `len(selected_features_) < min_features`.

---

# System Architecture & Technical Specifications: Quant AutoML Pipeline

**System:** Quant AutoML Pipeline  
**Version:** `v1.0.0-PROD-SPEC`  
**Status:** Approved & Implemented (Phases 1–5 + Modular Predict-to-Order Execution + Dual-Tier Realistic Backtest)  
**Standalone Diagrams:**
- 🌐 **Interactive HTML Diagram (Editorial Design):** [`docs/diagrams/architecture.html`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/diagrams/architecture.html)
- 📐 **Vector SVG Diagram:** [`docs/diagrams/architecture.svg`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/diagrams/architecture.svg)

---

## 1. System Overview & Core Philosophy

Quant AutoML Pipeline là hệ thống tự động hóa xây dựng mô hình dự báo alpha phục vụ giao dịch định lượng (Quantitative Trading). Kiến trúc hệ thống tuân thủ 4 nguyên tắc cốt lõi:

1. **Zero Look-ahead Leakage:** Cô lập tuyệt đối dữ liệu tương lai trước khi thực hiện bất kỳ phép tính toán nào. `fit()` chỉ được gọi trên tập Train.
2. **Metric Consistency & Mathematical Soundness:** Nhất quán tối ưu hóa theo Rank IC (Spearman), bảo toàn tính khả vi liên tục $C^2$ trong tối ưu hóa phi tuyến SLSQP và bảo toàn 100% thứ hạng (Rank Invariance) trong hiệu chuẩn xác suất Temperature Scaling.
3. **Earn Its Place & Anti-Overfitting:** Tích hợp kiểm soát đa giả thuyết FDR (Benjamini-Hochberg $\le 0.05$), phạt độ phức tạp mô hình, và áp dụng quy tắc Hurdle Rule $+5\%$ IC Sharpe cho mô hình Ensemble.
4. **Decoupled Low-Latency Inference:** Đóng gói độc lập sang chuẩn ONNX Model Bundle. File suy luận `predictor.py` không phụ thuộc vào framework huấn luyện nặng, đạt độ trễ suy luận $< 5.0\text{ ms/row}$.

---

## 2. End-to-End Pipeline Architecture Diagram

```mermaid
flowchart TD
    subgraph DataStage["Giai đoạn 1: Data Ingestion & Adaptive Temporal Split"]
        RawData["Raw Parquet / CSV\n(features & labels)"] --> Ingest["Ingestion & Timestamp Sync\n(UTC ISO-8601, float32, No Shuffle)"]
        Ingest --> SplitCheck{"Adaptive Check:\nN >= 10,000?"}
        SplitCheck -->|"Yes (N >= 10k)"| StaticSplit["Static 5-Way Split (Purging & Embargo)\nTrain 60% | Cal-A 10% | Cal-B 10% | Val 10% | OOS 10%"]
        SplitCheck -->|"No (N < 5k)"| OOFSplit["OOF-Assisted Split (Purging & Embargo)\nTrain 80% (OOF for Cal-A/B) | Val 10% | OOS 10%"]
    end

    subgraph FeatureStage["Giai đoạn 2: Dual-Branch Leakage-Free Feature Funnel (v1.9)"]
        StaticSplit -->|"Train only: fit()\nAll: transform()"| Funnel["7-Stage Dual-Branch Funnel (F0 -> F6)\nF0 TypeRouter -> Num (F1..F4) | Cat (F1, F4_dedup)\n-> F5 Cross-Branch SU / Regime / Synergy -> F6 Miller-Madow JMI"]
        OOFSplit -->|"Train only: fit()\nAll: transform()"| Funnel
    end

    subgraph ModelStage["Giai đoạn 3: Tournament & Tuning"]
        Funnel -->|"Train (5-fold WF)"| Tourn["30-Trial Budget Tournament\n(Modern GBDT Trio: LightGBM, CatBoost, XGBoost)"]
        Tourn --> DecEng{"Decision Engine:\nDiversity < 0.88\nGain >= 1.5%\nWF Cons >= 60%?"}
        DecEng -->|"Yes"| EnsemblePool["Candidate Ensemble Pool\n(K <= 3 models)"]
        DecEng -->|"No"| SingleBest["Single Best Model"]
        EnsemblePool --> FullOptuna["Deep Optuna Tuning\n(TPE Multivariate + Hyperband)"]
        SingleBest --> FullOptuna
    end

    subgraph OptimizationStage["Giai đoạn 4: Ensemble & Calibration"]
        FullOptuna -->|"Cal-B (or OOF)"| SLSQP["Smooth SLSQP Optimization (N=200 Bootstrap)\nObjective: Pearson on Rank-Transformed Data (C2)\nBounds [0.05, 0.60] + Shrinkage 1/K"]
        SLSQP -->|"Cal-A (or OOF)"| Calib["Temperature Scaling (T > 0)\n100% Rank Invariant, ECE < 0.05"]
    end

    subgraph PackagingStage["Giai đoạn 5–7: ONNX Packaging, Modular Execution & Dual-Tier Acceptance"]
        Calib --> Bundle["ONNX Model Bundle Packaging\n(preprocessor.onnx, model_*.onnx, meta, schema, predictor.py)"]
        Bundle --> PrecisionCheck{"Numerical Precision\n|y_py - y_onnx| < 1e-4?"}
        PrecisionCheck -->|"Pass"| ExecStage["Giai đoạn 6: Predict-to-Order Execution (tùy chọn)\nExecutionPipeline (stages/: EdgeEV -> EdgeCenter -> Policy -> Risk -> NoTradeBand)\nPolicySelector (Cal/Val) -> 02_policy_artifact.json + order_engine.py (RULE-2)"]
        PrecisionCheck -->|"Fail"| ErrorStop["Raise PrecisionValidationError"]
        ExecStage --> Tier1Test["Giai đoạn 7 — Tier 1: Fast Vectorized OOS Acceptance (NumPy)\n+ Friction Matrix (Fee + Slippage)\n+ Hysteresis Buffer / OrderPlan positions_override\n+ Downside IC & Latency (< 5ms) Gate"]
        Tier1Test -->|"accepted = True"| Tier2Test["Tier 2: Realistic Execution Simulation (tempusonebt)\n+ Next-Bar Open Fill (trade_on_close=False)\n+ Interactive HTML Chart + trades.csv"]
        Tier1Test -->|"accepted = False"| Report["Production Artifacts & Acceptance Report (backtest_report.json)"]
        Tier2Test --> Report
    end
```

---

## 3. Data Flow & Temporal Isolation Architecture

```mermaid
flowchart LR
    subgraph RawFeed["Raw Data Stream"]
        RF["Features & Targets (.parquet)"]
    end

    subgraph TemporalSplit["Adaptive Splitter (RULE-1)"]
        direction TB
        SP["Purging & Embargo (h bars)"]
        TR["Train (60%)"]
        CA["Cal-A (10%)"]
        CB["Cal-B (10%)"]
        VL["Val (10%)"]
        OS["OOS (10%)"]
        SP --> TR
        SP --> CA
        SP --> CB
        SP --> VL
        SP --> OS
    end

    subgraph ProcessingPipelines["Downstream Consumer Stages"]
        FF["Feature Funnel (fit on Train)"]
        GB["GBDT Trio & Optuna (Train/WF)"]
        OP["SLSQP Ensemble (Cal-B)"]
        CL["Temperature Calibrator (Cal-A)"]
        VD["Precision Validator (Val)"]
        BT["Friction Backtest (Blind OOS)"]
    end

    RF --> SP
    TR --> FF --> GB
    CB --> OP
    CA --> CL
    VL --> VD
    OS --> BT
```

---

## 4. Mathematical Formulations & Optimization Engines

### 4.1. Smooth SLSQP Objective ($C^2$ Differentiability)
Để loại bỏ bế tắc đạo hàm (Zero-Gradient trap) do hàm bậc thang của Spearman Rank IC, ma trận dự đoán được chuẩn hóa thứ hạng sang thang liên tục:
$$\tilde{Y}_i = \frac{\text{Rank}(\hat{Y}_i)}{N} \in [0, 1], \quad \tilde{Y}_{target} = \frac{\text{Rank}(Y_{true})}{N} \in [0, 1]$$
Tổ hợp dự đoán ensemble: $\hat{Y}_{ens}(w) = \sum_{i=1}^K w_i \tilde{Y}_i$.  
Hàm mục tiêu SLSQP được xây dựng qua hệ số tương quan Pearson khả vi liên tục cấp 2 ($C^2$):
$$\min_{w} \quad f(w) = - \frac{\text{Cov}(\hat{Y}_{ens}(w), \tilde{Y}_{target})}{\sigma_{\hat{Y}_{ens}(w)} \cdot \sigma_{\tilde{Y}_{target}}}$$
Thỏa mãn hệ ràng buộc:
$$\sum_{i=1}^K w_i = 1, \quad 0.05 \le w_i \le 0.60 \quad (\forall i \in [1, K])$$

### 4.2. Temperature Scaling & 100% Rank Invariance Contract
Hiệu chuẩn xác suất thực hiện trên tập `Cal-A` qua tham số nhiệt độ duy nhất $T > 0$:
$$\hat{P}_i = \sigma\left(\frac{z_i}{T}\right) = \frac{1}{1 + e^{-z_i / T}}$$
Do $g(z) = z/T$ và hàm sigmoid $\sigma(u)$ đồng biến nghiêm ngặt trên $\mathbb{R}$:
$$\forall a, b: \quad z_a > z_b \iff \sigma\left(\frac{z_a}{T}\right) > \sigma\left(\frac{z_b}{T}\right)$$
$\implies$ **Rank IC trước và sau khi hiệu chuẩn xác suất là đồng nhất $100\%$:**
$$\text{Rank IC}(\hat{P}, Y) \equiv \text{Rank IC}(z, Y)$$

### 4.3. Multi-Horizon Term Structure & FDR Control
Với $M$ features ứng viên, p-values kiểm định giả thuyết được sắp xếp tăng dần: $p_{(1)} \le p_{(2)} \le \dots \le p_{(M)}$.  
Ngưỡng phát hiện sai Benjamini-Hochberg tại mức ý nghĩa $\alpha = 0.05$:
$$k = \max \left\{ i : p_{(i)} \le \frac{i}{M} \alpha \right\}$$
Ràng buộc đơn điệu cấu trúc kỳ hạn (Term Structure Monotonicity):
$$\text{ICIR}(h=1) \ge \text{ICIR}(h=5) \ge \text{ICIR}(h=10) \ge \text{ICIR}(h=21) - \epsilon_{tolerance}$$

### 4.4. Friction Cost Matrix & Hysteresis Buffer (RULE-3)
Lợi nhuận ròng của danh mục sau ma sát thị trường:
$$R_{net, t} = R_{gross, t} - \text{Turnover}_t \times (\text{Fee}_{bps} + \text{Slippage}_{bps})$$
Trong đó $\text{Turnover}_t = \frac{1}{2} \sum_j |w_{j, t} - w_{j, t^-}|$.  
**Dải đệm trễ (Hysteresis Buffer):** Vị thế trong Top 20% chỉ bị loại nếu thứ hạng tụt xuống dưới phân vị $30\%$, giúp giảm $40-60\%$ phí giao dịch và trượt giá thực tế.

---

## 5. Technology Stack & Component Topology

| Layer / Component | Technology | Trách nhiệm kiến trúc |
| :--- | :--- | :--- |
| **Runtime & Language** | Python $\ge 3.12$ | Tối ưu hiệu năng CPU, type hints tĩnh 100%. |
| **Data Ingestion** | `polars`, `numpy` (`np.float32`) | Đọc parquet siêu tốc, đồng bộ UTC ISO-8601 không tạo bản sao. |
| **Feature Analytics** | `scipy.stats`, `scikit-learn` | Fast Distance Correlation, Benjamini-Hochberg FDR, Clustering. |
| **GBDT Trio Pool** | `lightgbm`, `catboost`, `xgboost` | Huấn luyện tabular quant, kích thước model nhỏ, tối ưu Rank IC. |
| **Hyperparameter Tuning** | `optuna` (TPE Multivariate) | Tối ưu hóa Bayesian đa biến kết hợp tỉa sớm Hyperband. |
| **Convex Optimizer** | `scipy.optimize` (SLSQP) | Tối ưu hóa lồi có ràng buộc hộp với hàm Pearson Rank $C^2$. |
| **Inference Packaging** | `onnx`, `onnxruntime` | Xuất Model Bundle siêu nhẹ, độc lập nền tảng, độ trễ $< 5.0\text{ ms}$. |
| **Execution Pipeline** | `numpy`, `pydantic` (`execution/pipeline.py`, `execution/stages/`) | Lắp ghép chuỗi `BaseExecutionStage` nhân quả (`ExecutionPipeline`, `EXECUTION_STAGE_REGISTRY`), chọn policy trên Cal/Val và xuất `order_engine.py` thuần stdlib + `numpy` (`RULE-2`). |
| **Testing & CI Gates** | `pytest`, `pytest-cov` | Kiểm thử TDD, bảo đảm không rò rỉ dữ liệu và sai số số học $< 10^{-4}$. |

---

## 6. Visual Diagrams Gallery

Để xem bản vẽ kiến trúc trực quan có thể tương tác hoặc chèn vào slide báo cáo:
- Mở [`docs/diagrams/architecture.html`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/diagrams/architecture.html) trên trình duyệt.
- Sử dụng file vector [`docs/diagrams/architecture.svg`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/diagrams/architecture.svg) cho tài liệu in ấn hoặc vector editor.

---

# Repository & Codebase Structure: Quant AutoML Pipeline

Tài liệu này cung cấp bản đồ cấu trúc tổng thể của repository `quantautoml`, phân chia các tầng kiến trúc (Architectural Layers), trách nhiệm từng module (Single Responsibility) và quy tắc phụ thuộc (Dependency Rules).

---

## 1. Cây Thư Mục Tổng Thể (Repository Layout)

```
quantautoml/
├── .gitignore
├── pyproject.toml                    # Cấu hình dự án, dependencies, build tool (Hatchling/Flit/UV)
├── README.md                         # Giới thiệu dự án, hướng dẫn cài đặt và sử dụng nhanh
├── docs/                             # Tài liệu kỹ thuật dự án
│   ├── STRUCTURE.md                  # Tài liệu này: Bản đồ cấu trúc thư mục & kiến trúc
│   ├── CONFIGURATION.md              # Cấu hình pipeline và tham số
│   ├── FEATURES.md                   # Danh mục và đặc tả các bộ lọc tính năng
│   ├── .ai/                          # Quy chuẩn dành cho AI Coding Agents
│   │   ├── AI_AGENT_GUIDELINE.md     # Hướng dẫn vai trò, tư duy và workflow của Agent
│   │   ├── GIT_CONVENTIONS.md        # Chuẩn commit, branching và vệ sinh git
│   │   └── RULES.md                  # Các quy tắc bất biến (Hard Gates) của dự án
│   ├── specs/                        # Đặc tả kỹ thuật bám sát mã nguồn theo 7 phase (01 -> 07)
│   ├── superpowers/                  # Thiết kế & kế hoạch triển khai theo từng đợt nâng cấp
│   ├── diagrams/                     # Sơ đồ kiến trúc (architecture.svg, predict-to-order.svg)
│   └── research/                     # Tài liệu nghiên cứu định lượng nội bộ
├── src/                              # Mã nguồn chính của thư viện
│   └── quantautoml/
│       ├── __init__.py               # Package root
│       ├── __main__.py               # Entry-point `python -m quantautoml`
│       ├── cli.py                    # CLI (`run`, `diagnose`, `execution`)
│       ├── pipeline.py               # run_pipeline(): điều phối 7 stage + PipelineResult + alias tên cũ
│       ├── artifacts.py              # Ghi artifact dùng chung (dump_json, save_segment, phase_record...)
│       ├── stages/                   # Một hàm công khai run_<pha>_stage cho mỗi pha (+ RunContext, helper ứng viên)
│       │   ├── context.py            # RunContext(cfg, out)
│       │   ├── candidates.py         # fit_oof_candidates, candidate_scores/probs, model_classes
│       │   ├── data.py               # Pha 01
│       │   ├── features.py           # Pha 02
│       │   ├── models.py             # Pha 03
│       │   ├── ensemble.py           # Pha 04 (prepare_calibration_inputs + run_ensemble_stage)
│       │   ├── packaging.py          # Pha 05
│       │   ├── execution.py          # Pha 06a (tùy chọn)
│       │   └── backtest.py           # Pha 07
│       ├── common/                   # Kiểu dữ liệu, cấu hình và ngoại lệ dùng chung
│       │   ├── __init__.py
│       │   ├── config.py             # Pydantic PipelineConfig (Data, Features, Models, Ensemble, Packaging, Execution, Backtest)
│       │   ├── exceptions.py         # Custom exceptions (DataLeakageError, PrecisionValidationError)
│       │   └── types.py              # Enums (TaskType, SplitMode), Pydantic Schemas, Dataclasses
│       ├── data/                     # Tầng nạp, đồng bộ và phân chia chuỗi thời gian
│       │   ├── __init__.py
│       │   ├── ingestion.py          # Đọc parquet/csv, đồng bộ UTC, bool/text->ordinal, ±Inf->NaN, float32
│       │   ├── task_inference.py     # Suy luận bài toán Binary/Multiclass/Unsupervised từ nhãn Y
│       │   └── splitter.py           # Adaptive Temporal Splitter (5-way static_ratios vs OOF) kèm Purging & Embargo
│       ├── metrics/                  # Tầng tính toán chỉ số định lượng & thống kê
│       │   ├── __init__.py
│       │   ├── ic.py                 # Rank IC (Spearman), ICIR, IC Sharpe, Rolling IC, Downside IC
│       │   ├── fdr.py                # Kiểm soát tỷ lệ phát hiện sai Benjamini-Hochberg (FDR)
│       │   ├── calibration.py        # Đánh giá sai số hiệu chuẩn xác suất (ECE - Expected Calibration Error)
│       │   └── classification.py     # OOS classification metrics (Accuracy, Macro/Weighted F1, AUC, ECE, class_multipliers)
│       ├── features/                 # Tầng phễu lọc đặc trưng hai nhánh v1.9 chống rò rỉ (F0 -> F6)
│       │   ├── __init__.py           # Public exports cho phễu hai nhánh
│       │   ├── funnel.py             # FeatureFunnel điều phối 14 report (F0 -> num F1..F4 | cat F1..F4 -> F5 -> F6) + validate min_features
│       │   ├── base/                 # Hợp đồng nền tảng, rời rạc hóa công bằng & F0 router
│       │   │   ├── __init__.py
│       │   │   ├── filter.py         # BaseFeatureFilter & FitContext (fit trên Train, transform trên all)
│       │   │   ├── _binning.py       # quantile_bin_codes_with_missing, categorical_bin_codes, Miller-Madow MI & SU
│       │   │   └── router.py         # F0: TypeRouter tách numeric vs categorical trên Train
│       │   ├── numeric/              # Nhánh đặc trưng số liên tục (F1_num -> F4_num)
│       │   │   ├── __init__.py
│       │   │   ├── triage.py         # F1_num: exclude_patterns, num_max_nan_ratio, optional winsorize Clip
│       │   │   ├── quality.py        # F2_num: degenerate variance & stationarity (unit-root AND + opt-in gates)
│       │   │   ├── icir.py           # F3_num: Rolling Rank IC, |ICIR|, BH-FDR & monotonic decay
│       │   │   └── redundancy.py     # F4_num: Spearman -> Fast AVL dCor -> IC-Behavior Cluster (top ceil 50%)
│       │   ├── categorical/          # Nhánh đặc trưng phân loại rời rạc (F1_cat, skip F2/F3, F4_cat_dedup)
│       │   │   ├── __init__.py
│       │   │   ├── triage.py         # F1_cat: exclude_patterns, cat_max_nan_ratio, remap Train -> 0..K-1 (unseen -> NaN)
│       │   │   └── dedup.py          # F4_cat_dedup: khử trùng lặp tham lam bằng SU (rank Miller-Madow MI)
│       │   └── merged/               # Hợp nhất hai nhánh & chọn chốt (F5 -> F6)
│       │       ├── __init__.py
│       │       ├── merge_synergy.py  # F5: CrossBranchSUFilter (num x cat) & RegimeSynergyFilter (chi2 0.99, top-k/branch)
│       │       └── jmi.py            # F6: JMIFeatureSelector (Miller-Madow JMI <= max_features)
│       ├── models/                   # Tầng đấu loại mô hình & tối ưu siêu tham số
│       │   ├── __init__.py
│       │   ├── candidates.py         # Modern GBDT Trio wrappers (LightGBM, CatBoost, XGBoost) hỗ trợ sample_weight
│       │   ├── factorized.py         # FactorizedGBDCandidate (multi-head Direction + Regime, binary K_z=2 guard)
│       │   ├── validation.py         # Purged Walk-Forward CV & fold sub-window IC Sharpe scoring
│       │   ├── tournament.py         # 30-trials budget tournament trên Walk-Forward CV
│       │   ├── decision_engine.py    # Quyết định Single vs Ensemble (Diversity, Greedy Pruning, Marginal Gain, WF)
│       │   └── tuner.py              # Full Optuna TPE Multivariate + HyperbandPruner
│       ├── ensemble/                 # Tầng tối ưu hóa trọng số lồi & hiệu chuẩn xác suất
│       │   ├── __init__.py
│       │   ├── slsqp.py              # Tối ưu lồi SLSQP trên Cal-A/Cal-B (Rank-Transformed Pearson C^2 objective)
│       │   ├── bootstrap.py          # Block Bootstrap SLSQP (N=200), Median weight, Shrinkage 1/K & OOB Hurdle
│       │   └── calibration.py        # Temperature Scaling (kèm ECE guard) & Prior-Power class decoder
│       ├── packaging/                # Tầng đóng gói phân phối chuẩn ONNX Model Bundle
│       │   ├── __init__.py
│       │   ├── bundle.py             # Xuất gói Model Bundle (.onnx đơn/đa đầu, meta, schema, predictor.py)
│       │   ├── preprocessor.py       # Dựng preprocessor.onnx v1.9 (Opset 17: IsInf -> Gather -> Clip -> CatRemap)
│       │   ├── converters.py         # Chuyển LightGBM/XGBoost/CatBoost sang ONNX (I/O thống nhất)
│       │   ├── predictor_loader.py   # Nạp predictor.py của bundle (dùng bởi exporter, execution & backtest)
│       │   ├── schema.py             # Sinh và kiểm tra features_schema.json (Data Contract)
│       │   ├── validator.py          # Kiểm tra sai số số học float32 (|y_py - y_onnx| < 10^-4)
│       │   └── templates/
│       │       └── predictor_template.py # Mã nguồn predictor.py siêu nhẹ thuần numpy/onnxruntime
│       ├── execution/                # Tầng chuyển dự báo thành lệnh giao dịch độc lập (Step 06: Predict-to-Order)
│       │   ├── __init__.py
│       │   ├── contracts.py          # ExecutionContext, OrderPlan, PolicyArtifact, ExecutionMetricsSummary
│       │   ├── edge.py               # ExpectedReturnEdge (moment bậc 1 & 2, diffusion session scaling)
│       │   ├── policies.py           # Các chính sách vị thế (Deadzone, NeutralCross, RiskAdjustedEVPolicy...)
│       │   ├── risk.py               # Quản trị rủi ro vị thế (vol targeting, EOD flat, leverage/caps)
│       │   ├── turnover.py           # Rebalance deadband & cost-aware turnover governor
│       │   ├── stages/               # Kiến trúc stage lắp ghép nhân quả (BaseExecutionStage + Registry)
│       │   │   ├── __init__.py       # Export hợp đồng stage, built-in stages, MetaLabelGateStage và registry
│       │   │   ├── base.py           # BarInput, ExecutionState (signals), StageFitContext, StageSpec, BaseExecutionStage
│       │   │   ├── builtin.py        # 7 stage chuẩn (EdgeEV, EdgeCenter, Policy, VolTarget, EntropyGate, SessionFlat, NoTradeBand)
│       │   │   ├── meta_label.py     # Module 1: MetaLabelGateStage (L2-Logistic thuần numpy)
│       │   │   ├── tree_kelly.py     # Module 2: BoostedTreeKellyStage (Shallow Boosted Trees + Fractional Kelly thuần numpy)
│       │   │   └── registry.py       # EXECUTION_STAGE_REGISTRY, register_execution_stage(), build_stage_from_spec()
│       │   ├── pipeline.py           # ExecutionPipeline & StreamingExecutionPipeline (fit chống leakage, Batch == Streaming)
│       │   ├── engine.py             # ComposedOrderEngine (ủy quyền cho ExecutionPipeline) & StreamingOrderEngine
│       │   ├── evolutionary.py       # Module 3: NSGA2PolicyOptimizer (tiến hóa đa mục tiêu Pareto thuần numpy trên Cal)
│       │   ├── selector.py           # PolicySelector (1-of-3 module: meta_label | boosted_tree_kelly | nsga2 + Val hurdle)
│       │   ├── exporter.py           # Xuất order_engine.py độc lập thuần numpy & build_engine_from_artifact()
│       │   ├── runner.py             # ExecutionRunner nạp pre-refit OOS cal cache chống refit leakage
│       │   └── templates/
│       │       └── order_engine_template.py # Mã nguồn order_engine.py độc lập thuần numpy
│       └── backtest/                 # Tầng nghiệm thu chiến lược mù độc lập trên tập OOS (Step 07)
│           ├── __init__.py
│           ├── friction.py           # Mô hình hóa ma trận chi phí (Taker Fee + Slippage) & Turnover
│           ├── buffer.py             # Dải đệm trễ Hysteresis Buffer Bands (Causal EMA + min_hold_bars + EOD flat)
│           ├── evaluator.py          # Tính toán Net Sharpe, Daily Sharpe, DSR, MDD, OOS IC và Downside IC
│           ├── runner.py             # Kịch bản chạy backtest Tier 1 & điều phối Tier 2 trên tập OOS
│           ├── strategy.py           # Chiến lược khớp lệnh thực tế Open[t+1] tích hợp tempusonebt
│           ├── realworld_runner.py   # Tier 2 Real-World Backtest Runner (HTML, returns_curve.png, trades.csv)
│           ├── diagnostics.py        # Chẩn đoán read-only đa segment/regime (close vs next_open)
│           ├── monte_carlo.py        # Kiểm định Monte Carlo OOS (Block Bootstrap, Execution Perturbation, Permutation Null Test)
│           └── walkforward.py        # Nghiệm thu đa cửa sổ Walk-Forward OOS có Purging & Embargo
├── tests/                            # Bộ kiểm thử tự động (Pytest)
│   ├── conftest.py                   # Pytest fixtures tạo dữ liệu tài chính giả lập
│   ├── unit/                         # Unit tests cho từng module riêng lẻ
│   └── integration/                  # Integration tests (Zero Leakage, End-to-End, Friction Backtest)
├── datasets/                         # Thư mục chứa dữ liệu mẫu local (được .gitignore bảo vệ)
└── config.toml                       # File cấu hình mặc định chuẩn cho toàn bộ pipeline
```

---

## 2. Các Tầng Kiến Trúc & Luồng Dữ Liệu (Layer Architecture)

Hệ thống được thiết kế theo mô hình luồng đơn hướng (Unidirectional Data Flow), đi qua 7 tầng chính:

```mermaid
flowchart TD
    L1["1. Data Ingestion & Adaptive Splitting Layer\n(src/quantautoml/data/)"] --> L2["2. Feature Engineering & Filtering Layer\n(src/quantautoml/features/)"]
    L2 --> L3["3. Model Tournament & Optuna Tuning Layer\n(src/quantautoml/models/)"]
    L3 --> L4["4. Convex Ensemble & Calibration Layer\n(src/quantautoml/ensemble/)"]
    L4 --> L5["5. ONNX Bundle Packaging Layer\n(src/quantautoml/packaging/)"]
    L5 --> L6["6. Predict-to-Order Execution Layer\n(src/quantautoml/execution/)"]
    L6 --> L7["7. Friction-Aware OOS Backtesting Layer\n(src/quantautoml/backtest/)"]

    L0["Common Foundation & Types Layer\n(src/quantautoml/common/, src/quantautoml/metrics/)"] -.->|Shared across layers| L1
    L0 -.->|Shared across layers| L2
    L0 -.->|Shared across layers| L3
    L0 -.->|Shared across layers| L4
    L0 -.->|Shared across layers| L5
    L0 -.->|Shared across layers| L6
    L0 -.->|Shared across layers| L7
```

---

## 3. Ma Trận Phân Định Trách Nhiệm Module (Responsibility Matrix)

| Module / Package | Trách Nhiệm Duy Nhất (Single Responsibility) | Các Ký Hiệu Xuất Bản (Exported Symbols) | Phụ Thuộc Hợp Lệ (Allowed Dependencies) |
| :--- | :--- | :--- | :--- |
| `common` | Định nghĩa các kiểu dữ liệu lõi, schemas, enums và custom exceptions. | `TaskType`, `SplitMode`, `SplitResult`, `QuantAutoMLError`, `DataLeakageError` | Thư viện chuẩn, `pydantic` |
| `metrics` | Cung cấp các hàm toán học đo lường hiệu năng định lượng, kiểm định giả thuyết, đo sai số calibration và chỉ số phân lớp OOS. | `calc_rank_ic()`, `calc_ic_sharpe()`, `apply_fdr_correction()`, `calc_ece()`, `calc_classification_metrics()` | `numpy`, `scipy.stats`, `scikit-learn` |
| `data` | Đọc dữ liệu, đồng bộ hóa chuỗi thời gian, suy luận bài toán và chia dữ liệu chống rò rỉ. | `DataIngestion`, `infer_task_type()`, `AdaptiveTimeSeriesSplitter` | `polars`, `pandas`, `numpy`, `common` |
| `features` | Triển khai phễu lọc đặc trưng hai nhánh v1.9 (`F0 -> num F1..F4 \| cat F1..F4 -> F5 -> F6`), chỉ `fit()` trên Train và `transform()` trên các tập còn lại. | `BaseFeatureFilter`, `TypeRouter`, `FeatureFunnel`, `Numeric*Filter`, `Categorical*Filter`, `CrossBranchSUFilter`, `RegimeSynergyFilter`, `JMIFeatureSelector` | `numpy`, `scipy`, `dcor`, `common`, `metrics` |
| `models` | Quản lý pool mô hình GBDT Trio (và `FactorizedGBDCandidate`), tổ chức đấu loại 30 trials và tối ưu siêu tham số bằng Optuna. | `GBDTTrioPool`, `FactorizedGBDCandidate`, `ModelTournament`, `EnsembleDecisionEngine`, `DeepOptunaTuner` | `lightgbm`, `catboost`, `xgboost`, `optuna`, `common`, `metrics` |
| `ensemble` | Tối ưu hóa trọng số lồi SLSQP khả vi $C^2$, hiệu chuẩn xác suất Temperature Scaling (kèm ECE guard) và prior-power class decoding. | `SmoothSLSQPOptimizer`, `BootstrapShrinkageEnsemble`, `TemperatureCalibrator` | `scipy.optimize`, `numpy`, `common`, `metrics` |
| `packaging` | Xuất toàn bộ mô hình (đơn/đa đầu factorized) và tiền xử lý thành ONNX Model Bundle độc lập, kiểm tra sai số số học $< 10^{-4}$. | `ONNXBundleExporter`, `validate_numerical_precision()`, `FeatureSchemaContract` | `onnx`, `onnxruntime`, `common` |
| `execution` | Chuyển xác suất dự báo thành kế hoạch tỷ trọng vị thế (Predict-to-Order) qua `ExecutionPipeline` dạng stage lắp ghép nhân quả, chọn policy trên Cal/Val chống refit leakage và xuất `order_engine.py` độc lập. | `ExecutionPipeline`, `StreamingExecutionPipeline`, `BaseExecutionStage`, `EXECUTION_STAGE_REGISTRY`, `register_execution_stage()`, `ComposedOrderEngine`, `ExpectedReturnEdge`, `PolicySelector`, `export_order_engine()` | `numpy`, `common`, `packaging` |
| `backtest` | Mô phỏng danh mục thực tế có tính phí giao dịch, trượt giá và dải đệm trễ (Tier 1 & Tier 2 `tempusonebt`) để nghiệm thu độc lập trên OOS. | `FrictionCostModel`, `HysteresisBuffer`, `evaluate_oos_performance()`, `OOSBacktestRunner`, `RealWorldBacktestRunner` | `numpy`, `pandas`, `tempusonebt`, `common`, `metrics`, `packaging` |

---

## 4. Quy Tắc Ranh Giới & Phụ Thuộc (Boundaries & Coupling Rules)

1. **Ranh giới phụ thuộc một chiều (No Cyclic Dependencies):**
   - Tầng `common` và `metrics` là nền móng, không được phép import bất kỳ module nào thuộc các tầng bên trên (`data`, `features`, `models`, `ensemble`, `packaging`, `execution`, `backtest`).
   - Các package tầng không được import `quantautoml.stages` hay `quantautoml.pipeline`; chỉ `pipeline.py` và `stages/` được phép ghép các tầng lại (xem `docs/EXTENDING.md`).
   - Tầng `packaging`, `execution` và `backtest` là các tầng cuối, chỉ sử dụng artifacts và interface của các tầng trước.
2. **Quy tắc cô lập Engine suy luận & khớp lệnh (Inference & Execution Decoupling):**
   - File template `src/quantautoml/packaging/templates/predictor_template.py` (xuất thành `predictor.py`) chỉ phụ thuộc vào `numpy` và `onnxruntime`; file `src/quantautoml/execution/templates/order_engine_template.py` (xuất thành `order_engine.py`) chỉ phụ thuộc thuần `numpy`. Cả hai **hoàn toàn độc lập** với thư viện `quantautoml` để có thể triển khai trực tiếp trên production service.
3. **Quy tắc bất biến rò rỉ dữ liệu:**
   - Mọi phương thức `fit()` trong `src/quantautoml/features/` và `src/quantautoml/models/` chỉ được nhận dữ liệu của tập `Train`. Bất kỳ hành vi truyền dữ liệu của `Val`, `Cal`, hoặc `OOS` vào `fit()` đều là lỗi kiến trúc nghiêm trọng.
