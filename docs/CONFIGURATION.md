# Configuration (`config.toml`)

Pipeline được cấu hình bằng file TOML, được kiểm tra hợp lệ chặt chẽ bằng Pydantic v2 (`quantautoml.common.config.PipelineConfig`, `load_config(path)`). Mọi khóa lạ (extra fields) hoặc sai kiểu dữ liệu đều bị từ chối ngay khi nạp.

---

## Tổng Hợp Toàn Bộ Tham Số Thời Gian & Cửa Sổ Nến (Time & Horizon Parameters)

Tất cả các tham số thời gian trong `config.toml` đều được tính theo đơn vị **số lượng cây nến (bars/candles)**. Bảng dưới đây tổng hợp ý nghĩa của từng tham số và quy đổi tương đương trên **khung nến 5 phút** (giả định ~51 nến/ngày giao dịch như VN30F1M hoặc 288 nến/ngày với thị trường 24/7):

| Tham số trong `config.toml` | Mặc định | Đơn vị | Quy đổi trên nến 5 phút (VN30 ~51 nến/ngày) | Ý nghĩa & Vai trò trong Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| `split.horizon_h` | `21` | Nến (bars) | ~105 phút (~2 giờ giao dịch) | **Khoảng đệm Purging & Embargo:** Số cây nến bị cắt bỏ tại ranh giới giữa các tập (`Train`, `Cal-A`, `Cal-B`, `Val`, `OOS`) và giữa các fold Walk-Forward để triệt tiêu rò rỉ nhãn tương lai. **Bắt buộc $\ge$ kỳ hạn lớn nhất trong `ic_horizons` và $\ge$ số NaN ở cuối của mọi cột nhãn.** |
| `features.ic_horizons` | `{1, 5, 10, 21}` | Nến $\to$ Cột | 5 phút, 25 phút, 50 phút, 105 phút | **Cấu trúc kỳ hạn đa chiều (Term Structure):** Ánh xạ từ độ trễ $h$ nến sang cột lợi suất tương lai `fwd_ret_h = Close[t+h]/Close[t] - 1`. Dùng ở tầng F3+7 để kiểm tra tính đơn điệu suy giảm của tín hiệu theo thời gian. |
| `features.target_horizon` | `5` | Nến (bars) | 25 phút (5 nến 5 phút) | **Kỳ hạn mục tiêu chính ($h_{\text{target}}$):** Kỳ hạn chuẩn (phải thuộc khóa của `ic_horizons`) dùng để tính `ICIR`, kiểm định `Benjamini-Hochberg FDR` (F3+7), so sánh loại đa cộng tuyến `dCor` (F4) và gom cụm hành vi IC (F5). |
| `features.rolling_window` | `63` | Nến (bars) | ~315 phút (~1.2 phiên giao dịch) | **Cửa sổ trượt tính đặc trưng (Feature Rolling Window):** Độ dài cửa sổ cuộn để tính: (1) Peak Rolling Variance ở tầng F2; (2) Chuỗi Rolling Spearman IC & ICIR ở tầng F3+7 và F5; (3) Phân vùng 3 pha thị trường Bull/Bear/Sideways ($\pm 0.5\sigma$) ở tầng F6. |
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

## Phase 2 — 8-Stage Leakage-Free Feature Funnel (`[features]`)

```toml
[features]
mode = "funnel_stat"            # "funnel_stat" (mặc định) | "funnel_gbdt" (kèm F4 GBDT Mix) | "dual_gbdt" (tách nhánh Regime & Direction)
ic_horizons = { 1 = "fwd_ret_1", 5 = "fwd_ret_5", 10 = "fwd_ret_10", 21 = "fwd_ret_21" }
target_horizon = 5
price_col = "Close"
icir_min = 0.30
fdr_alpha = 0.05
rolling_window = 63
dcor_threshold = 0.85
cluster_distance = 0.30
max_nan_ratio = 0.60
min_unique_ratio = 0.0
max_top_freq_ratio = 0.995
min_cv = 1e-6
# max_peak_var_ratio = 5.0               # tùy chọn (mặc định None = tắt)
# max_block_std_ratio = 3.5              # tùy chọn (mặc định None = tắt; chặn drift phương sai giữa các block)
# winsorize_quantiles = [0.005, 0.995]   # tùy chọn (mặc định None = tắt; xuất node Clip vào preprocessor.onnx)
# exclude_patterns = []                  # tùy chọn: glob pattern tên cột (fnmatch) loại trừ ngay ở F1
max_features = 30
monotonic_tolerance = 0.05
mi_floor = 0.0
synergy_delta = 0.01
regime_max_features = 20
regime_mi_ir_min = 0.5
# regime_f3_top_k = 60                   # tùy chọn (mặc định None = không giới hạn)

# F4: Mix top-K feature importance từ 3 mô hình GBDT (chạy trước F5 collinearity -> F8 JMI; dùng chung trong dual_gbdt)
gbdt_mix_models = ["xgboost", "catboost", "lightgbm"]
gbdt_mix_top_k_per_model = 100
gbdt_mix_strategy = "union"     # "union" | "rrf" | "vote"
gbdt_mix_min_votes = 2
# gbdt_mix_max_features = 50    # tùy chọn (mặc định None = giữ toàn bộ sau union/vote)
gbdt_mix_n_folds = 1            # >1 để lấy trung bình importance qua nhiều block thời gian
gbdt_mix_n_estimators = 150
gbdt_mix_max_depth = 5
gbdt_mix_device = "cpu"
gbdt_mix_random_state = 42

# Dual-head GBDT feature selection (áp dụng khi mode = "dual_gbdt")
dual_regime_max_features = 25
dual_direction_max_features = 25
dual_direction_use_f3 = false
dual_regime_balance_power = 0.5
dual_direction_tier_power = 1.0
dual_direction_balance_prior = true
```

| Khóa | Mặc định | Ràng buộc | Tầng lọc | Ý nghĩa chi tiết |
| :--- | :--- | :--- | :--- | :--- |
| `features.mode` | `"funnel_stat"` | `"funnel_stat"`, `"funnel_gbdt"`, `"dual_gbdt"` | **Funnel** | Chọn chế độ phễu lọc: `"funnel_stat"` (8 tầng thuần thống kê), `"funnel_gbdt"` (8 tầng kèm F4 GBDT Mix), hoặc `"dual_gbdt"` (`F1 -> F2 -> f3_dual_gbdt`: tách song song nhánh Regime & Direction bằng GBDT Mix + RRF-dCor, xuất hợp có thứ tự kèm `regime_feature_indices_` / `direction_feature_indices_`). |
| `features.ic_horizons` | `{}` | Bắt buộc (trừ `dual_gbdt` khi `dual_direction_use_f3 = false`) | **F3** | Từ điển ánh xạ kỳ hạn (số nến $h$) sang tên cột lợi suất tương lai. Nếu cột chưa có trong `labels_aux`, `DataIngestion` tự động tính `fwd_ret_h = Close[t+h]/Close[t] - 1` từ cột `price_col`. |
| `features.target_horizon` | `None` | Thuộc `ic_horizons` (nếu có) | **F3–F5** | Kỳ hạn mục tiêu chính ($h_{\text{target}}$) để chấm điểm IC và ICIR. |
| `features.price_col` | `"Close"` | Tên cột trong `X` | Ingestion | Tên cột giá đóng cửa trong file features dùng để tự suy `fwd_ret_*`. |
| `features.max_nan_ratio` | `0.60` | `(0.0, 1.0]` | **F1 (Triage)** | Loại bỏ ngay các cột có tỷ lệ giá trị thiếu (`NaN`/`Inf`) vượt quá 60% trên tập Train. |
| `features.min_unique_ratio` | `0.0` | `[0.0, 1.0]` | **F2a (Variance)** | Tỷ lệ giá trị duy nhất tối thiểu $n_{\text{unique}} / N_{\text{train}}$ (tùy chọn opt-in; mặc định `0.0` để tránh loại nhầm biến rời rạc/chu kỳ khi $N$ lớn). |
| `features.max_top_freq_ratio` | `0.995` | `(0.0, 1.0]` | **F2a (Variance)** | Tỷ lệ xuất hiện tối đa của giá trị phổ biến nhất (bất biến theo cỡ mẫu $N$); loại các cột gần như hằng số ($\ge 99.5\%$ một giá trị). |
| `features.min_cv` | `1e-6` | `>= 0.0` | **F2a (Variance)** | Hệ số biến thiên tối thiểu $|\sigma / \mu|$; loại bỏ các cột gần như hằng số. |
| `features.max_peak_var_ratio` | `None` | `> 0.0` hoặc `None` | **F2a (Variance)** | Tùy chọn: tỷ số tối đa giữa phân vị 90 của phương sai trượt (`rolling_window`) và phương sai toàn tập Train (mặc định tắt). |
| `features.max_adjacent_equal_ratio` | `None` | `(0.0, 1.0)` hoặc `None` | **F2 (Stationarity)** | Tùy chọn: loại biến bậc thang / biến lịch (tỷ lệ cặp nến liền kề hữu hạn có $\|x_t - x_{t-1}\| \le 10^{-12}$ vượt ngưỡng, vd. `0.85`). |
| `features.max_unconditional_drift` | `None` | `> 0.0` hoặc `None` | **F2 (Stationarity)** | Tùy chọn: kiểm tra `temporal_drift` độc lập không cần `AND lag1_autocorr > max_lag1_autocorr` (vd. `1.20`). |
| `features.max_temporal_eta2` | `None` | `(0.0, 1.0)` hoặc `None` | **F2 (Stationarity)** | Tùy chọn: loại biến time-proxy toàn cục có ANOVA $\eta^2$ (phương sai giải thích bởi `temporal_eta2_blocks` khối thời gian) vượt ngưỡng. |
| `features.temporal_eta2_blocks` | `8` | `>= 2` | **F2, dual_gbdt** | Số khối thời gian liên tiếp trên Train dùng tính ANOVA $\eta^2$. |
| `features.min_ic_sign_consistency` | `None` | `(0.0, 1.0]` hoặc `None` | **F3 (IC Stability)** | Tùy chọn: tỷ lệ tối thiểu các khối thời gian (`stationarity_blocks`) trong Train có trung bình Rolling IC tại `target_horizon` cùng dấu với toàn Train (vd. `0.75`). |
| `features.rolling_window` | `63` | `>= 2` | **F2a, F3, F5, F6** | Kích thước cửa sổ cuộn (nến) để tính Rolling Variance, Rolling Rank IC và phân loại Regime. |
| `features.icir_min` | `0.30` | float | **F3 (IC Stability)** | Ngưỡng $|\text{ICIR}(h_{\text{target}})|$ tối thiểu để đặc trưng được giữ lại. |
| `features.fdr_alpha` | `0.05` | `(0.0, 0.05]` | **F3 (FDR Gate)** | Mức ý nghĩa kiểm soát tỷ lệ phát hiện sai Benjamini-Hochberg (tối đa 5%). |
| `features.monotonic_tolerance` | `0.05` | `>= 0.0` | **F3 (Term Struct)** | Dung sai cho phép khi kiểm tra tính đơn điệu suy giảm $|\text{ICIR}(h_i)| \ge |\text{ICIR}(h_{i+1})| - \epsilon$ qua các kỳ hạn $\{1, 5, 10, 21\}$. |
| `features.dcor_threshold` | `0.85` | `(0.0, 1.0]` | **F5 (Collinearity)** | Ngưỡng Fast Distance Correlation tối đa giữa 2 đặc trưng; nếu $\text{dCor} > \text{dcor\_threshold}$, loại đặc trưng có $|\text{Rank IC}|$ thấp hơn. |
| `features.cluster_distance` | `0.30` | `(0.0, 1.0)` | **F6 (Clustering)** | Ngưỡng khoảng cách gom cụm phân cấp $d = 1 - |\text{corr}(\text{Rolling IC}_i, \text{Rolling IC}_j)|$; mỗi cụm chỉ giữ 1 đại diện có Mutual Information (MI) cao nhất. |
| `features.mi_floor` | `0.0` | `>= 0.0` | **F7 (Regime MI)** | Ngưỡng MI hiệu chỉnh chi-square tối thiểu trong ít nhất một trạng thái thị trường (Bull / Bear / Sideways). |
| `features.synergy_delta` | `0.01` | `>= 0.0` | **F7 (Synergy)** | Mức tăng tương tác thông tin tối thiểu $I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)$ (sau hiệu chỉnh bias) để bảo vệ cặp đặc trưng hiệp đồng. |
| `features.max_features` | `30` | `>= 1` | **F8 (JMI Selector)** | Số lượng đặc trưng tối đa được chọn ở tầng chốt cuối `f8_jmi` bằng thuật toán Joint Mutual Information. |
| `features.regime_max_features` | `20` | `>= 0` | **F3, F8 (Barrier-Regime)** | Số lượng đặc trưng phi hướng (barrier-regime) tối đa được giữ ở tầng `f8_jmi` (`0` để tắt nhánh barrier-regime). |
| `features.regime_mi_ir_min` | `0.5` | `>= 0.0` | **F3 (Barrier-Regime)** | Ngưỡng Miller-Madow debiased MI-IR tối thiểu để đặc trưng phi hướng vượt qua cổng barrier-regime ở `f3_ic_stability`. |
| `features.regime_f3_top_k` | `None` | `>= 0` hoặc `None` | **F3 (Barrier-Regime)** | Giới hạn top-M đặc trưng phi hướng có `(mi_ir, mi)` cao nhất được cứu qua `f3_ic_stability` (`None` = không giới hạn, `0` = không cứu thêm). |
| `features.gbdt_mix_models` | `["xgboost", "catboost", "lightgbm"]` | Không rỗng, thuộc GBDT Trio | **F4 (GBDT Mix)** | Danh sách mô hình GBDT dùng để chấm điểm feature importance trên tập Train. |
| `features.gbdt_mix_top_k_per_model` | `100` | `>= 1` | **F4 (GBDT Mix)** | Số lượng feature quan trọng nhất lấy từ mỗi mô hình trước khi gộp. |
| `features.gbdt_mix_strategy` | `"union"` | `"union"` \| `"rrf"` \| `"vote"` | **F4 (GBDT Mix)** | Cách gộp: `union` (hợp top-K), `rrf` (Reciprocal Rank Fusion), hoặc `vote` (đồng thuận $\ge$ `gbdt_mix_min_votes`). |
| `features.gbdt_mix_min_votes` | `2` | `>= 1`, `<= len(gbdt_mix_models)` | **F4 (GBDT Mix)** | Số mô hình tối thiểu cùng xếp feature vào top-K khi `gbdt_mix_strategy = "vote"`. |
| `features.gbdt_mix_max_features` | `None` | `>= 1` hoặc `None` | **F4 (GBDT Mix)** | Giới hạn số lượng đặc trưng tối đa sau khi gộp (`None` = không cắt với `union`/`vote`, dùng `top_k_per_model` với `rrf`). |
| `features.gbdt_mix_n_folds` | `1` | `>= 1` | **F4 (GBDT Mix)** | Số block thời gian trên Train để lấy trung bình importance (`1` = fit 1 lần trên toàn bộ Train). |
| `features.gbdt_mix_n_estimators` | `150` | `>= 10` | **F4 (GBDT Mix)** | Số cây của mỗi mô hình GBDT nhẹ trong bước chọn feature. |
| `features.gbdt_mix_max_depth` | `5` | `[2, 12]` | **F4 (GBDT Mix)** | Độ sâu tối đa của cây GBDT trong bước chọn feature. |
| `features.gbdt_mix_device` | `"cpu"` | `"auto"` \| `"cpu"` \| `"cuda"` | **F4 (GBDT Mix)** | Thiết bị chạy 3 GBDT (mặc định `"cpu"` để đảm bảo tái lập 100%). |
| `features.gbdt_mix_random_state` | `42` | int | **F4 (GBDT Mix)** | Seed ngẫu nhiên cho bước chọn feature `f4_gbdt_mix` và `f3_dual_gbdt`. |
| `features.dual_regime_max_features` | `25` | `>= 1` | **dual_gbdt (Regime)** | Số đặc trưng tối đa giữ lại cho nhánh Regime ($z = \|y - m\|$) sau GBDT Mix + Greedy RRF-dCor. |
| `features.dual_direction_max_features` | `25` | `>= 1` | **dual_gbdt (Direction)** | Số đặc trưng tối đa giữ lại cho nhánh Direction ($d = \mathbb{I}(y > m)$ trên $\{z \ge 1\}$) sau GBDT Mix + Greedy RRF-dCor. |
| `features.dual_direction_use_f3` | `false` | `bool` | **dual_gbdt (Direction)** | Khi `true`, chạy thêm `ICStabilityFilter` trước bước GBDT Mix trên nhánh Direction (khi đó bắt buộc khai báo `ic_horizons` và `target_horizon`). |
| `features.dual_direction_max_temporal_eta2` | `None` | `(0.0, 1.0)` hoặc `None` | **dual_gbdt (Direction)** | Tùy chọn: chặn biến time-proxy riêng cho nhánh Direction theo ANOVA $\eta^2$ (vd. `0.12`) trong khi vẫn giữ biến biến động chậm cho nhánh Regime. |
| `features.dual_regime_balance_power` | `0.5` | `[0.0, 1.0]` | **dual_gbdt (Regime)** | Số mũ cân bằng tần suất lớp $w_z \propto \pi_z^{-\alpha}$ khi chấm gain importance GBDT cho nhánh Regime. |
| `features.dual_direction_tier_power` | `1.0` | `[0.0, 2.0]` | **dual_gbdt (Direction)** | Số mũ trọng số theo độ lớn biên $w_{\text{dir}} \propto z^{\gamma}$ trên $\{z \ge 1\}$ khi chấm gain importance GBDT cho nhánh Direction. |
| `features.dual_direction_balance_prior` | `true` | `bool` | **dual_gbdt (Direction)** | Cân bằng tổng trọng số 50/50 giữa chiều dương và chiều âm trong từng tầng $z \ge 1$ khi chọn feature nhánh Direction. |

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
| `models.enabled_models` | `["lightgbm", "xgboost", "catboost"]` | Tập con hợp lệ | Danh sách các họ mô hình GBDT tham gia đấu loại. |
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

