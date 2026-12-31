# Đặc tả Kỹ thuật: Giai đoạn 2 — Phễu Lọc Đặc trưng Chống Rò rỉ (Leakage-Free Feature Selection Funnel)

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

Giai đoạn 2 (`02_features`) triển khai **Phễu lọc đặc trưng 9 tầng thống nhất theo thứ tự nhanh trước — nặng sau** (`FeatureFunnel`: `F1 -> F2a -> F2b -> F3 -> F6 -> F7 -> F5 -> F4 -> F8`, tự động bật cả `F2a: MultiMetricVarianceFilter` lẫn `F4: GBDTImportanceMixFilter`) nhằm loại bỏ nhiễu, cột gần hằng số, đặc trưng không dừng, tín hiệu giả (data snooping), cụm tương quan IC, đa cộng tuyến phi tuyến và đặc trưng dư thừa trước khi huấn luyện mô hình GBDT ở Giai đoạn 3.

Nguyên tắc thiết kế cốt lõi:
- **Zero Look-Ahead Leakage (`RULE-1`):** Toàn bộ 9 bộ lọc chỉ được phép gọi `fit()` duy nhất trên tập **`split.train`** (dữ liệu `X`, `y`, `labels_aux`, `index`). Các tập `Cal-A`, `Cal-B`, `Val`, `OOS` chỉ được gọi `transform()` bằng trạng thái đã cố định từ `Train`.
- **Tỷ lệ `%` theo `n_initial` (AutoML-First, `RULE-8`):** Mọi hạn mức số lượng đặc trưng ở F3, F4, F7, F8 đều tính theo **tỷ lệ phần trăm của tổng số đặc trưng ban đầu (`n_initial` trước F1)** thay vì hard-fix số nguyên cố định.
- **Kiểm định `min_features` 2 lần (Fail-Fast Stop):**
  1. **Lần 1 (`01_data`, trước khi split & vào `02_features`):** Nếu `n_initial < features.min_features` (mặc định `20`) $\to$ ném `FeatureSelectionError` và dừng pipeline ngay.
  2. **Lần 2 (cuối `02_features`, sau khi lưu `01_funnel_report.json` và trước khi vào `03_models`):** Nếu `len(selected_features_) < features.min_features` $\to$ ném `FeatureSelectionError` và dừng pipeline ngay.
- **Chỉ chạy cho bài toán có giám sát:** Bắt buộc `dataset.task_type` là `BINARY_CLASSIFICATION` hoặc `MULTICLASS_CLASSIFICATION` và `split.train.y is not None`.
- **Khả năng xuất ONNX (`PreprocessorSpec`):** Toàn bộ phép biến đổi của phễu (`±Inf -> NaN`, winsorization `Clip`, điền cờ boolean 1 chiều, thêm cột chỉ báo `is_nan_*`, chọn tập cột cuối cùng) được tổng hợp thành `PreprocessorSpec` để Giai đoạn 5 đóng gói trực tiếp vào đồ thị tiền xử lý ONNX.

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    In["SplitResult (split.train) + Dataset metadata\nValidate #1: n_initial >= min_features & _check_train_index(split)"] --> F1["F1: NaNInfTriage (f1_triage)\n±Inf->NaN, lọc nan_ratio, phân loại MCAR/MAR/MNAR,\nthêm cột is_nan_* & one-sided bool_fill, winsorize Clip"]
    F1 --> F2a["F2a: MultiMetricVarianceFilter (f2a_variance)\nTự động bật: n_unique, top_freq_ratio, |CV|, peak_var_ratio"]
    F2a --> F2b["F2b: StationarityFilter (f2_stationarity)\nAND gate (lag1_autocorr & temporal_drift),\nunconditional_drift, block_std_ratio, adj_eq_ratio, eta2"]
    F2b --> F3["F3: ICStabilityFilter (f3_ic_stability)\nRolling Rank IC đa kỳ hạn, |ICIR|, đồng nhất dấu,\nBH-FDR (<= 0.05), suy giảm đơn điệu & Barrier-Regime (regime_f3_max_ratio)"]
    F3 --> F6["F6: ICBehaviorClusterFilter (f6_clustering)\nPhân cụm phân cấp (average linkage) theo hành vi Rolling IC\nChọn 1 đại diện Max-MI mỗi cụm"]
    F6 --> F7["F7: RegimeSynergyFilter (f7_regime_synergy)\nPhân chế độ nhân quả Bull/Bear/Sideways (h=1)\nGiữ nếu qua ngưỡng MI hiệu chỉnh chi2 HOẶC thuộc cặp Synergy (synergy_top_ratio)"]
    F7 --> F5["F5: FastNonlinearCollinearityFilter (f5_collinearity)\nKhử trùng lặp tham lam theo |Rank IC| giảm dần\nbằng Distance Correlation O(N log N) (AVL)"]
    F5 --> F4["F4: GBDTImportanceMixFilter (f4_gbdt_mix)\nTự động bật: Mix top (gbdt_mix_top_ratio_per_model * n_initial)\ngain importance từ XGBoost/CatBoost/LightGBM"]
    F4 --> F8["F8: JMIFeatureSelector (f8_jmi)\nChọn tham lam tối đa max(min_features, round(n_initial * max_features_ratio))\nvới quota regime_max_ratio"]

    F8 --> Val2["Lưu 01_funnel_report.json & 02_selected_features.json\nValidate #2: len(selected) >= min_features (else STOP)"]
    Val2 --> Spec["FeatureFunnel.preprocessor_spec()\n-> PreprocessorSpec (cho Phase 5 ONNX)"]
    Val2 --> Trans["FeatureFunnel.transform(seg)\nÁp dụng lên Train / Cal-A / Cal-B / Val / OOS"]
```

*(Nếu bất kỳ tầng nào trả về 0 đặc trưng, các tầng tiếp theo sẽ tự động bỏ qua với `n_in = n_out = 0` và ghi chú `"skipped: no features left"`, sau đó bước Validate #2 ghi báo cáo đầy đủ và dừng pipeline bằng `FeatureSelectionError`.)*

---

## 3. Cấu hình (Configuration Contract)

Section `[features]` được định nghĩa bởi `FeaturesConfig(_Strict)` trong `src/quantautoml/common/config.py`. Nếu `[features]` bị bỏ qua (`cfg.features is None`), Giai đoạn 2 sẽ bị bỏ qua (`status = "skipped"`).

| Khóa cấu hình | Kiểu dữ liệu | Giá trị mặc định | Ràng buộc & Vai trò |
| :--- | :--- | :--- | :--- |
| `ic_horizons` | `dict[int, str]` | `{}` | Bắt buộc (không rỗng). Ánh xạ kỳ hạn (bars) sang tên cột lợi suất tương lai trong `labels_aux` (VD: `{1: "fwd_ret_1", 5: "fwd_ret_5", 10: "fwd_ret_10", 21: "fwd_ret_21"}`). |
| `target_horizon` | `int \| None` | `None` | Bắt buộc; phải là một khóa trong `ic_horizons`. |
| `price_col` | `str` | `"Close"` | Cột giá dùng ở Giai đoạn 1 để tự động suy xuất các cột `ic_horizons` bị thiếu. |
| `min_features` | `int` | `20` | `>= 1`. Ngưỡng số lượng đặc trưng tối thiểu (validate 2 lần: sau nạp dữ liệu ở `01_data` và cuối `02_features`; nếu thấp hơn thì dừng pipeline). |
| `max_nan_ratio` | `float` | `0.6` | `(0.0, 1.0]`. Ngưỡng tỷ lệ NaN tối đa ở **F1**. |
| `winsorize_quantiles` | `tuple[float, float] \| None` | `None` | `0 < low < high < 1`. Fit cận phân vị trên Train ở **F1** và xuất thành node `Clip` trong `preprocessor.onnx`. |
| `exclude_patterns` | `list[str]` | `[]` | Danh sách chuỗi con loại trừ tên cột ngay ở **F1**. |
| `min_unique_ratio` | `float` | `0.0` | `[0.0, 1.0]`. Ngưỡng `n_unique / n_valid` tối thiểu ở **F2a** (chỉ áp dụng khi `> 0` và `n_unique > 2`). |
| `max_top_freq_ratio` | `float` | `0.995` | `(0.0, 1.0]`. Ngưỡng tần suất lớn nhất của 1 giá trị đơn lẻ ở **F2a** (lọc cột gần hằng số bất biến theo cỡ mẫu). |
| `min_cv` | `float` | `1e-6` | `>= 0.0`. Ngưỡng hệ số biến thiên `|CV|` tối thiểu ở **F2a**. |
| `max_peak_var_ratio` | `float \| None` | `None` | `> 0.0` (nếu đặt). Ngưỡng `P90(rolling_var) / full_var` ở **F2a**; mặc định `None` (tắt). |
| `max_temporal_drift` | `float \| None` | `1.5` | `> 0.0` (nếu đặt). Ngưỡng độ trôi trung bình giữa các khối thời gian ở **F2b**; đặt `None` để tắt cổng unit-root. |
| `max_unconditional_drift` | `float \| None` | `None` | `> 0.0` (nếu đặt). Kiểm tra độ trôi trung bình độc lập với `lag1_autocorr` ở **F2b**. |
| `max_block_std_ratio` | `float \| None` | `None` | `> 1.0` (nếu đặt). Ngưỡng tỷ số độ lệch chuẩn giữa block lớn nhất/nhỏ nhất ở **F2b** để chặn feature drift phương sai. |
| `max_adjacent_equal_ratio` | `float \| None` | `None` | `(0.0, 1.0)` (nếu đặt). Lọc biến bậc thang/lịch ở **F2b**. |
| `max_temporal_eta2` | `float \| None` | `None` | `(0.0, 1.0)` (nếu đặt). Lọc biến time-proxy bằng ANOVA $\eta^2$ ở **F2b**. |
| `temporal_eta2_blocks` | `int` | `8` | `>= 2`. Số khối thời gian dùng tính ANOVA $\eta^2$ ở **F2b**. |
| `max_lag1_autocorr` | `float` | `0.995` | `(0.0, 1.0)`. Ngưỡng tự tương quan bậc 1 ở **F2b** (kết hợp cổng AND với `max_temporal_drift`). |
| `stationarity_blocks` | `int` | `4` | `>= 2`. Số khối thời gian liên tiếp dùng tính `temporal_drift`, `block_std_ratio` ở **F2b** và `min_ic_sign_consistency` ở **F3**. |
| `rolling_window` | `int` | `63` | `>= 2`. Kích thước cửa sổ trượt (bars) dùng chung cho **F2a**, **F3**, **F6**, **F7**. |
| `icir_min` | `float` | `0.30` | Ngưỡng tối thiểu cho `|ICIR(target_horizon)|` ở **F3**. |
| `fdr_alpha` | `float` | `0.05` | `(0.0, 0.05]`. Mức kiểm soát FDR Benjamini-Hochberg ở **F3**. |
| `monotonic_tolerance` | `float` | `0.05` | `>= 0.0`. Dung sai cho phép khi kiểm tra suy giảm đơn điệu `|ICIR|` qua các kỳ hạn ở **F3**. |
| `min_ic_sign_consistency` | `float \| None` | `None` | `(0.0, 1.0]` (nếu đặt). Tỷ lệ block thời gian tối thiểu giữ cùng dấu IC ở **F3**. |
| `regime_mi_ir_min` | `float` | `0.5` | `>= 0.0`. Ngưỡng debiased MI-IR cho nhánh barrier-regime ở **F3**. |
| `regime_f3_max_ratio` | `float \| None` | `0.25` | `[0.0, 1.0]` hoặc `None`. Tỷ lệ tối đa theo `n_initial` của số đặc trưng phi hướng được cứu ở **F3** (`None` = không giới hạn, `0.0` = không cứu thêm). |
| `gbdt_mix_models` | `list[str]` | `["xgboost", "catboost", "lightgbm"]` | Danh sách mô hình GBDT chạy ở **F4 (GBDT Mix)**. |
| `gbdt_mix_top_ratio_per_model` | `float` | `0.40` | `(0.0, 1.0]`. Tỷ lệ top feature theo `n_initial` lấy từ mỗi mô hình ở **F4**. |
| `gbdt_mix_strategy` | `str` | `"union"` | Chiến lược gộp ở **F4**: `"union"`, `"rrf"`, hoặc `"vote"`. |
| `gbdt_mix_min_votes` | `int` | `2` | `>= 1`, `<= len(gbdt_mix_models)`. Số phiếu tối thiểu cho `"vote"`. |
| `gbdt_mix_max_ratio` | `float \| None` | `None` | `(0.0, 1.0]` hoặc `None`. Trần tỷ lệ tối đa theo `n_initial` sau khi gộp ở **F4**. |
| `dcor_threshold` | `float` | `0.85` | `(0.0, 1.0]`. Ngưỡng Distance Correlation tối đa giữa hai đặc trưng ở **F5**. |
| `cluster_distance` | `float` | `0.30` | `(0.0, 1.0)`. Ngưỡng khoảng cách cắt cây phân cụm ở **F6**. |
| `mi_floor` | `float` | `0.0` | `>= 0.0`. Ngưỡng sàn hiệu ứng bổ sung trên MI hiệu chỉnh $\chi^2$ ở **F7**. |
| `synergy_delta` | `float` | `0.01` | `>= 0.0`. Ngưỡng lợi ích tương tác (nats) sau hiệu chỉnh $\chi^2$ để bảo vệ cặp Synergy ở **F7**. |
| `synergy_top_ratio` | `float` | `0.15` | `(0.0, 1.0]`. Tỷ lệ top đặc trưng theo `n_initial` dùng xét cặp Synergy ở **F7**. |
| `max_features_ratio` | `float` | `0.15` | `(0.0, 1.0]`. Tỷ lệ đặc trưng tối đa theo `n_initial` giữ lại ở **F8 (JMI)** (`target_k = max(min_features, round(n_initial * max_features_ratio))`). |
| `regime_max_ratio` | `float` | `0.05` | `[0.0, 1.0]`, phải bằng `0.0` hoặc `< max_features_ratio`. Tỷ lệ hạn mức đặc trưng barrier-regime theo `n_initial` ở **F8 (JMI)** (`0.0` để tắt nhánh barrier-regime). |

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.1. Nền tảng Metrics & Rời rạc hóa dùng chung

- **Spearman Rank IC & Rolling IC (`src/quantautoml/metrics/ic.py`):**
  - `calc_rank_ic(x, y, ignore_value=None)`: lọc cặp có `NaN` ở bất kỳ vế nào hoặc `y == ignore_value`; nếu `< 3` cặp hợp lệ (`_MIN_PAIRS = 3`) hoặc một vế hằng số $\to (0.0, 1.0)$; ngược lại trả về `(rho, p)` từ `scipy.stats.spearmanr`.
  - `calc_rolling_ic` / `calc_rolling_ic_matrix`: tính Rank IC trên các cửa sổ **không chồng lấn** (non-overlapping) độ dài `window` (tổng số `n // window` cửa sổ). `calc_rolling_ic_matrix` vector hóa các cột hữu hạn bằng `rankdata` + tương quan Pearson trên hạng trung bình, và tự động fallback về `calc_rolling_ic` cho các cột/cửa sổ có `NaN` hoặc `±Inf`.
  - `calc_icir(ic_series)`: $\text{mean} / \text{std}(\text{ddof}=1)$ bỏ qua `NaN`; trả về `0.0` nếu `< 2` điểm hợp lệ, chuỗi hằng số, hoặc `std <= 1e-12`.
  - `calc_ic_sharpe(ic_series, annualization_factor=1.0)`: $\text{ICIR} \times \sqrt{\text{annualization\_factor}}$.
- **Kiểm soát FDR Benjamini-Hochberg (`src/quantautoml/metrics/fdr.py`):**
  - `apply_fdr_correction(p_values, alpha=0.05)`: sắp xếp $p_{(1)} \le \dots \le p_{(M)}$, tìm $k = \max\{i : p_{(i)} \le \frac{i}{M}\alpha\}$, chấp nhận mọi giả thuyết có $p \le p_{(k)}$. Kiểm tra mọi `p` hữu hạn thuộc `[0, 1]` (nếu sai -> `InvalidDataError`).
- **Rời rạc hóa & Contingency MI (`src/quantautoml/features/_binning.py`):**
  - `quantile_bin_codes(X, n_bins)`: chuyển `±Inf -> NaN`, điền `NaN` bằng trung vị (median) của cột trên tập Train, cắt theo `np.unique(np.quantile(col, linspace(0, 1, n_bins+1)[1:-1]))` và mã hóa bằng `searchsorted(..., side="right")`.
  - `contingency_mi(a, na, yc, nc)`: tính Mutual Information dạng plug-in (đơn vị **nats**) qua bảng tần suất `np.bincount`, cho kết quả giống hệt từng bit với `sklearn.metrics.mutual_info_score`. Trả về `0.0` nếu có `< 2` bin hoặc `< 2` lớp không rỗng.

### 4.2. Chi tiết 8 Tầng lọc trong `FeatureFunnel`

#### Tầng 1 — `NaNInfTriage` (`f1_triage`, `triage.py`)
1. Thay toàn bộ `±Inf` bằng `NaN`.
2. **Hard Gate:** Loại bỏ cột nếu toàn `NaN` hoặc `nan_ratio > cfg.max_nan_ratio`.
3. **One-sided Boolean Flag:** Nếu cột thuộc `ctx.discrete_features` và các giá trị quan sát được chỉ gồm đúng 1 giá trị duy nhất là `0.0` hoặc `1.0`, ghi nhận `bool_fill[j] = 1.0 - v` (điền giá trị bù cho `NaN` trong cả lúc chấm MI lẫn `transform`, không sinh thêm cột `is_nan_*`).
4. **Chấm điểm MI (trên `y != -1`):** Điền tạm `NaN` để tính MI (cột rời rạc dùng `quantile(0.5, method="lower")`, cột liên tục dùng `median`). Gọi duy nhất 1 lần `mutual_info_classif(..., discrete_features=mask, random_state=0)` cho `[non-constant features | non-constant indicators]`. Điểm lưu tại `scores_[name] = feat_mi * (1.0 - nan_ratio)`.
5. **Phân loại khuyết dữ liệu (`missing_kind_`):**
   - `"none"` nếu không có `NaN`.
   - `"MNAR"` nếu `ind_mi > indicator_mi_min` (mặc định `0.01` nats).
   - `"MAR"` nếu $\max_{k' \neq k} |\text{Spearman}(\text{is\_nan}_k, X_{k'})| > \text{mar\_corr\_min}$ (mặc định `0.3`).
   - Ngược lại là `"MCAR"`.
6. **Transform:** `±Inf -> NaN`, giữ các cột qua cửa (giữ nguyên `NaN` trừ các cột trong `bool_fill`), và nối thêm các cột chỉ báo `is_nan_<name>` kiểu `float32` (`0.0`/`1.0`) cho những cột được phân loại `"MAR"` hoặc `"MNAR"` (trừ `bool_fill`). Các cột `is_nan_*` mới tạo được tự động bổ sung vào tập `discrete_features` cho các tầng sau.

#### Tầng 2a — `MultiMetricVarianceFilter` (`f2a_variance`, `variance.py`)
- Yêu cầu `n >= cfg.rolling_window` (nếu thiếu -> `InvalidDataError`).
- Tính 3 chỉ số (`metrics_[name] = (cv, peak_var_ratio, unique_ratio)`) và `top_freq_ratio`:
  - $\text{CV} = \dfrac{\text{std}}{\max(|\text{mean}|, 10^{-12})}$
  - $\text{peak\_var\_ratio} = \dfrac{P_{90}(\text{rolling\_var}(w, \text{ddof}=0))}{\text{full\_var}}$ (tính theo thuật toán tổng tích lũy $O(N)$, bỏ qua các cửa sổ có $< 2$ điểm hợp lệ).
  - $\text{unique\_ratio} = \dfrac{n_{\text{unique}}}{n_{\text{valid}}}$, $\quad \text{top\_freq\_ratio} = \dfrac{\max(\text{counts})}{n_{\text{valid}}}$.
- Loại bỏ theo thứ tự kiểm tra: toàn `NaN`; `n_unique < 2`; `top_freq_ratio > max_top_freq_ratio`; (`min_unique_ratio > 0` và `n_unique > 2` và `unique_ratio < min_unique_ratio`); `|cv| < min_cv`; (`max_peak_var_ratio is not None` và `peak_var_ratio > max_peak_var_ratio`).

#### Tầng 2b — `StationarityFilter` (`f2_stationarity`, `stationarity.py`)
- Chỉ tắt bộ lọc (pass-through) khi **tất cả** các cổng `(max_temporal_drift, max_unconditional_drift, max_block_std_ratio, max_adjacent_equal_ratio, max_temporal_eta2)` đều là `None`.
- Tính `metrics_[name] = (lag1_autocorr, temporal_drift)` và áp dụng tuần tự các cổng bật/tắt độc lập trên `Train`:
  1. **Step-function (`max_adjacent_equal_ratio`):** Loại nếu tỷ lệ cặp nến liền kề hữu hạn có $|x_t - x_{t-1}| \le 10^{-12}$ vượt ngưỡng (tự động loại biến lịch & biến bậc thang theo ngày/giờ như `day_*`, `prev_day_*` mà không cần danh sách chặn tay).
  2. **Unconditional mean drift (`max_unconditional_drift`):** Loại nếu `temporal_drift` (chia `stationarity_blocks` khối) vượt ngưỡng bất kể `lag1_autocorr`.
  3. **Unit-root AND gate (`max_temporal_drift` & `max_lag1_autocorr`):** Loại khi **đồng thời** `lag1_autocorr > cfg.max_lag1_autocorr` **VÀ** `temporal_drift > cfg.max_temporal_drift`.
  4. **Variance drift (`max_block_std_ratio`):** Loại nếu tỷ số `max(std_block) / min(std_block)` vượt ngưỡng.
  5. **Time-proxy (`max_temporal_eta2`, `temporal_eta2_blocks`):** Loại nếu ANOVA $\eta^2 = \text{SS}_{\text{between blocks}} / \text{SS}_{\text{total}}$ (tính bởi `calc_temporal_eta2`) vượt ngưỡng.

#### Tầng 3 — `ICStabilityFilter` (`f3_ic_stability`, `ic_stability.py`)
- Yêu cầu `n >= 2 * cfg.rolling_window` và mọi cột trong `cfg.ic_horizons` phải tồn tại trong `ctx.labels_aux` với đúng độ dài `n` (`y` không được dùng ở tầng này).
- Với mỗi kỳ hạn $h \in \text{sorted}(\text{ic\_horizons})$, tính chuỗi Rolling Rank IC không chồng lấn bằng `calc_rolling_ic_matrix(X, labels[h], rolling_window)`, suy ra `mean_ic[h]` và `ICIR[h] = calc_icir(series)`.
- Tại `target_horizon`, tính p-value kiểm định t 1 mẫu hai phía trên chuỗi Rolling Rank IC không chồng lấn (`_rolling_ic_pvalue`: `scipy.stats.ttest_1samp(valid, 0.0).pvalue`; chuỗi suy biến hoặc `std <= 1e-12` nhận `p = 1.0`).
- **4–5 Cổng bắt buộc (phải qua tất cả):**
  1. **ICIR:** $|\text{ICIR}(h_{\text{target}})| > \text{icir\_min}$.
  2. **Đồng nhất dấu (Sign):** `mean_ic` khác 0 trên các kỳ hạn không được đổi dấu (không vừa có kỳ hạn dương vừa có kỳ hạn âm).
  3. **BH-FDR:** `apply_fdr_correction(p_vals, fdr_alpha)` chấp nhận đặc trưng (một lần chạy BH chung cho toàn bộ đặc trưng đầu vào, gồm cả đặc trưng suy biến `p = 1.0`).
  4. **Suy giảm đơn điệu (Monotonic):** Từ `target_horizon` trở đi ($k \ge t$), $|\text{ICIR}(h_k)| \ge |\text{ICIR}(h_{k+1})| - \text{monotonic\_tolerance}$ (các kỳ hạn ngắn hơn `target_horizon` được phép nhiễu).
  5. **Đồng nhất dấu theo block thời gian (`min_ic_sign_consistency`, tùy chọn opt-in):** Khi không phải `None`, chia chuỗi Rolling IC tại `target_horizon` thành `stationarity_blocks` block liên tiếp và yêu cầu tỷ lệ block có trung bình IC cùng dấu với `mean_ic[target_horizon]` $\ge \text{min\_ic\_sign\_consistency}$.

#### Tầng 4 — `GBDTImportanceMixFilter` (`f4_gbdt_mix`, `gbdt_mix.py`)
- Tự động kích hoạt ngay sau F3, huấn luyện các mô hình GBDT nhẹ (`gbdt_mix_models`, mặc định XGBoost + CatBoost + LightGBM) duy nhất trên tập `Train` (hoặc trung bình qua `gbdt_mix_n_folds` khối thời gian).
- Trích xuất gain importance đã chuẩn hóa, lấy top `min(p, max(1, round(n_initial * gbdt_mix_top_ratio_per_model)))` đặc trưng từ mỗi mô hình và gộp theo `gbdt_mix_strategy` (`"union"`, `"rrf"`, hoặc `"vote"`), có thể giới hạn thêm bằng `gbdt_mix_max_ratio`.

#### Tầng 5 — `FastNonlinearCollinearityFilter` (`f5_collinearity`, `collinearity.py`)
- Hàm `fast_dcor(x, y)`: loại cặp không hữu hạn; yêu cầu $\ge 4$ cặp hợp lệ (`_MIN_PAIRS = 4`) và cả hai vế không hằng số; chuẩn hóa z-score rồi gọi `dcor.distance_correlation(..., method="AVL")` với độ phức tạp $O(N \log N)$ (ép tạm `float64` ngay trước khi gọi để tránh nhánh chưa biên dịch trên `float32` của thư viện `dcor`, sau đó không lưu bản copy — ngoại lệ có kiểm soát của ``); kết quả cắt trong `[0.0, 1.0]`.
- Tính `rank_ic_` (Spearman) của từng cột với `labels_aux[ic_horizons[target_horizon]]`, sắp xếp giảm dần theo `|IC|` (`kind="stable"`, hòa giữ thứ tự cột gốc).
- Duyệt tham lam: chỉ so sánh đặc trưng ứng viên với các đặc trưng đã giữ ($O(F \cdot K)$ cặp, không dựng ma trận $F \times F$). Loại nếu tồn tại đặc trưng đã giữ có `fast_dcor > cfg.dcor_threshold`. `output_names_` khôi phục đúng thứ tự cột gốc.

#### Tầng 6 — `ICBehaviorClusterFilter` (`f6_clustering`, `clustering.py`)
- Yêu cầu `n >= 2 * cfg.rolling_window`.
- Tính ma trận khoảng cách hành vi Rolling IC (`ic_behavior_distance`):
  $$d_{ij} = 1 - \left|\text{Pearson}(\text{IC}_i, \text{IC}_j)\right|$$
  trên các cửa sổ mà cả hai đều hữu hạn (`< 3` cửa sổ chung hoặc phương sai bằng 0 $\implies d_{ij} = 1.0$).
- Phân cụm phân cấp bằng `scipy.cluster.hierarchy.linkage(squareform(d), method="average")` và cắt bằng `fcluster(..., t=cfg.cluster_distance, criterion="distance")`. Đánh lại mã cụm `0..k-1` theo chỉ số cột gốc nhỏ nhất của cụm.
- Tính `mi_` bằng `mutual_info_classif(random_state=0)` với `y` trên `y != -1` (điền NaN bằng median / lower-median) và `rank_ic_` tại `target_horizon`.
- Mỗi cụm giữ đúng **1 đại diện** tối ưu theo thứ tự ưu tiên: `(-mi[j], -abs(ic[j]), j)`. `output_names_` giữ thứ tự cột gốc.

#### Tầng 7 — `RegimeSynergyFilter` (`f7_regime_synergy`, `regime_synergy.py`)
- Nếu kỳ hạn `h = 1` không có trong `ic_horizons` hoặc thiếu trong `labels_aux`: pass-through (giữ nguyên toàn bộ cột và ghi chú lý do vào `report_.notes`).
- **Gán nhãn chế độ thị trường nhân quả (`label_regimes(ret_h1, window=rolling_window, band=0.5)`):**
  - Tại thanh $t$, chỉ dùng quá khứ `ret_h1[:t]` (dịch 1 thanh, tuyệt đối không look-ahead): $S_t = \sum_{s=t-w}^{t-1} r_s$ (`NaN`/`±Inf` tính bằng 0, hợp lệ khi $t \ge w$ và có $\ge 1$ quan sát hữu hạn).
  - $\sigma_t$ là độ lệch chuẩn mở rộng (`ddof=1`) của các tổng hợp lệ $S_s$ với $s < t$ (cần $\ge 2$ tổng hợp lệ và $\sigma_t > 0$).
  - Nhãn chế độ: `1` (**Bull**) nếu $S_t > 0.5\,\sigma_t$; `-1` (**Bear**) nếu $S_t < -0.5\,\sigma_t$; còn lại `0` (**Sideways**).
- Rời rạc hóa đặc trưng trên tập `y != -1` thành `_N_BINS = 5` quantile bins.
- **Cổng Regime MI (kiểm định $\chi^2$ mức 1%):** Với từng chế độ $r \in \{1, -1, 0\}$ có $n_r \ge 50$ (`_MIN_REGIME_SAMPLES`), tính MI hiệu chỉnh sai số mẫu nhỏ và phân phối null:
  $$\text{MI}_{\text{corr}}(X_j, Y \mid r) = \max\!\left(0,\; I_{\text{plugin}} - \frac{\chi^2_{0.99}(\text{df})}{2 n_r}\right), \quad \text{df} = (B_{\text{eff}} - 1)(C_{\text{eff}} - 1)$$
  Đặc trưng qua cổng Regime MI nếu $\max_r \text{MI}_{\text{corr}} > \text{mi\_floor}$ (hoặc khi không có chế độ nào đủ 50 mẫu).
- **Cổng Synergy:** Lấy top `min(p, max(2, round(n_initial * synergy_top_ratio)))` đặc trưng theo MI tổng thể chưa hiệu chỉnh trên toàn tập `y != -1` ($N$ dòng). Cặp $(i, j)$ được bảo vệ (`synergy_pairs_`) nếu lợi ích tương tác sau hiệu chỉnh $\chi^2$ thỏa:
  $$I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y) - \frac{\chi^2_{0.99}(\text{df}_{ij})}{2 N} > \text{synergy\_delta}, \quad \text{df}_{ij} = (B_i - 1)(B_j - 1)(C - 1)$$
- Giữ đặc trưng nếu qua cổng Regime MI **HOẶC** nằm trong ít nhất một cặp Synergy.

#### Tầng 8 — `JMIFeatureSelector` (`f8_jmi`, `jmi.py`)
- Rời rạc hóa đặc trưng trên `y != -1` thành `_N_BINS = 10` quantile bins.
- Chọn tham lam tối đa `target_k = max(min_features, round(n_initial * max_features_ratio))` đặc trưng (kẹp theo `p`), kèm hạn mức barrier-regime theo tỷ lệ `regime_max_ratio` (mặc định `0.05` của `n_initial`, không vượt quá `target_k - 1`):
  - Đặc trưng đầu tiên tối đa hóa $I(f; Y)$ (hòa chọn cột trước).
  - Mỗi bước tiếp theo cập nhật điểm tích lũy $J(f) = \sum_{s \in S} I(f, s; Y)$ trên mã kết hợp `bin_f * n_bins_s + bin_s` (cập nhật gia tăng 1 lần tính MI mỗi ứng viên mỗi bước), chọn ứng viên lớn nhất theo `(-J(f), -I(f; Y), j)`.
- `selected_order_` lưu thứ tự chọn tham lam; `output_names_` và `transform()` giữ đúng thứ tự cột gốc.

---

## 5. Data Contracts & Artifacts

### 5.1. Data Contracts trong bộ nhớ

- `FitContext` (`src/quantautoml/features/base.py`): `feature_names: tuple[str, ...]`, `labels_aux: dict[str, NDArray[float32]]`, `task_type: TaskType`, `discrete_features: tuple[str, ...] = ()`.
- `FilterReport` (`src/quantautoml/common/types.py`): `stage: str`, `n_in: int`, `n_out: int`, `dropped: dict[str, str]`, `notes: tuple[str, ...] = ()`.
- `PreprocessorSpec` (`src/quantautoml/common/types.py`): `n_in: int`, `bool_fill: tuple[tuple[int, float], ...]`, `indicator_idx: tuple[int, ...]`, `keep_idx: tuple[int, ...]`, `final_idx: tuple[int, ...]`, `output_names: tuple[str, ...]`.
  - Ngữ nghĩa thực thi tương đương `FeatureFunnel.transform`: thay `±Inf -> NaN`, trích `indicators = isnan(Xc[:, indicator_idx])`, điền `bool_fill`, ghép ngang `[Xc[:, keep_idx] | indicators]`, rồi chọn cột theo `final_idx`.

### 5.2. Artifacts xuất ra đĩa (`src/quantautoml/pipeline.py`)

Khi `cfg.features is not None`, Giai đoạn 2 ghi các tệp sau dưới `runs/<run>/02_features/`:

| Đường dẫn Artifact | Nội dung |
| :--- | :--- |
| `02_features/01_funnel_report.json` | Danh sách JSON các đối tượng `FilterReport` theo đúng thứ tự 9 tầng thống nhất (`f1_triage` $\to$ `f2a_variance` $\to$ `f2_stationarity` $\to$ `f3_ic_stability` $\to$ `f6_clustering` $\to$ `f7_regime_synergy` $\to$ `f5_collinearity` $\to$ `f4_gbdt_mix` $\to$ `f8_jmi`). |
| `02_features/02_selected_features.json` | `{"selected_features": list[str]}` theo đúng thứ tự cột đầu ra của `transform()`. |

---

## 6. Invariants, Hard Gates & Exceptions

| Quy tắc / Ngoại lệ | Cơ chế thực thi trong mã nguồn | Hành vi khi vi phạm |
| :--- | :--- | :--- |
| **RULE-1 (Zero Look-Ahead Leakage)** | `_check_train_index(split)` trong `FeatureFunnel.fit()` xác minh `split.train.index` tăng nghiêm ngặt và rời nhau hoàn toàn với `val`, `oos`, `cal_a`, `cal_b`. Mọi thống kê (median, quantile edges, rolling IC, dCor, clustering, regime expanding std) chỉ tính trên `Train`; `label_regimes` dùng cửa sổ dịch 1 thanh hoàn toàn nhân quả. | Ném `DataLeakageError`. |
| **Rank Metric Consistency** | Các tầng đánh giá tín hiệu (`F3+7`, `F4`, `F5`) sử dụng Spearman Rank IC / Rolling IC / ICIR làm thước đo nhất quán. | Cắt bỏ các đặc trưng không đạt chuẩn Rank IC / ICIR. |
| **Float32 Contract** | `BaseFeatureFilter.fit()` yêu cầu `X.dtype == np.float32`; `transform()` kiểm tra đầu ra bắt buộc là 2-D `np.float32` khớp `len(output_names_)`. | Ném `InvalidDataError` (khi `fit`) hoặc `FeatureSelectionError` (khi `transform`). |
| **FDR & Term Structure** | `FeaturesConfig.fdr_alpha <= 0.05`; `ICStabilityFilter` chạy Benjamini-Hochberg một lần trên toàn bộ đặc trưng và kiểm tra tính suy giảm đơn điệu `|ICIR|` từ `target_horizon` trở đi. | Loại bỏ các đặc trưng không vượt qua cổng FDR hoặc vi phạm cấu trúc kỳ hạn. |
| **Filter Lifecycle & Schema Errors** | Gọi `transform()` hoặc `preprocessor_spec()` trước `fit()`, sai số lượng cột đầu vào, hoặc ma trận khoảng cách / `dcor` không hữu hạn. | Ném `FeatureSelectionError`. |
| **Supervised & Window Data Errors** | Chạy phễu trên bài toán `UNSUPERVISED`, `train.y is None`, thiếu cột `ic_horizons` trong `labels_aux`, hoặc `Train` ngắn hơn `rolling_window` (F2a) / `2 * rolling_window` (F3+7, F5). | Ném `InvalidDataError`. |

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### Mã nguồn
- [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py) — `FeaturesConfig`
- [`src/quantautoml/common/types.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/types.py) — `FilterReport`, `PreprocessorSpec`
- [`src/quantautoml/metrics/ic.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/metrics/ic.py) — `calc_rank_ic`, `calc_rolling_ic`, `calc_rolling_ic_matrix`, `calc_icir`, `calc_ic_sharpe`
- [`src/quantautoml/metrics/fdr.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/metrics/fdr.py) — `apply_fdr_correction`
- [`src/quantautoml/features/base.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/base.py) — `FitContext`, `BaseFeatureFilter`
- [`src/quantautoml/features/_binning.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/_binning.py) — `quantile_bin_codes`, `contingency_mi`
- [`src/quantautoml/features/triage.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/triage.py) — `NaNInfTriage` (F1)
- [`src/quantautoml/features/variance.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/variance.py) — `MultiMetricVarianceFilter` (F2a)
- [`src/quantautoml/features/stationarity.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/stationarity.py) — `StationarityFilter` (F2b)
- [`src/quantautoml/features/ic_stability.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/ic_stability.py) — `ICStabilityFilter` (F3+7)
- [`src/quantautoml/features/collinearity.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/collinearity.py) — `fast_dcor`, `FastNonlinearCollinearityFilter` (F4)
- [`src/quantautoml/features/clustering.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/clustering.py) — `ic_behavior_distance`, `ICBehaviorClusterFilter` (F5)
- [`src/quantautoml/features/regime_synergy.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/regime_synergy.py) — `label_regimes`, `RegimeSynergyFilter` (F6)
- [`src/quantautoml/features/jmi.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/jmi.py) — `JMIFeatureSelector` (F8)
- [`src/quantautoml/features/funnel.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/funnel.py) — `FeatureFunnel`, `STAGE_FACTORIES`, `_preprocessor_spec`, `_check_train_index`
- [`src/quantautoml/pipeline.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py) — Điều phối Phase `02_features` và ghi artifacts

### Kiểm thử
- **Unit tests:**
  - [`tests/unit/test_features_base.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_features_base.py)
  - [`tests/unit/test_binning.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_binning.py)
  - [`tests/unit/test_triage.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_triage.py)
  - [`tests/unit/test_variance.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_variance.py)
  - [`tests/unit/test_stationarity.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_stationarity.py)
  - [`tests/unit/test_ic_stability.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_ic_stability.py)
  - [`tests/unit/test_collinearity.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_collinearity.py)
  - [`tests/unit/test_clustering.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_clustering.py)
  - [`tests/unit/test_regime_synergy.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_regime_synergy.py)
  - [`tests/unit/test_jmi.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_jmi.py)
  - [`tests/unit/test_funnel.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_funnel.py)
  - [`tests/unit/test_preprocessor_spec.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_preprocessor_spec.py)
  - [`tests/unit/test_metrics_ic.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_metrics_ic.py), [`tests/unit/test_metrics_icir.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_metrics_icir.py), [`tests/unit/test_metrics_ic_sharpe.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_metrics_ic_sharpe.py), [`tests/unit/test_metrics_fdr.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_metrics_fdr.py)
- **Integration tests:**
  - [`tests/integration/test_zero_leakage_funnel.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_zero_leakage_funnel.py)

---

## 8. Bổ sung v1.1 (Dual-Gate Barrier-Regime Track)

- **Nhánh Barrier-Regime (`src/quantautoml/features/barrier_regime.py`):** Bổ sung bộ chấm điểm `BarrierRegimeScorer` cho bài toán đa lớp (5-class triple barrier) với **debiased MI-IR** (Miller-Madow correction) và **G-test Benjamini-Hochberg FDR** trên nhãn regime biên/trung tâm (`z`), hoạt động hoàn toàn trên tập `Train` (RULE-1).
- **Tích hợp F3, F5, F8:**
  - **F3 (`ic_stability.py`):** Dual-gate giữ đặc trưng đạt cổng hướng (`directional`) hoặc cổng `barrier_regime`, giới hạn theo tỷ lệ `features.regime_f3_max_ratio` (trên `n_initial`).
  - **F5 (`collinearity.py`):** Ưu tiên giữ đặc trưng theo rank-percentile hợp nhất giữa directional và regime score khi loại đa cộng tuyến.
  - **F8 (`jmi.py`):** Hỗ trợ hạn mức tỷ lệ đặc trưng regime (`features.regime_max_ratio`), tự động fallback an toàn khi tập ứng viên regime rỗng.
- **Kiểm thử bổ sung:** [`tests/unit/test_barrier_regime.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_barrier_regime.py).

---

## 9. Hợp Nhất Phễu 9 Tầng & Kiểm Định `min_features` (v1.9)

- **Bỏ hoàn toàn `mode = "dual_gbdt"` & chế độ phân nhánh:** Hợp nhất về 1 phễu 9 tầng duy nhất theo thứ tự nhanh trước — nặng sau trong `STAGE_FACTORIES` (`F1 -> F2a -> F2b -> F3 -> F6 -> F7 -> F5 -> F4 GBDT Mix -> F8`), tự động kích hoạt cả `F2a (MultiMetricVarianceFilter)` lẫn `F4 (GBDTImportanceMixFilter)`.
- **Định mức đặc trưng theo `%` của `n_initial`:** Mọi tham số giới hạn số lượng cũ (`max_features`, `regime_max_features`, `regime_f3_top_k`, `gbdt_mix_top_k_per_model`, `gbdt_mix_max_features`, `_TOP_K_SYNERGY`) được thay bằng tỷ lệ tương ứng (`max_features_ratio`, `regime_max_ratio`, `regime_f3_max_ratio`, `gbdt_mix_top_ratio_per_model`, `gbdt_mix_max_ratio`, `synergy_top_ratio`) nhân với `n_initial_features` (tổng số đặc trưng trước F1).
- **Validate `min_features` 2 lần (mặc định `20`):**
  1. **Lần 1 (`01_data` / đầu `FeatureFunnel.fit()`):** Dừng ngay với `FeatureSelectionError` nếu dữ liệu đầu vào có `< min_features` cột.
  2. **Lần 2 (cuối `02_features`, trước `03_models`):** Lưu `01_funnel_report.json` đầy đủ cả 9 tầng rồi dừng ngay với `FeatureSelectionError` nếu số đặc trưng sống sót `< min_features`.
