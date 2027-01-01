# Đặc tả Kỹ thuật: Giai đoạn 2 — Phễu Lọc Đặc trưng Hai Nhánh Chống Rò rỉ (v1.9 Dual-Branch Feature Selection Funnel)

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

Giai đoạn 2 (`02_features`) triển khai **kiến trúc Phễu Lọc Đặc trưng Hai Nhánh 7 tầng (`F0 -> F6`)** (`FeatureFunnel`), thay thế hoàn toàn phễu đơn nhánh 9 tầng cũ (`F1 -> F8`, `GBDTImportanceMixFilter`, `BarrierRegimeScorer`, cột `is_nan_*` và `bool_fill`).

Kiến trúc mới tách riêng ngay từ đầu ma trận `X` thành hai đường ống thuần nhất **`numeric`** và **`categorical`** để áp dụng đúng toán tử thống kê cho từng kiểu dữ liệu, sau đó hợp nhất tại **F5** và chốt tập đặc trưng tinh tuyển bằng **Miller-Madow JMI** ở **F6**:

- **Zero Look-Ahead Leakage (`RULE-1`):** Mọi trạng thái (`F0` phân loại nhánh, `F1_num` cận winsorize, `F1_cat` từ điển giá trị `Train`, thống kê `F2..F6`) chỉ được `fit()` duy nhất trên **`split.train`**. Giá trị `categorical` chưa từng gặp trên `Train` (unseen category ở `Cal-A`/`Cal-B`/`Val`/`OOS`) đều được chuyển thành `NaN`.
- **AutoML-First & Thuần Thống Kê (`RULE-8`):** Không phụ thuộc mô hình cây hay tuyến tính (không còn `GBDT Mix`); tự thích nghi công bằng giữa biến số liên tục và biến phân loại rời rạc nhờ rời rạc hóa giữ trạng thái `MISSING`, hiệu chỉnh sai số mẫu nhỏ **Miller-Madow**, **Symmetric Uncertainty (SU)** và kiểm định $\chi^2_{0.99}$.
- **Hợp đồng `float32` & ONNX Độc Lập (`RULE-2`):** Bên ngoài `FeatureFunnel`, `Segment.X` luôn giữ `NDArray[np.float32]`. `FeatureFunnel.transform()` cũng vệ sinh phòng thủ `±Inf -> NaN` (bổ sung cho `DataIngestion` ở Phase 01) để khớp bit tuyệt đối với `preprocessor.onnx` (Opset 17).
- **Kiểm định `min_features` 2 lần (Fail-Fast Stop):**
  1. **Lần 1 (`stages/data.py` sau `DataIngestion.load()`, và kiểm tra lặp lại ở đầu `FeatureFunnel.fit()`):** Nếu `n_initial < cfg.min_features` (mặc định `20`) $\to$ ném `FeatureSelectionError` và dừng pipeline ngay.
  2. **Lần 2 (cuối `02_features`, sau khi ghi `01_funnel_report.json` và `02_selected_features.json`, trước `03_models`):** Gọi `funnel.validate_min_features()`; nếu `len(selected_features_) < cfg.min_features` $\to$ ném `FeatureSelectionError`.
- **Chỉ chạy cho bài toán có giám sát:** Yêu cầu `dataset.task_type` khác `UNSUPERVISED` và `split.train.y is not None`.

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    Ing["Phase 01: DataIngestion\n±Inf -> NaN | bool/text -> mã nguyên rời rạc (float32)\nValidate #1: n_initial >= min_features"] --> F0["F0: TypeRouter (f0_router)\nfit trên Train: tách X -> X_num & X_cat"]

    F0 --> F1N["F1_num: NumericTriageFilter (f1_num)\nexclude_patterns · nan_ratio <= 0.60 · optional winsorize Clip"]
    F1N --> F2N["F2_num: NumericQualityFilter (f2_num)\nvariance (n_unique, top_freq, |CV|, peak_var)\n+ stationarity (unit-root AND gate + 4 opt-in gates)"]
    F2N --> F3N["F3_num: NumericICIRFilter (f3_num)\nRolling Rank IC · |ICIR| > 0.30 · sign · BH-FDR <= 0.05 · monotonic"]
    F3N --> F4N1["F4_num_spearman\nGreedy |Spearman rho| <= 0.90"]
    F4N1 --> F4N2["F4_num_dcor\nGreedy Fast AVL dCor <= 0.85"]
    F4N2 --> F4N3["F4_num_cluster\nAvg-linkage <= 0.30 · giữ top ceil(50%) theo MI_MM"]

    F0 --> F1C["F1_cat: CategoricalTriageFilter (f1_cat)\nexclude_patterns · nan_ratio <= 0.9999\nremap Train -> 0..K-1 (giữ NaN, unseen -> NaN), < 2 states -> drop"]
    F1C --> F2C["F2_cat (f2_cat)\nBỏ qua (skipped: categorical branch)"]
    F2C --> F3C["F3_cat (f3_cat)\nBỏ qua (skipped: categorical branch)"]
    F3C --> F4C["F4_cat_dedup: CategoricalDedupFilter\nGreedy SU <= 0.85 (xếp hạng theo MI_MM)"]

    F4N3 --> F5A["F5a: CrossBranchSUFilter (f5_cross_su)\nKhử trùng lặp chéo num x cat (SU <= 0.85)"]
    F4C --> F5A
    F5A --> F5B["F5b: RegimeSynergyFilter (f5_regime_synergy)\nRegime causal survival (h=1, chi2 0.99)\nOR synergy pair (top 30/branch)"]
    F5B --> F6["F6: JMIFeatureSelector (f6_jmi)\nGreedy Miller-Madow JMI <= max_features (50)\nGhi 14 FilterReports + 02_selected_features.json\nValidate #2: n_out >= min_features (20)"]
```

*(Nếu một nhánh cạn về `0` cột giữa chừng, chỉ các tầng còn lại của nhánh đó ghi `n_in=0, n_out=0, notes=("skipped: no features left",)` trong khi nhánh kia tiếp tục bình thường; chỉ khi cả hai nhánh đều về `0` cột thì `F5` và `F6` mới skip.)*

---

## 3. Cấu hình (Configuration Contract — 39 khóa)

Section `[features]` được định nghĩa bởi `FeaturesConfig(_Strict)` trong [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py). Toàn bộ khóa v1.8 cũ (`max_nan_ratio`, `max_features_ratio`, `synergy_top_ratio`, `regime_max_ratio`, `regime_mi_ir_min`, `regime_f3_max_ratio`, `gbdt_mix_*`) đã bị xóa và Pydantic (`extra="forbid"`) sẽ từ chối chúng ngay khi nạp config. Nếu `[features]` bị lược bỏ (`cfg.features is None`), Phase `02_features` được ghi `"status": "skipped"`.

| # | Khóa cấu hình | Kiểu dữ liệu | Mặc định | Ràng buộc & Vai trò |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `ic_horizons` | `dict[int, str]` | `{}` | Bắt buộc (không rỗng). Ánh xạ kỳ hạn (bars) $\to$ tên cột lợi suất tương lai trong `labels_aux` (**F3_num**, **F5b**). |
| 2 | `target_horizon` | `int \| None` | `None` | Bắt buộc; phải là một khóa của `ic_horizons` (**F3_num**, **F4_num**). |
| 3 | `price_col` | `str` | `"Close"` | Cột giá dùng ở Phase `01_data` để suy xuất `fwd_ret_h` còn thiếu. |
| 4 | `min_features` | `int` | `20` | `>= 1`. Ngưỡng dừng sớm 2 lần (Validate #1 & #2). |
| 5 | `max_features` | `int` | `50` | `>= 1`, `>= min_features`. Số đặc trưng tối đa giữ lại tại **F6 (JMI)**. |
| 6 | `exclude_patterns` | `list[str]` | `[]` | Danh sách chuỗi con loại trừ tên cột (`pattern in name`) ở **F1_num** và **F1_cat**. |
| 7 | `cat_max_unique` | `int` | `32` | `>= 2`. Số giá trị nguyên duy nhất tối đa trên `Train` để **F0** định tuyến vào nhánh `categorical`. |
| 8 | `num_max_nan_ratio` | `float` | `0.60` | `(0.0, 1.0]`. Ngưỡng tỷ lệ `NaN` tối đa ở **F1_num**. |
| 9 | `cat_max_nan_ratio` | `float` | `0.9999` | `(0.0, 1.0]`. Ngưỡng tỷ lệ khuyết tối đa ở **F1_cat** (bảo toàn cờ mẫu hình nến thưa `{1, NaN}`). |
| 10 | `winsorize_quantiles` | `tuple[float, float] \| None` | `None` | `0.0 < lo < hi < 1.0`. Cắt ngoại lai **F1_num** trên `Train` và biên dịch node `Clip` sang ONNX. |
| 11 | `max_top_freq_ratio` | `float` | `0.995` | `(0.0, 1.0]`. Tần suất tối đa của 1 giá trị đơn lẻ ở **F2_num**. |
| 12 | `min_cv` | `float` | `1e-6` | `>= 0.0`. Ngưỡng `\|CV\| = std / max(\|mean\|, 1e-12)` tối thiểu ở **F2_num**. |
| 13 | `min_unique_ratio` | `float` | `0.0` | `[0.0, 1.0]`. Ngưỡng `n_unique / n_valid` ở **F2_num** (chỉ áp khi `> 0.0` và `n_unique > 2`). |
| 14 | `max_peak_var_ratio` | `float \| None` | `None` | `> 0.0` (nếu đặt). Ngưỡng `P90(rolling_var) / full_var` ở **F2_num**. |
| 15 | `max_lag1_autocorr` | `float` | `0.995` | `(0.0, 1.0)`. Ngưỡng tự tương quan bậc 1 (cổng AND unit-root) ở **F2_num**. |
| 16 | `max_temporal_drift` | `float \| None` | `1.5` | `> 0.0` (nếu đặt). Ngưỡng độ trôi trung bình (cổng AND unit-root với `max_lag1_autocorr`) ở **F2_num**. |
| 17 | `stationarity_blocks` | `int` | `4` | `>= 2`. Số khối thời gian liên tiếp dùng tính `temporal_drift`, `block_std_ratio` (**F2_num**) và `block_sign_consistency` (**F3_num**). |
| 18 | `max_unconditional_drift` | `float \| None` | `None` | `> 0.0` (opt-in). Ngưỡng độ trôi trung bình độc lập với `lag1_autocorr` ở **F2_num**. |
| 19 | `max_block_std_ratio` | `float \| None` | `None` | `> 1.0` (opt-in). Ngưỡng tỷ số `max(std_block) / min(std_block)` ở **F2_num**. |
| 20 | `max_adjacent_equal_ratio` | `float \| None` | `None` | `(0.0, 1.0)` (opt-in). Lọc biến bậc thang / lịch theo tỷ lệ nến liền kề bằng nhau ở **F2_num**. |
| 21 | `max_temporal_eta2` | `float \| None` | `None` | `(0.0, 1.0)` (opt-in). Lọc biến time-proxy theo ANOVA $\eta^2$ ở **F2_num**. |
| 22 | `temporal_eta2_blocks` | `int` | `8` | `>= 2`. Số khối thời gian tính ANOVA $\eta^2$ ở **F2_num**. |
| 23 | `rolling_window` | `int` | `63` | `>= 2`. Cửa sổ cuộn (bars) dùng chung cho **F2_num**, **F3_num**, **F4_num_cluster**, **F5b**. |
| 24 | `icir_min` | `float` | `0.30` | Ngưỡng `\|ICIR(target_horizon)\| > icir_min` ở **F3_num**. |
| 25 | `fdr_alpha` | `float` | `0.05` | `(0.0, 0.05]`. Mức kiểm soát Benjamini-Hochberg FDR ở **F3_num**. |
| 26 | `monotonic_tolerance` | `float` | `0.05` | `>= 0.0`. Dung sai suy giảm đơn điệu `\|ICIR\|` qua các kỳ hạn $h \ge h_{\text{target}}$ ở **F3_num**. |
| 27 | `min_ic_sign_consistency` | `float \| None` | `None` | `(0.0, 1.0]` (opt-in). Tỷ lệ block thời gian tối thiểu cùng dấu IC ở **F3_num**. |
| 28 | `spearman_threshold` | `float` | `0.90` | `(0.0, 1.0]`. Ngưỡng `\|Spearman rho\|` tối đa ở **F4_num_spearman**. |
| 29 | `dcor_threshold` | `float` | `0.85` | `(0.0, 1.0]`. Ngưỡng Fast AVL Distance Correlation tối đa ở **F4_num_dcor**. |
| 30 | `cluster_distance` | `float` | `0.30` | `(0.0, 1.0)`. Ngưỡng cắt cây `fcluster(..., method="average")` ở **F4_num_cluster**. |
| 31 | `cluster_keep_ratio` | `float` | `0.50` | `(0.0, 1.0]`. Tỷ lệ giữ lại mỗi cụm: `max(1, ceil(cluster_keep_ratio * len(members)))` ở **F4_num_cluster**. |
| 32 | `cat_su_threshold` | `float` | `0.85` | `(0.0, 1.0]`. Ngưỡng Symmetric Uncertainty tối đa nội bộ nhánh categorical ở **F4_cat_dedup**. |
| 33 | `cross_su_threshold` | `float` | `0.85` | `(0.0, 1.0]`. Ngưỡng Symmetric Uncertainty chéo nhánh `num x cat` ở **F5a (`f5_cross_su`)**. |
| 34 | `cat_max_bins` | `int` | `32` | `>= 2`. Số mức hữu hạn tối đa khi rời rạc hóa nội bộ biến `categorical` ở **F4_cat_dedup** và **F5a**. |
| 35 | `mi_floor` | `float` | `0.0` | `>= 0.0`. Sàn MI hiệu chỉnh $\chi^2_{0.99}$ trong mỗi chế độ ở **F5b (`f5_regime_synergy`)**. |
| 36 | `min_surviving_regimes` | `int` | `1` | `[1, 3]`. Số chế độ tối thiểu vượt `mi_floor` (bị kẹp bởi `n_valid_regimes`) ở **F5b**. |
| 37 | `synergy_delta` | `float` | `0.01` | `>= 0.0`. Ngưỡng lợi ích hiệp đồng hiệu chỉnh $\chi^2_{0.99}$ (nats) ở **F5b**. |
| 38 | `synergy_top_k_per_branch` | `int` | `30` | `>= 2`. Số cột top theo `MI_MM` lấy từ **mỗi nhánh** để lập pool xét cặp Synergy ở **F5b**. |
| 39 | `jmi_cat_max_bins` | `int` | `16` | `>= 2`. Số mức hữu hạn tối đa cho biến `categorical` khi tính điểm tại **F6 (`f6_jmi`)**. |

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.1. Nền tảng rời rạc hóa & lý thuyết thông tin (`src/quantautoml/features/base/_binning.py`)

Dùng chung cho **F4_num_cluster**, **F4_cat_dedup**, **F5a**, **F5b**, và **F6**:

- **`quantile_bin_codes_with_missing(X, n_bins)`:** Chia giá trị hữu hạn trên `Train` thành `n_bins` quantile bins (`0..B-1`, gộp ngưỡng trùng); nếu cột có `NaN`/`±Inf`, gán chúng vào bin riêng `B` (`MISSING`, `n_per_col[j] = B + 1`) thay vì điền median. Cột toàn `NaN` có mã `0`, miền `1`.
- **`categorical_bin_codes(X, max_bins)`:** Ánh xạ giá trị hữu hạn sang mã nguyên `0..K-1`. Khi $K > \text{max\_bins}$, chỉ trong lúc tính điểm thống kê mới giữ `max_bins - 1` giá trị phổ biến nhất (hòa theo giá trị tăng dần) và gộp phần đuôi vào bin `OTHER = max_bins - 1`. Giá trị `NaN`/`±Inf` nhận bin riêng `n_finite` (`MISSING`). *(Dữ liệu thực xuất cho GBDT không bị gộp đuôi.)*
- **`contingency_mi(a, na, yc, nc)`:** Plug-in MI (nats) qua `np.bincount` (khớp bit với `sklearn.metrics.mutual_info_score`); trả `0.0` nếu `< 2` bin hoặc `< 2` lớp không rỗng.
- **`miller_madow_mi(a, na, yc, nc)`:** Khử thiên lệch số mức trên mẫu hữu hạn:
  $$I_{\text{MM}}(A; Y) = \max\!\left(0,\; I_{\text{plugin}}(A; Y) - \frac{(B_{\text{eff}} - 1)(C_{\text{eff}} - 1)}{2 N}\right)$$
- **`discrete_entropy(a, na)` & `symmetric_uncertainty(a, na, b, nb)`:**
  $$\text{SU}(A, B) = \begin{cases} 0.0, & H(A) + H(B) \le 10^{-12} \\ \text{clip}\!\left(\dfrac{2\, I_{\text{plugin}}(A; B)}{H(A) + H(B)},\; 0,\; 1\right), & \text{ngược lại} \end{cases}$$

### 4.2. Tầng F0 — `TypeRouter` (`f0_router`, `base/router.py`)

Chạy trên `Train` (`split.train.X`). Cột `j` (tên `name`) được định tuyến vào **`categorical`** nếu thỏa ít nhất 1 điều kiện:
1. `name in bool_columns_cast` hoặc `name in string_columns_encoded` (từ `IngestionReport`).
2. Trên `Train`, có ít nhất 1 giá trị hữu hạn (`valid = col[np.isfinite(col)]`, `valid.size > 0`), toàn bộ giá trị hữu hạn là số nguyên chính xác (`rounded = np.round(valid)`, `np.all(valid == rounded)`), **VÀ** `np.unique(rounded).size <= cfg.cat_max_unique` (`32`).

Các cột còn lại (bao gồm cột toàn `NaN` không nằm trong bool/string) đi vào nhánh **`numeric`**. F0 không loại cột nào và ghi `FilterReport(stage="f0_router", n_in=P, n_out=P, dropped={}, notes=(f"numeric={len(num_idx_)}", f"categorical={len(cat_idx_)}"))`.

### 4.3. Nhánh `numeric` (`src/quantautoml/features/numeric/`)

1. **`F1_num` — `NumericTriageFilter` (`f1_num`, `numeric/triage.py`):**
   - Loại cột có tên chứa bất kỳ chuỗi con nào trong `cfg.exclude_patterns`.
   - Loại cột toàn `NaN` hoặc `nan_ratio > cfg.num_max_nan_ratio` (`0.60`).
   - Khi `cfg.winsorize_quantiles = (q_lo, q_hi)` được bật: tính `(lo, hi)` trên các giá trị quan sát của từng cột sống sót (`observed.size >= 2`, hữu hạn, `hi > lo`), lưu `clip_bounds_[j] = (float(lo_f32), float(hi_f32))`. Trong `transform()`, cắt `np.clip(col, lo, hi)` và bảo toàn nguyên vẹn `NaN`. Không sinh cột `is_nan_*`.

2. **`F2_num` — `NumericQualityFilter` (`f2_num`, `numeric/quality.py`):**
   - Yêu cầu `n >= cfg.rolling_window` (nếu thiếu $\to$ `InvalidDataError`).
   - **Variance checks:** loại nếu toàn `NaN`, `n_unique < 2`, `top_freq_ratio > max_top_freq_ratio`, (`min_unique_ratio > 0` và `n_unique > 2` và `unique_ratio < min_unique_ratio`), `|CV| < min_cv`, hoặc (`max_peak_var_ratio is not None` và `P90(rolling_var) / full_var > max_peak_var_ratio`).
   - **Stationarity checks:** (1) opt-in `max_adjacent_equal_ratio` (biến bậc thang/lịch); (2) opt-in `max_unconditional_drift`; (3) cổng AND unit-root mặc định bật (`max_temporal_drift = 1.5`): loại nếu `lag1_autocorr > max_lag1_autocorr` (`0.995`) **VÀ** `temporal_drift > max_temporal_drift`; (4) opt-in `max_block_std_ratio`; (5) opt-in `max_temporal_eta2` (`temporal_eta2_blocks = 8`).

3. **`F3_num` — `NumericICIRFilter` (`f3_num`, `numeric/icir.py`):**
   - Yêu cầu `n >= 2 * cfg.rolling_window` và mọi cột trong `cfg.ic_horizons` tồn tại trong `labels_aux` trên `Train`.
   - Tính ma trận Rolling Rank IC không chồng lấn (`calc_rolling_ic_matrix`), `mean_ic[h]`, `ICIR[h]`, và p-value t-test 1 mẫu hai phía tại `target_horizon`.
   - Bắt buộc qua tất cả các cổng: `|ICIR(h_target)| > icir_min` (`0.30`), đồng nhất dấu `mean_ic` qua các kỳ hạn, `apply_fdr_correction(p_vals, fdr_alpha)` (`fdr_alpha <= 0.05`), suy giảm đơn điệu `|ICIR(h_k)| >= |ICIR(h_{k+1})| - monotonic_tolerance` với $h_k \ge h_{\text{target}}$, và (opt-in) `min_ic_sign_consistency` theo `stationarity_blocks`.
   - Xuất `icir_` và `rank_ic_` qua `FitContext` để `F4_num` tái sử dụng (không còn nhánh cứu `barrier_regime`).

4. **`F4_num` (`numeric/redundancy.py`) — 3 tầng tuần tự:**
   - **`SpearmanCollinearityFilter` (`f4_num_spearman`):** Vector hóa `|Spearman rho|` bằng `rankdata` + tích ma trận cho cột không có `NaN` (fallback theo cặp `calc_rank_ic` khi có `NaN`). Sắp xếp theo `(-|ICIR|, -|Rank IC|, j)` và loại tham lam nếu `|rho| > spearman_threshold` (`0.90`).
   - **`DCorCollinearityFilter` (`f4_num_dcor`):** Chạy sau Spearman; sắp xếp theo `(-|ICIR|, -|Rank IC|, j)` và loại tham lam nếu `fast_dcor(x_j, x_k) > dcor_threshold` (`0.85`) bằng AVL $O(N \log N)$.
   - **`ICBehaviorClusterFilter` (`f4_num_cluster`):** Khoảng cách $d_{ij} = 1 - |\text{Pearson}(\text{RollingIC}_i, \text{RollingIC}_j)|$ (`< 3` cửa sổ chung hoặc phương sai `0` $\implies d_{ij} = 1.0$), phân cụm `linkage(..., method="average")` và cắt `fcluster(..., t=cluster_distance, criterion="distance")` (`0.30`). Chấm `MI_MM` trên `y != -1` (`_NUM_MI_BINS = 10`, giữ `MISSING` bin). Trong mỗi cụm kích thước $m$, giữ **top $k = \max(1, \lceil \text{cluster\_keep\_ratio} \times m \rceil)$** (`cluster_keep_ratio = 0.50`) theo `(-mi_mm, -|ICIR|, j)`, rồi khôi phục thứ tự cột gốc.

### 4.4. Nhánh `categorical` (`src/quantautoml/features/categorical/`)

1. **`F1_cat` — `CategoricalTriageFilter` (`f1_cat`, `categorical/triage.py`):**
   - Loại cột khớp `cfg.exclude_patterns`.
   - Tính `missing_mask = ~np.isfinite(X)`; loại cột toàn khuyết hoặc `nan_ratio > cfg.cat_max_nan_ratio` (`0.9999`).
   - Làm tròn giá trị hữu hạn về `np.float32`, chuẩn hóa `-0.0` $\to$ `+0.0`, lấy mảng tăng dần `train_vals = np.unique(rounded)`.
   - Số trạng thái hiệu dụng $S_{\text{eff}} = |\text{train\_vals}| + \mathbb{1}[\text{has\_missing\_on\_train}]$; nếu $S_{\text{eff}} < 2$, loại (`"constant (< 2 effective states)"`).
   - Lưu `vocab_[j] = tuple(float(v) for v in train_vals)`. Trong `transform()`, khớp chính xác từng giá trị `float32` với `train_vals` $\to$ `float32(0..K-1)`; `NaN`, `±Inf` và mọi giá trị hữu hạn **chưa từng thấy trên Train** $\to$ `np.float32(np.nan)`.

2. **`F2_cat` (`f2_cat`) & `F3_cat` (`f3_cat`):** Bỏ qua hoàn toàn, ghi `FilterReport(..., n_in=k, n_out=k, dropped={}, notes=("skipped: categorical branch",))` (hoặc `"skipped: no features left"` nếu `k == 0`).

3. **`F4_cat_dedup` — `CategoricalDedupFilter` (`f4_cat_dedup`, `categorical/dedup.py`):**
   - Rời rạc hóa nội bộ bằng `categorical_bin_codes(..., max_bins=cfg.cat_max_bins)` trên `y != -1`.
   - Xếp hạng theo `(-miller_madow_mi, j)` và duyệt tham lam: loại nếu tồn tại cột đã giữ có `symmetric_uncertainty > cfg.cat_su_threshold` (`0.85`). Khôi phục thứ tự cột gốc.

### 4.5. Hợp nhất & chọn chốt (`src/quantautoml/features/merged/`)

Ghép ngang `X_merged = [X_num_out | X_cat_out]` cùng cờ `is_categorical: tuple[bool, ...]`.

1. **`F5a` — `CrossBranchSUFilter` (`f5_cross_su`, `merged/merge_synergy.py`):**
   - Nếu chỉ còn 1 nhánh hoạt động (0 cột ở nhánh kia): pass-through với ghi chú `"single branch active"`.
   - Rời rạc hóa `numeric` (`_CROSS_SU_NUM_BINS = 10` quantile + `MISSING`) và `categorical` (`cat_max_bins = 32` + `MISSING`) trên `y != -1`.
   - Xếp hạng toàn bộ cột theo `(-mi_mm, j)`; chỉ kiểm tra `symmetric_uncertainty` với các cột đã giữ thuộc **nhánh đối diện** (`is_cat[k] != is_cat[cand]`). Loại nếu `SU > cfg.cross_su_threshold` (`0.85`).

2. **`F5b` — `RegimeSynergyFilter` (`f5_regime_synergy`, `merged/merge_synergy.py`):**
   - Nếu `1` thiếu khỏi `cfg.ic_horizons` hoặc `labels_aux`: pass-through với ghi chú `"skipped: h=1 missing from ic_horizons/labels_aux"`.
   - Phân chế độ nhân quả `label_regimes(ret_h1, window=rolling_window, band=0.5)` (`Bull=+1`, `Bear=-1`, `Sideways=0`), dùng chặt `ret_h1[:t]` (dịch 1 nến).
   - Rời rạc hóa trên `y != -1`: `numeric` dùng `_REGIME_NUM_BINS = 5` quantile (+ `MISSING`), `categorical` dùng `_REGIME_CAT_MAX_BINS = 10` (+ `MISSING`).
   - **Cổng Regime Causal Survival:** với mỗi chế độ có `cnt >= 50` (`_MIN_REGIME_SAMPLES`), tính:
     $$\text{MI}_{\text{corr}}(X_j, Y \mid r) = \max\!\left(0,\; I_{\text{plugin}}(X_j; Y \mid r) - \frac{\chi^2_{0.99}(\text{df})}{2 n_r}\right), \quad \text{df} = (B_{\text{eff}} - 1)(C_{\text{eff}} - 1)$$
     Đếm số chế độ thỏa $\text{MI}_{\text{corr}} > \text{mi\_floor}$ (`0.0`); đạt nếu $\ge \min(\text{min\_surviving\_regimes}, n_{\text{valid\_regimes}})$ (mặc định `min_surviving_regimes = 1`; nếu không có chế độ nào đủ 50 mẫu thì giữ toàn bộ).
   - **Cổng Cross-Type & Intra-Type Synergy:** chọn pool cân bằng gồm top `synergy_top_k_per_branch` (`30`) cột `numeric` + top `synergy_top_k_per_branch` (`30`) cột `categorical` theo `mi_mm`. Với mọi cặp $(i, j)$ trong pool, nếu:
     $$I_{\text{plugin}}(X_i, X_j; Y) - I_{\text{plugin}}(X_i; Y) - I_{\text{plugin}}(X_j; Y) - \frac{\chi^2_{0.99}(\text{df}_{ij})}{2 N} > \text{synergy\_delta} \; (0.01)$$
     với $\text{df}_{ij} = (B_i - 1)(B_j - 1)(C - 1)$, thì cả $i, j$ được bảo vệ (`synergy_pairs_`).
   - **Quy tắc sống sót:** qua cổng Regime Causal Survival **HOẶC** nằm trong ít nhất 1 cặp Synergy.

3. **`F6` — `JMIFeatureSelector` (`f6_jmi`, `merged/jmi.py`):**
   - Rời rạc hóa trên `y != -1`: `numeric` (`_JMI_NUM_BINS = 10` quantile + `MISSING`), `categorical` (`jmi_cat_max_bins = 16` + `MISSING`).
   - Chọn tham lam `target_k = min(p, cfg.max_features)` (`50`): bước 1 chọn `argmax I_MM(f; Y)`; bước $k$ cộng dồn `score[f] += I_MM(joint(f, s_{k-1}); Y)` và chọn `(-score[f], -marginal[f], j)`.
   - Lưu thứ tự chọn vào `selected_order_`, khôi phục thứ tự cột gốc trong `output_names_` và `transform()`.

---

## 5. Data Contracts & Artifacts

### 5.1. Data Contracts trong bộ nhớ

- `FitContext` (`src/quantautoml/features/base/filter.py`): `feature_names`, `labels_aux`, `task_type`, `n_classes`, `is_categorical`, `icir_scores`, `rank_ic_scores`, `bool_columns`, `string_columns`.
- `FilterReport` (`src/quantautoml/common/types.py`): `stage: str`, `n_in: int`, `n_out: int`, `dropped: dict[str, str]`, `notes: tuple[str, ...] = ()`.
- `PreprocessorSpec` (`src/quantautoml/common/types.py`): `n_in: int`, `final_idx: tuple[int, ...]`, `output_names: tuple[str, ...]`, `clip_bounds: tuple[tuple[int, float, float], ...] = ()`, `cat_remap: tuple[tuple[int, tuple[float, ...]], ...] = ()`, `categorical_output_idx: tuple[int, ...] = ()`.

### 5.2. Artifacts xuất ra đĩa (`runs/<run>/02_features/`)

| Đường dẫn Artifact | Nội dung |
| :--- | :--- |
| `02_features/01_funnel_report.json` | Danh sách đúng **14** đối tượng `FilterReport` theo thứ tự cố định `REPORT_ORDER`: `f0_router` $\to$ `f1_num` $\to$ `f2_num` $\to$ `f3_num` $\to$ `f4_num_spearman` $\to$ `f4_num_dcor` $\to$ `f4_num_cluster` $\to$ `f1_cat` $\to$ `f2_cat` $\to$ `f3_cat` $\to$ `f4_cat_dedup` $\to$ `f5_cross_su` $\to$ `f5_regime_synergy` $\to$ `f6_jmi`. |
| `02_features/02_selected_features.json` | Object JSON gồm đúng 3 khóa: `{"selected_features": [...], "numeric_features": [...], "categorical_features": [...]}`. |

---

## 6. Invariants, Hard Gates & Exceptions

| Quy tắc / Ngoại lệ | Cơ chế thực thi trong mã nguồn | Hành vi khi vi phạm |
| :--- | :--- | :--- |
| **RULE-1 (Zero Look-Ahead Leakage)** | `_check_train_index(split)` trong `FeatureFunnel.fit()` xác minh `split.train.index` tăng nghiêm ngặt và không giao với `val`/`oos`/`cal_a`/`cal_b`. Mọi vocab/bounds/ngưỡng chỉ fit trên `Train`; unseen category ở `Cal/Val/OOS` $\to$ `NaN`. | Ném `DataLeakageError`. |
| **Dual `min_features` Gate** | Validate #1 tại `stages/data.py` và đầu `FeatureFunnel.fit()`; Validate #2 tại `FeatureFunnel.validate_min_features()` sau khi ghi JSON report. | Ném `FeatureSelectionError`. |
| **Float32 Contract** | `TypeRouter` và `BaseFeatureFilter` bắt buộc `X.dtype == np.float32`, đầu ra 2-D `float32` khớp `len(output_names_)`. | Ném `InvalidDataError` (`fit`) / `FeatureSelectionError` (`transform`). |
| **ONNX Parity (`RULE-2`)** | `FeatureFunnel.transform()` vệ sinh `±Inf -> NaN` rồi chạy `F0 -> F1..F4 -> F5 -> F6`; `PreprocessorSpec` biên dịch trực tiếp thành `preprocessor.onnx` Opset 17 (khớp bit). | Test đối chiếu bit `test_preprocessor_onnx.py`. |
| **Supervised & Window Guards** | Bài toán phải có nhãn; `F2_num` cần `n >= rolling_window`; `F3_num` và `F4_num_cluster` cần `n >= 2 * rolling_window`; đủ `ic_horizons` trong `labels_aux`. | Ném `InvalidDataError`. |

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### Mã nguồn
- [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py) — `FeaturesConfig` (39 khóa v1.9)
- [`src/quantautoml/common/types.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/types.py) — `FilterReport`, `PreprocessorSpec`
- [`src/quantautoml/features/__init__.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/__init__.py) — Public exports
- [`src/quantautoml/features/funnel.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/funnel.py) — `FeatureFunnel`, `REPORT_ORDER`, `_preprocessor_spec`, `_check_train_index`
- [`src/quantautoml/features/base/filter.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/base/filter.py) — `FitContext`, `BaseFeatureFilter`
- [`src/quantautoml/features/base/_binning.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/base/_binning.py) — `quantile_bin_codes_with_missing`, `categorical_bin_codes`, `contingency_mi`, `miller_madow_mi`, `discrete_entropy`, `symmetric_uncertainty`
- [`src/quantautoml/features/base/router.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/base/router.py) — `TypeRouter` (F0)
- [`src/quantautoml/features/numeric/triage.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/numeric/triage.py) — `NumericTriageFilter` (`f1_num`)
- [`src/quantautoml/features/numeric/quality.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/numeric/quality.py) — `NumericQualityFilter` (`f2_num`)
- [`src/quantautoml/features/numeric/icir.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/numeric/icir.py) — `NumericICIRFilter` (`f3_num`)
- [`src/quantautoml/features/numeric/redundancy.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/numeric/redundancy.py) — `fast_dcor`, `ic_behavior_distance`, `SpearmanCollinearityFilter`, `DCorCollinearityFilter`, `ICBehaviorClusterFilter` (`f4_num_*`)
- [`src/quantautoml/features/categorical/triage.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/categorical/triage.py) — `CategoricalTriageFilter` (`f1_cat`)
- [`src/quantautoml/features/categorical/dedup.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/categorical/dedup.py) — `CategoricalDedupFilter` (`f4_cat_dedup`)
- [`src/quantautoml/features/merged/merge_synergy.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/merged/merge_synergy.py) — `label_regimes`, `CrossBranchSUFilter` (`f5_cross_su`), `RegimeSynergyFilter` (`f5_regime_synergy`)
- [`src/quantautoml/features/merged/jmi.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/features/merged/jmi.py) — `JMIFeatureSelector` (`f6_jmi`)
- [`src/quantautoml/stages/features.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/stages/features.py) — `run_features_stage` (ghi 2 artifact JSON và gọi `validate_min_features()`)

### Kiểm thử
- **Unit tests:**
  - [`tests/unit/test_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_config.py)
  - [`tests/unit/test_features_base.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_features_base.py)
  - [`tests/unit/test_binning.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_binning.py)
  - [`tests/unit/test_router.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_router.py)
  - [`tests/unit/test_numeric_stages.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_numeric_stages.py)
  - [`tests/unit/test_numeric_redundancy.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_numeric_redundancy.py)
  - [`tests/unit/test_categorical_stages.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_categorical_stages.py)
  - [`tests/unit/test_merged_stages.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_merged_stages.py)
  - [`tests/unit/test_funnel.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_funnel.py)
  - [`tests/unit/test_preprocessor_spec.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_preprocessor_spec.py)
  - [`tests/unit/test_preprocessor_onnx.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_preprocessor_onnx.py)
- **Integration tests:**
  - [`tests/integration/test_zero_leakage_funnel.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_zero_leakage_funnel.py)
