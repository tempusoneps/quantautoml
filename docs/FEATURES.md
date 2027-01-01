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
