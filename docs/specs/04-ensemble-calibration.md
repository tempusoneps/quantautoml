# Đặc tả Kỹ thuật: Ensemble Optimization & Probability Calibration (Phase 04)

Tài liệu này đặc tả chi tiết giai đoạn **04_ensemble** của pipeline **Quant AutoML**, bao gồm tối ưu hóa trọng số lồi khả vi $C^2$ (Smooth SLSQP), ước lượng phân phối trọng số bằng Moving Block Bootstrap & Shrinkage, cổng kiểm định Hurdle (RULE-05), hiệu chuẩn xác suất bảo toàn thứ hạng bằng Temperature Scaling (RULE-03), và đo lường Expected Calibration Error (ECE).

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

### Mục tiêu
1. **Kết hợp đa mô hình an toàn (Convex Ensemble):** Tìm vector trọng số $w \in \Delta^{K-1}$ tối đa hóa tương quan thứ hạng (Rank IC) thông qua hàm mục tiêu thay thế khả vi $C^2$ (Pearson trên dữ liệu đã Rank-Transform) bằng thuật toán `SLSQP`.
2. **Chống quá khớp trọng số & Đánh giá Out-of-Bag:** Sử dụng **Moving Block Bootstrap** (bảo toàn tương quan chuỗi thời gian) kết hợp trung vị (median), co rút (shrinkage) về trọng số đều $1/K$, và kiểm định **Hurdle +5% IC Sharpe** (RULE-05) trên dự đoán **Out-of-Bag (OOB)** để tránh thiên lệch lạc quan trong mẫu (in-sample optimism bias).
3. **Hiệu chuẩn xác suất bảo toàn thứ hạng (Rank-Invariant Calibration):** Áp dụng **Temperature Scaling** ($T > 0$) để tối thiểu hóa Negative Log-Likelihood (NLL) và cải thiện ECE mà vẫn đảm bảo 100% tính bất biến thứ hạng (RULE-03).

### Phân vai tập dữ liệu Cal-A và Cal-B trong mã nguồn hiện tại
> [!IMPORTANT]
> Trong triển khai hiện tại của [`pipeline.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py#L258-L296), thứ tự thời gian giữa hai tập hiệu chuẩn được sử dụng như sau:
> - **`Cal-A`** (lát cắt thời gian sớm hơn): Dùng để **tối ưu trọng số Ensemble** (`BootstrapShrinkageEngine.fit`).
> - **`Cal-B`** (lát cắt thời gian muộn hơn, gần `Val`/`OOS` nhất): Dùng để **hiệu chuẩn xác suất Temperature Scaling** (`TemperatureCalibrator.fit`) sau khi đã áp dụng trọng số từ `Cal-A`.
>
> Thiết kế này đảm bảo thứ tự nhân quả: trọng số kết hợp mô hình được chốt trên `Cal-A`, sau đó tổ hợp dự đoán của ensemble mới được đưa vào `Cal-B` độc lập để fit nhiệt độ $T$, tuyệt đối không rò rỉ giữa bước tối ưu trọng số và bước hiệu chuẩn xác suất.

### Phạm vi kích hoạt trong Pipeline
Phase `04_ensemble` chỉ chạy khi đồng thời thỏa mãn:
- `cfg.ensemble is not None` và `tuning_result is not None` (Phase `03_models` đã hoàn tất).
- Có đủ cặp segment `cal_a` và `cal_b` kèm nhãn `y` (từ chế độ `STATIC_5WAY` hoặc trích xuất true-OOF từ `OOF_ASSISTED`). Nếu không đủ điều kiện, phase được ghi nhận `"status": "skipped"` trong `00_run_manifest.json` và thư mục `04_ensemble/` không được tạo.

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    Start["Đầu vào: split, funnel, tuning_result, cfg.ensemble"] --> CheckMode{"Chế độ chia dữ liệu?"}

    CheckMode -->|"STATIC_5WAY (cal_a & cal_b tồn tại)"| StaticSeg["Transform cal_a, cal_b qua funnel; dùng tuning_result.tuned_candidates"]
    CheckMode -->|"OOF_ASSISTED (len(oof_folds) >= 2)"| OofFit["Lấy fold[-2] cho Cal-A, fold[-1] cho Cal-B; _fit_oof_candidates() huấn luyện clone trên tr_a, tr_b"]

    StaticSeg --> PredA["Thu thập điểm xếp hạng trên Cal-A: _get_candidate_scores() -> shape (N_A, K)"]
    OofFit --> PredA

    PredA --> Boot["BootstrapShrinkageEngine.fit(cal_a_preds, cal_a.y)"]
    Boot --> MBB["Moving Block Bootstrap (n_bootstrap lần): SmoothSLSQPOptimizer.optimize() + tích lũy OOB preds"]
    MBB --> Shrink["Trung vị trọng số raw_med -> chuẩn hóa -> Shrinkage (1-lam)*raw_med + lam*(1/K)"]
    Shrink --> Hurdle{"Kiểm định OOB Hurdle (RULE-05): hurdle_achieved >= hurdle_ratio?"}

    Hurdle -->|"Đạt (is_ensemble_accepted=True)"| KeepW["weights = shrunk_weights"]
    Hurdle -->|"Không đạt (Fallback)"| FallbackW["Fallback: Single Best (one-hot) nếu best_single >= equal, ngược lại 1/K"]

    KeepW --> ReportEns["Ghi 04_ensemble/01_ensemble_report.json"]
    FallbackW --> ReportEns

    ReportEns --> CombB["Kết hợp dự đoán trên Cal-B bằng weights (probs [N_B, C] cho Multiclass; scores [N_B] cho Binary)"]
    CombB --> TempFit["TemperatureCalibrator.fit(cal_b_comb, cal_b.y): tối ưu T trong [0.01, 10.0] theo NLL"]
    TempFit --> Verify["Tính uncalibrated_ece, calibrated_ece (calc_ece) & verify_rank_invariance()"]
    Verify --> ReportCal["Ghi 04_ensemble/02_calibration_report.json"]
    ReportCal --> NextPhase["Chuyển sang Phase 05_packaging (tùy chọn refit_on_train_cal nếu STATIC_5WAY)"]
```

---

## 3. Cấu hình (Configuration Contract)

### 3.1. Bảng tham số `EnsembleConfig` (`[ensemble]` trong `config.toml`)
Định nghĩa tại [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py#L149-L165), kế thừa `_Strict` (`frozen=True, extra="forbid"`):

| Khóa cấu hình | Kiểu dữ liệu | Mặc định | Ràng buộc (Pydantic) | Mô tả & Vai trò |
| :--- | :--- | :--- | :--- | :--- |
| `min_weight` | `float` | `0.05` | `ge=0.0, le=1.0`, `< max_weight` | Cận dưới trọng số cho mỗi mô hình trong SLSQP. |
| `max_weight` | `float` | `0.60` | `gt=0.0, le=1.0`, `> min_weight` | Cận trên trọng số cho mỗi mô hình trong SLSQP. |
| `n_bootstrap` | `int` | `200` | `ge=10` | Số lần lặp Moving Block Bootstrap trên `Cal-A`. |
| `bootstrap_sample_ratio` | `float` | `0.80` | `gt=0.0, le=1.0` | Tỷ lệ kích thước mẫu con mỗi lần bootstrap (`max(int(N * ratio), 10)`). |
| `bootstrap_block_size` | `int` | `20` | `ge=1` | Độ dài mỗi khối liên tiếp (bars) trong Moving Block Bootstrap. |
| `shrinkage_factor` | `float` | `0.10` | `ge=0.0, le=1.0` | Hệ số co rút $\lambda$ kéo trọng số trung vị về trọng số đều $1/K$. |
| `hurdle_ratio` | `float` | `0.05` | `ge=0.0` | Ngưỡng vượt trội tối thiểu về IC Sharpe (+5%) so với baseline (RULE-05). |
| `max_ece_threshold` | `float` | `0.05` | `gt=0.0, le=1.0` | Ngưỡng tham chiếu ECE tối đa chấp nhận được cho calibration. *(Lưu ý: được validate ở tầng config; `TemperatureCalibrator` hiện ghi nhận `uncalibrated_ece` và `calibrated_ece` vào báo cáo mà không ném ngoại lệ chặn pipeline theo ngưỡng này.)* |
| `ic_window` | `int \| None` | `None` | `ge=20` (khi khác `None`) | Độ dài cửa sổ rolling IC để tính IC Sharpe; `None` kích hoạt chế độ tự thích ứng. |
| `random_state` | `int` | `42` | — | Seed cho `np.random.default_rng`, `SmoothSLSQPOptimizer` và `TemperatureCalibrator`. |

**Cross-field validator:** `_weights_consistency` bắt buộc `min_weight < max_weight` (nghiêm ngặt), nếu không sẽ raise `ValidationError`.

### 3.2. Tham số liên quan từ `ModelsConfig` ảnh hưởng ranh giới Phase 04 $\to$ Phase 05
- `models.refit_on_train_cal: bool = False` ([`config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py#L135)): Tùy chọn opt-in. Khi đặt `True` ở chế độ `STATIC_5WAY`, sau khi siêu tham số (Phase 03), trọng số ensemble (`Cal-A`) và nhiệt độ calibration (`Cal-B`) đã được **khóa cứng**, đầu Phase 05 sẽ huấn luyện lại các clone mô hình trên `Train + Cal-A + Cal-B` trước khi xuất ONNX, vẫn giữ `Val` và `OOS` hoàn toàn nguyên vẹn.

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.1. Chuẩn bị phân mảnh `Cal-A` / `Cal-B` và xử lý `OOF_ASSISTED`
Trong [`run_pipeline()`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py#L197-L251):
- **Chế độ `STATIC_5WAY`** (`split.cal_a is not None and split.cal_b is not None`):
  - Biến đổi `split.cal_a` và `split.cal_b` qua `funnel.transform(...)` (nếu có `funnel`).
  - Dùng trực tiếp `tuning_result.tuned_candidates` (đã fit trên `Train`) cho cả `Cal-A` và `Cal-B`.
- **Chế độ `OOF_ASSISTED`** (`split.oof_folds is not None and len(split.oof_folds) >= 2`):
  - Lấy 2 fold cuối của chuỗi walk-forward trên `Train`:
    - `tr_a, cal_a_idx = split.oof_folds[-2]`
    - `tr_b, cal_b_idx = split.oof_folds[-1]`
  - Gọi [`_fit_oof_candidates()`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py#L500-L521) để tạo bản sao mới (`create_candidate(...)`) với `best_params` của từng ứng viên và fit **riêng biệt** trên `tr_a` (cho `cal_a_cands`) và `tr_b` (cho `cal_b_cands`).
  - **Cam kết chống rò rỉ (RULE-01):** Tuyệt đối không dùng mô hình đã refit trên toàn bộ `Train` để dự đoán lên `cal_a_idx` hay `cal_b_idx`.
  - Tạo hai `Segment` tương ứng từ `train_transformed[cal_a_idx]` và `train_transformed[cal_b_idx]`.
- **Thu thập đầu vào dự đoán:**
  - Trên `Cal-A`: `_get_candidate_scores(cand, cal_a_seg.X, task_type)` gọi `cand.fitted_model.predict(X).astype(np.float32)` tạo ma trận `cal_a_preds` kích thước $(N_A, K)$.
  - Trên `Cal-B`:
    - Nếu `MULTICLASS_CLASSIFICATION`: gọi `_get_candidate_probs(...)` lấy xác suất $(N_B, C)$ từng mô hình và tổ hợp tuyến tính $\sum_{k=1}^K w_k P^{(k)}$ với `dtype=np.float32`.
    - Ngược lại (`BINARY_CLASSIFICATION`): lấy điểm xếp hạng $(N_B, K)$ qua `_get_candidate_scores(...)` và nhân ma trận `(cal_b_preds @ weights_arr).astype(np.float32)`.

### 4.2. Tối ưu lồi khả vi $C^2$ — `SmoothSLSQPOptimizer`
Triển khai tại [`src/quantautoml/ensemble/slsqp.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/slsqp.py#L13-L156):

1. **Kiểm tra đầu vào & Trường hợp biên:**
   - Yêu cầu `predictions` là mảng 2D `(N, K)`, không rỗng, khớp số dòng với `y_true`.
   - Nếu $K = 1$: trả ngay `np.array([1.0], dtype=np.float32)`.
   - Định nghĩa vector dự phòng `equal_w = np.full(K, 1.0 / K, dtype=np.float32)`.
2. **Rank-Transformation sang $[0, 1]$ (RULE-04):**
   $$\tilde{y} = \frac{\text{rankdata}(y, \text{method}=\text{"average"})}{N}, \qquad \tilde{M}_{:,j} = \frac{\text{rankdata}(\hat{y}_{:,j}, \text{method}=\text{"average"})}{N}$$
3. **Chuẩn hóa tâm & Ma trận hiệp phương sai:**
   - $\tilde{y}_c = \tilde{y} - \bar{\tilde{y}}$, $\sigma_y = \text{std}(\tilde{y}_c)$. Nếu $\sigma_y < 10^{-9}$ $\to$ trả `equal_w`.
   - $\tilde{M}_c = \tilde{M} - \bar{\tilde{M}}$ theo từng cột. Nếu mọi cột có $\text{std} < 10^{-9}$ $\to$ trả `equal_w`.
   - Vector hiệp phương sai $c = \frac{1}{N} \tilde{M}_c^\top \tilde{y}_c \in \mathbb{R}^K$, ma trận hiệp phương sai $\Sigma = \frac{1}{N} \tilde{M}_c^\top \tilde{M}_c \in \mathbb{R}^{K \times K}$.
4. **Hàm mục tiêu khả vi $C^2$ và Đạo hàm giải tích (Analytical Jacobian):**
   Với $\epsilon = 10^{-12}$, $v(w) = w^\top \Sigma w + \epsilon$, $s(w) = \sqrt{v(w)}$:
   $$f(w) = -\frac{w^\top c}{\sigma_y \cdot s(w)}$$
   $$\nabla_w f(w) = -\frac{1}{\sigma_y} \left( \frac{c}{s(w)} - \frac{(w^\top c)(\Sigma w)}{s(w)^3} \right)$$
5. **Ràng buộc & Kiểm tra khả thi cận (Feasibility Guard):**
   - Để tránh tập khả thi rỗng khi $K$ nhỏ hoặc lớn:
     - `lb = min(self.min_weight, 0.999 / K)`
     - `ub = max(self.max_weight, 1.001 / K)`
     - Nếu `lb > ub`: đặt lại `(lb, ub) = (0.0, 1.0)`.
   - Ràng buộc đẳng thức: $\sum_{k=1}^K w_k - 1 = 0$ (Jacobian toàn $1$).
   - Khởi tạo $w_0 = [1/K, \dots, 1/K]$ (`float64`), giải bằng `scipy.optimize.minimize(..., method="SLSQP", options={"maxiter": 200, "ftol": 1e-9})`.
   - **An toàn hội tụ:** Nếu `not res.success`, chứa `NaN`, hoặc có ngoại lệ $\to$ trả về `equal_w`. Ngược lại, clip vào `[lb, ub]`, chuẩn hóa tổng bằng $1.0$, ép kiểu `np.float32`.

### 4.3. Moving Block Bootstrap, Shrinkage & OOB Hurdle Gate — `BootstrapShrinkageEngine`
Triển khai tại [`src/quantautoml/ensemble/bootstrap.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/bootstrap.py#L87-L266):

1. **Giải quyết cửa sổ Rolling IC (`_resolve_ic_window`):**
   - Nếu `ic_window is None`: $w = \max(10, \min(500, \lfloor N / 10 \rfloor))$.
   - Nếu `ic_window` được chỉ định (phải $\ge 3$): $w = \min(\text{ic\_window}, \max(10, \lfloor N / 4 \rfloor))$ để đảm bảo `std(ddof=1)` không ước lượng trên quá ít cửa sổ.
   - Nếu $\lfloor N / w \rfloor < 2$: hạ về $w = \max(3, \lfloor N / 2 \rfloor)$.
2. **Tính IC Sharpe cho một chuỗi dự đoán (`_calc_series_ic_sharpe`):**
   - Tính chuỗi `calc_rolling_ic(pred, target, window=w)` và lọc các phần tử không `NaN`.
   - Nếu số cửa sổ hợp lệ $< 2$, hoặc chuỗi hằng (`ptp == 0`), hoặc `std(ddof=1) <= 1e-12`, hoặc `calc_ic_sharpe` trả về `NaN`: fallback về `calc_rank_ic(pred, target)[0]`.
3. **Trường hợp $K = 1$:**
   - Trả ngay `EnsembleWeightsResult` với `weights=[1.0]`, `is_ensemble_accepted=True`, `hurdle_ratio_achieved=0.0`, `fallback_reason=None`.
4. **Moving Block Bootstrap (`_sample_block_indices`):**
   - Kích thước mẫu con: `subsample_size = min(max(int(N * bootstrap_sample_ratio), 10), N)`.
   - Độ dài khối hiệu lực: $b = \max(1, \min(\text{block\_size}, \text{subsample\_size}, N))$.
   - Với mỗi vòng lặp $m \in \{0, \dots, n_{\text{bootstrap}}-1\}$:
     - Chọn ngẫu nhiên $\lceil \text{subsample\_size} / b \rceil$ điểm bắt đầu trong $[0, N - b]$, ghép các khối liên tiếp và cắt đúng `subsample_size` chỉ số `idx`.
     - Giải $w^{(m)} = \text{SmoothSLSQPOptimizer.optimize}(\text{preds}[\text{idx}], \text{target}[\text{idx}])$.
     - Ghi nhận dự đoán **Out-of-Bag (OOB)** cho các chỉ số không nằm trong `idx`:
       $$\text{oob\_sum}[i] \mathrel{+}= \text{preds}[i] \cdot w^{(m)}, \qquad \text{oob\_cnt}[i] \mathrel{+}= 1$$
5. **Tổng hợp Trung vị & Shrinkage:**
   - `raw_med = np.median(weights_matrix, axis=0)`, chuẩn hóa tổng bằng $1$ (hoặc $1/K$ nếu tổng $\le 0$).
   - `boot_std = np.std(weights_matrix, axis=0)`.
   - Co rút về trọng số đều với $\lambda = \text{shrinkage\_factor}$:
     $$w_{\text{shrunk}} = \frac{(1 - \lambda) w_{\text{raw\_med}} + \lambda \cdot \mathbf{1}/K}{\sum_k \left[(1 - \lambda) w_{\text{raw\_med}, k} + \lambda / K\right]}$$
6. **Kiểm định OOB Hurdle Gate (RULE-05):**
   - Tính `single_scores` (dùng `single_model_scores` truyền vào nếu đủ độ dài $K$, ngược lại tính `_calc_series_ic_sharpe` cho từng mô hình) $\to$ `best_single_score = max(single_scores)`.
   - Tính `equal_score` trên `preds @ equal_w`.
   - Tính `ens_score` trên vector dự đoán OOB: với các vị trí có `oob_cnt > 0` lấy `oob_sum / oob_cnt`, các vị trí chưa từng vào OOB lấy `preds @ shrunk_w`.
   - So sánh với `baseline_score = max(best_single_score, equal_score)`:
     - Nếu `baseline_score > 1e-6`: $\text{hurdle\_achieved} = \frac{\text{ens\_score} - \text{baseline\_score}}{|\text{baseline\_score}|}$.
     - Ngược lại: $\text{hurdle\_achieved} = \text{ens\_score} - \text{baseline\_score}$.
   - **Quyết định:**
     - Nếu `hurdle_achieved >= hurdle_ratio`: chấp nhận (`is_ensemble_accepted=True`, `weights = shrunk_w`, `fallback_reason=None`).
     - Nếu không đạt: từ chối (`is_ensemble_accepted=False`):
       - Nếu `best_single_score >= equal_score`: fallback về vector one-hot tại `best_single_idx`, lý do `"Ensemble did not achieve +5% IC Sharpe over Single Best Model."`.
       - Ngược lại: fallback về `equal_w`, lý do `"Ensemble did not achieve +5% IC Sharpe over Equal Weights baseline."`.
   - Cuối cùng tính `overall_rank_ic = calc_rank_ic(preds @ final_weights, target)[0]`.

### 4.4. Hiệu chuẩn xác suất — `TemperatureCalibrator` & `calc_ece`
Triển khai tại [`src/quantautoml/ensemble/calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/calibration.py#L31-L216) và [`src/quantautoml/metrics/calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/metrics/calibration.py#L9-L81):

1. **Tối ưu nhiệt độ $T > 0$ (`fit`):**
   Sử dụng `scipy.optimize.minimize_scalar(..., bounds=(0.01, 10.0), method="bounded")` (fallback `temperature_ = 1.0` nếu không hội tụ):
   - **Binary Classification** (hoặc mảng 1D / 2D có 1 cột):
     - Chuyển xác suất sang logit: $p_{\text{safe}} = \text{clip}(p, 10^{-7}, 1 - 10^{-7})$, $z = \ln\left(\frac{p_{\text{safe}}}{1 - p_{\text{safe}}}\right)$.
     - Tối thiểu hóa Binary Cross-Entropy (NLL):
       $$\mathcal{L}_{\text{bin}}(T) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln \hat{p}_i(T) + (1 - y_i) \ln (1 - \hat{p}_i(T)) \right], \quad \hat{p}_i(T) = \text{clip}(\sigma(z_i / T), 10^{-9}, 1 - 10^{-9})$$
   - **Multiclass Classification** (mảng 2D có $C > 1$ cột):
     - Lấy log-xác suất: $P_{\text{safe}} = \text{clip}(P, 10^{-7}, 1.0)$, $Z = \ln(P_{\text{safe}})$.
     - Tối thiểu hóa Multiclass NLL qua `scipy.special.logsumexp`:
       $$\mathcal{L}_{\text{multi}}(T) = -\frac{1}{N} \sum_{i=1}^N \left( \frac{Z_{i, y_i}}{T} - \text{logsumexp}\left(\frac{Z_{i, :}}{T}\right) \right)$$
   - Các loại task khác (nếu có): giữ `temperature_ = 1.0`.
2. **Suy luận hiệu chuẩn (`calibrate`):**
   - Kẹp nhiệt độ an toàn: $t = \max(T, 10^{-4})$.
   - Binary: $\sigma(\ln(p_{\text{safe}} / (1 - p_{\text{safe}})) / t)$ ép kiểu `np.float32`.
   - Multiclass: softmax ổn định số học trên $\ln(P_{\text{safe}}) / t$ (trừ `max` theo trục hàng trước khi `exp`), ép kiểu `np.float32`.
3. **Kiểm chứng bất biến thứ hạng (`verify_rank_invariance`):**
   - Binary / 1D: kiểm tra `spearmanr(raw.ravel(), cal.ravel()) >= 1.0 - 1e-5`.
   - Multiclass (2D): kiểm tra `np.array_equal(np.argmax(raw, axis=1), np.argmax(cal, axis=1))`.
4. **Tính toán ECE (`calc_ece`):**
   - Chia đoạn $[0, 1]$ thành `n_bins = 10` khoảng đều nhau (`np.linspace(0.0, 1.0, n_bins + 1)`). Bin đầu tiên là $[e_0, e_1]$, các bin sau là $(e_i, e_{i+1}]$.
   - Binary (1D): `preds = (y_p >= 0.5)`, `conf = max(y_p, 1.0 - y_p)`.
   - Multiclass (2D): `preds = argmax(y_p, axis=1)`, `conf = max(y_p, axis=1)`.
   - Công thức:
     $$\text{ECE} = \sum_{m=1}^{n_{\text{bins}}} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
   - Validate chặt: cấm mảng rỗng, `n_bins < 1`, `NaN`/`Inf`, xác suất ngoài $[-10^{-6}, 1 + 10^{-6}]$, hoặc lệch chiều.

### 4.5. Tùy chọn `refit_on_train_cal` (Ranh giới sang Phase 05)
Tại [`pipeline.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py#L321-L348), nếu `cfg.models.refit_on_train_cal=True` và pipeline chạy chế độ `STATIC_5WAY` (`split.cal_a` và `split.cal_b` khác `None`):
- Nối `X_refit = concat([train_t.X, cal_a_t.X, cal_b_t.X])` và `y_refit = concat([train_t.y, cal_a_t.y, cal_b_t.y])`.
- Fit lại các ứng viên với `best_params` qua `_fit_oof_candidates(...)` trên toàn bộ `X_refit, y_refit`.
- Trọng số ensemble (`ensemble_result.weights`) và nhiệt độ (`calibration_result.temperature`) giữ nguyên không tính lại; `Val` và `OOS` không bị chạm tới.

---

## 5. Data Contracts & Artifacts

### 5.1. Pydantic Contracts

**`EnsembleWeightsResult`** ([`src/quantautoml/ensemble/bootstrap.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/bootstrap.py#L14-L32), `frozen=True`):
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `weights` | `list[float]` | Trọng số cuối cùng được chọn (shrunk hoặc fallback). |
| `raw_weights` | `list[float]` | Trung vị chuẩn hóa qua `n_bootstrap` lần chạy SLSQP. |
| `shrunk_weights` | `list[float]` | Trọng số sau khi shrinkage về $1/K$. |
| `bootstrap_std` | `list[float]` | Độ lệch chuẩn trọng số qua các lần bootstrap. |
| `is_ensemble_accepted` | `bool` | `True` nếu vượt qua Hurdle Gate (hoặc $K=1$). |
| `ensemble_ic_sharpe` | `float` | OOB IC Sharpe của tổ hợp ensemble. |
| `best_single_ic_sharpe` | `float` | IC Sharpe cao nhất trong các mô hình đơn lẻ. |
| `equal_weights_ic_sharpe` | `float` | IC Sharpe của baseline trọng số đều $1/K$. |
| `hurdle_ratio_achieved` | `float` | Tỷ lệ vượt trội đạt được so với `max(best_single, equal)`. |
| `fallback_reason` | `str \| None` | Lý do fallback nếu bị từ chối; `None` nếu được chấp nhận. |
| `ic_window_used` | `int` | Độ dài cửa sổ rolling IC thực tế đã dùng. |
| `single_model_scores` | `list[float]` | Điểm IC Sharpe của từng mô hình thành phần trên `Cal-A`. |
| `overall_rank_ic` | `float` | Spearman Rank IC tổng thể của dự đoán cuối cùng trên `Cal-A`. |

**`CalibrationResult`** ([`src/quantautoml/ensemble/calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/calibration.py#L19-L29), `frozen=True`):
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `temperature` | `float` | Nhiệt độ tối ưu $T \in [0.01, 10.0]$ (hoặc `1.0` nếu fallback). |
| `uncalibrated_ece` | `float` | ECE trên `Cal-B` trước hiệu chuẩn. |
| `calibrated_ece` | `float` | ECE trên `Cal-B` sau hiệu chuẩn. |
| `rank_ic_preserved` | `bool` | Kết quả kiểm chứng `verify_rank_invariance()`. |
| `method` | `str` | Mặc định `"temperature_scaling"`. |

### 5.2. Artifacts sinh ra dưới `runs/<run>/`
| Đường dẫn tương đối | Nguồn tạo | Nội dung |
| :--- | :--- | :--- |
| `04_ensemble/01_ensemble_report.json` | `ensemble_result.model_dump()` | Toàn bộ trường của `EnsembleWeightsResult`. |
| `04_ensemble/02_calibration_report.json` | `calibration_result.model_dump()` | Toàn bộ trường của `CalibrationResult`. |
| `00_run_manifest.json` | `run_pipeline()` | Ghi nhận mục `"phase": "04_ensemble"`, `"status": "completed" \| "skipped"`, và đường dẫn hai báo cáo trên. |

---

## 6. Invariants, Hard Gates & Exceptions

| Quy tắc | Yêu cầu bất biến | Cách thực thi trong mã nguồn |
| :--- | :--- | :--- |
| **RULE-01** | Zero Look-Ahead Leakage | Trong `STATIC_5WAY`, `Cal-A` và `Cal-B` tách biệt hoàn toàn với `Train`, `Val`, `OOS`. Trong `OOF_ASSISTED`, mô hình dự đoán trên `Cal-A`/`Cal-B` được fit riêng bằng `_fit_oof_candidates` chỉ trên `tr_a`/`tr_b` (không bao giờ dùng mô hình full-Train). `refit_on_train_cal` chỉ chạy sau khi trọng số và $T$ đã khóa. |
| **RULE-02** | Rank Metric Consistency | Mọi bước tối ưu trọng số, so sánh single/equal baseline và đánh giá Hurdle đều dựa trên **Rank IC** và **Rolling IC Sharpe**. |
| **RULE-03** | Rank Invariance trong Calibration | Bắt buộc dùng **Temperature Scaling** ($T > 0$, hàm đơn điệu nghiêm ngặt trên logit), cấm Isotonic Regression. Kiểm chứng bằng `verify_rank_invariance()`. |
| **RULE-04** | Tính khả vi $C^2$ trong SLSQP | `SmoothSLSQPOptimizer` tối ưu Pearson correlation trên dữ liệu đã Rank-Transform với đạo hàm giải tích $C^2$, không truyền trực tiếp Spearman rank vào SLSQP. |
| **RULE-05** | Earn Its Place (Hurdle Ensemble) | `BootstrapShrinkageEngine` đánh giá OOB IC Sharpe so với `max(best_single, equal_weights)`. Chỉ kích hoạt trọng số ensemble khi `hurdle_achieved >= hurdle_ratio` (mặc định `+5%`), ngược lại tự động fallback về Single Best hoặc Equal Weights. |

### Ngoại lệ (Exceptions)
Định nghĩa tại [`src/quantautoml/common/exceptions.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/exceptions.py#L36-L46):
- `EnsembleError(QuantAutoMLError)`: Lớp cơ sở cho lỗi tầng ensemble/calibration.
- `OptimizationConvergenceError(EnsembleError)`: Khai báo cho lỗi hội tụ SLSQP *(lưu ý: `SmoothSLSQPOptimizer.optimize` hiện tự động fallback an toàn về `equal_w` thay vì dừng pipeline khi solver không hội tụ)*.
- `CalibrationError(EnsembleError)`: Được ném bởi `TemperatureCalibrator.get_result()` nếu gọi trước khi `fit()`.
- `ValueError`: Ném khi đầu vào rỗng, sai số chiều (`ndim`), lệch số dòng giữa `predictions` và `y_true`, `ic_window < 3`, hoặc xác suất không hợp lệ trong `calc_ece`.

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### Mã nguồn chính
| Tệp | Trách nhiệm |
| :--- | :--- |
| [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py#L149-L165) | Schema cấu hình `EnsembleConfig` (và `ModelsConfig.refit_on_train_cal`). |
| [`src/quantautoml/ensemble/slsqp.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/slsqp.py) | `SmoothSLSQPOptimizer` — tối ưu lồi khả vi $C^2$ trên dữ liệu Rank-Transform. |
| [`src/quantautoml/ensemble/bootstrap.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/bootstrap.py) | `BootstrapShrinkageEngine`, `EnsembleWeightsResult`, Moving Block Bootstrap, Shrinkage, OOB Hurdle Gate. |
| [`src/quantautoml/ensemble/calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/calibration.py) | `TemperatureCalibrator`, `CalibrationResult` — Temperature Scaling & kiểm tra bất biến thứ hạng. |
| [`src/quantautoml/metrics/calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/metrics/calibration.py) | `calc_ece()` — Expected Calibration Error cho Binary và Multiclass. |
| [`src/quantautoml/ensemble/__init__.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/__init__.py) | Public exports của package `quantautoml.ensemble`. |
| [`src/quantautoml/pipeline.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py#L193-L348) | Điều phối Phase `04_ensemble`, ánh xạ `Cal-A`/`Cal-B` (Static & OOF), `_fit_oof_candidates`, và `refit_on_train_cal`. |

### Bộ kiểm thử (Tests)
| Tệp kiểm thử | Phạm vi kiểm chứng |
| :--- | :--- |
| [`tests/unit/test_ensemble_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_ensemble_config.py) | Validation của `EnsembleConfig` (`min_weight < max_weight`, bounds, defaults). |
| [`tests/unit/test_slsqp_smooth.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_slsqp_smooth.py) | Tính khả vi, hội tụ, ràng buộc simplex và fallback của `SmoothSLSQPOptimizer`. |
| [`tests/unit/test_bootstrap_shrinkage.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_bootstrap_shrinkage.py) | Moving Block Bootstrap, shrinkage, OOB Hurdle Gate (RULE-05) và fallback. |
| [`tests/unit/test_temperature_calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_temperature_calibration.py) | `TemperatureCalibrator` cho Binary/Multiclass, giảm ECE, và bất biến thứ hạng (RULE-03). |
| [`tests/unit/test_metrics_calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_metrics_calibration.py) | Độ chính xác và edge cases của `calc_ece()`. |
| [`tests/integration/test_zero_leakage_ensemble.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_zero_leakage_ensemble.py) | Kiểm thử tích hợp Zero Leakage (RULE-01) cho Phase 04 ở cả `STATIC_5WAY` và `OOF_ASSISTED`. |

---

## 8. Bổ sung v1.1 (ECE Guard, Prior-Power Decoder & Pre-Refit Cal Cache)

- **ECE Calibration Guard (`calibration.py`):** Chỉ chấp nhận nhiệt độ $T$ tối ưu nếu làm giảm ECE trên tập `Cal` (nếu không, fallback về $T = 1.0$) nhằm bảo vệ xác suất trước hiện tượng over-sharpening mà vẫn giữ nguyên RULE-03 (`rank_ic_preserved = true`).
- **Prior-Power Class Decoder (`calibration.py`):** Tính `class_multipliers` theo tham số `ensemble.prior_power_beta` (lưu vào `02_calibration_report.json` và `ensemble_meta.json`) để cải thiện giải mã nhãn cho các lớp thiểu số mà không làm thay đổi xác suất đã hiệu chuẩn.
- **Pre-Refit OOS Calibration Cache (`04_ensemble/03_cal_oos_predictions.npz`):** Lưu sẵn xác suất dự báo trước khi refit (`refit_on_train_cal`) trên `Cal-A`/`Cal-B` kèm `index` để Phase `06_execution` nạp lại không bị refit leakage.
