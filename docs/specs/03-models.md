# Đặc tả kỹ thuật: Huấn luyện, Kiến trúc Đa đầu & Tinh chỉnh Siêu tham số Sâu (Phase 03)

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

Tài liệu này đặc tả toàn bộ **Phase 03 (`03_models`)** trong Quant AutoML Pipeline. Hệ thống chạy **trực tiếp** danh sách mô hình được bật (`cfg.models.enabled_models`, mặc định `["catboost"]`) vào bộ tối ưu siêu tham số sâu **`DeepOptunaTuner`** trên chuỗi **Purged Expanding Walk-Forward CV** (không qua bước Random Tournament hay Decision Engine riêng).

**Phạm vi bao gồm:**
- Lớp bao thống nhất cho các mô hình GBDT hiện đại (`BaseGBDCandidate`, `CatBoostCandidate`, `LightGBMCandidate`, `XGBoostCandidate`, `create_candidate`, `resolve_device`).
- Kiến trúc **Flat** và **Factorized Multi-Head** (`FactorizedGBDCandidate`: tách đầu Regime & Direction kèm `K_z=2` binary guard và cân bằng prior `compute_direction_sample_weights`).
- Bộ chia chuỗi thời gian mở rộng có embargo (`ExpandingWalkForwardSplitter`) và các helper đánh giá (`fold_subwindow_ics`, `adaptive_leaf_bounds`, `adaptive_child_weight_bounds`, `calc_tail_inversion_penalty`).
- Vòng lặp tối ưu hóa **`DeepOptunaTuner.tune()`** dùng Multivariate TPE (`TPESampler(multivariate=True)`) + `HyperbandPruner` cho cả 2 chế độ mục tiêu: `ic_sharpe` (1-study) và `dual_head` (2-study độc lập cho Regime và Direction).
- Cơ chế refit trên toàn bộ tập Train (cuối Phase 03), refit OOF (Phase 04 `fit_oof_candidates`), và refit tùy chọn `refit_on_train_cal` (Phase 05).
- Điều phối trong `run_models_stage()` (`src/quantautoml/stages/models.py`) và xuất báo cáo `03_models/03_tuning_report.json`.

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    In["Input: train_seg (X_train: float32, y_train) + reg_idx, dir_idx + horizon_h"] --> Guard{"enabled_models rỗng hoặc\nUNSUPERVISED hoặc n_samples < 20?"}
    Guard -->|Có| Err["Raise InvalidDataError"]
    Guard -->|Không| Split["ExpandingWalkForwardSplitter\n(n_folds=cfg.n_wf_folds, min_train_ratio=0.5, embargo_bars=horizon_h)"]

    Split --> Mode{"multiclass_mode == 'factorized'\nvà tuning_objective == 'dual_head'?"}
    Mode -->|Có| Dual["2 Optuna Study độc lập / model:\n- Study 1 (Regime): -LogLoss - λ_reg·C(θ)\n- Study 2 (Direction): IC_Sharpe - α·(LL-ln2) - penalties"]
    Mode -->|Không| Single["1 Optuna Study / model:\nIC_Sharpe - λ·C(θ) - λ_turn·churn - λ_sym·asym - λ_tail·tail_inv"]

    Dual --> Prune["TPESampler(multivariate=True) + HyperbandPruner\n(Prune guard: chỉ cắt khi step >= 1)"]
    Single --> Prune

    Prune --> Refit["Refit best_params trên TOÀN BỘ train_seg\n-> TunedCandidate.fitted_model (RULE-1: Cal/Val/OOS untouched)"]
    Refit --> Art["Ghi 03_models/03_tuning_report.json\n(đăng ký vào 00_run_manifest.json)"]

    Art --> P4["Phase 04 (Ensemble & Calibration):\nStatic 5W: dùng fitted_model trên Cal-A/Cal-B\nOOF mode: fit_oof_candidates() fit riêng trên tr_a, tr_b"]
    P4 --> P5Check{"Phase 05: refit_on_train_cal == True\nvà có static cal_a, cal_b?"}
    P5Check -->|Có| TrainCalRefit["Nối Train + Cal-A + Cal-B sau khi đã khóa (best_params, w, T)\nRefit packaging_candidates (Val & OOS giữ mù)"]
    P5Check -->|Không| Export["ONNXBundleExporter.export() dùng tuned_candidates (Train-only)"]
    TrainCalRefit --> Export
```

---

## 3. Cấu hình (Configuration Contract)

Các tham số điều khiển Phase 03 nằm trong `ModelsConfig` (`[models]` trong `config.toml`, `src/quantautoml/common/config.py`, `frozen=True`, `extra="forbid"`):

| Khóa cấu hình (`[models]`) | Kiểu dữ liệu | Giá trị mặc định | Ràng buộc / Validation | Vai trò trong Phase 03 & Refit |
| :--- | :--- | :--- | :--- | :--- |
| `enabled_models` | `list[Literal["catboost", "lightgbm", "xgboost"]]` | `["catboost"]` | Không rỗng | Danh sách họ GBDT chạy trực tiếp vào `DeepOptunaTuner`. |
| `multiclass_mode` | `Literal["flat", "factorized"]` | `"factorized"` | Thuộc tập literal | `"flat"`: 1 đầu phân loại; `"factorized"`: tách đầu Regime ($z$) và Direction ($d$) cho bài toán đa lớp đối xứng lẻ. |
| `tuning_objective` | `Literal["ic_sharpe", "dual_head"]` | `"ic_sharpe"` | Thuộc tập literal | `"ic_sharpe"`: 1 Optuna study chung; `"dual_head"`: 2 study độc lập (Regime `-LogLoss` + Direction `IC Sharpe - α·LogLoss`). |
| `tuning_trials` | `int` | `50` | `>= 1` | Số lượng trial Optuna TPE cho mỗi mô hình (hoặc cho Study 2 Direction ở chế độ `dual_head`). |
| `regime_tuning_trials` | `int` | `40` | `>= 1` | Số trial Optuna TPE cho Study 1 (Regime Head) khi `tuning_objective = "dual_head"`. |
| `n_wf_folds` | `int` | `5` | `>= 2` | Số fold Walk-Forward đồng thời là `max_resource` của `HyperbandPruner`. |
| `complexity_penalty` | `float` | `0.25` | `>= 0.0` | Hệ số phạt độ phức tạp $\lambda_{\text{complexity}}$ nhân với `complexity_score()`. |
| `regime_complexity_penalty` | `float` | `0.02` | `>= 0.0` | Hệ số phạt độ phức tạp $\lambda_{\text{reg}}$ nhẹ hơn cho đầu Regime để tránh underfit lớp biên. |
| `direction_logloss_weight` | `float` | `0.25` | `>= 0.0` | Trọng số phạt vượt chuẩn Binary LogLoss $\alpha_{\text{dir}}$ trong Study 2 (Direction Head). |
| `regime_balance_power` | `float` | `0.5` | `>= 0.0` | Trọng số cân bằng tần suất lớp biên $w_z \propto p_z^{-\beta}$ cho đầu Regime (kèm Bayes prior-shift inversion khi suy luận). |
| `direction_tier_power` | `float` | `1.0` | `>= 0.0` | Trọng số theo tầng biên độ $w_{\text{dir}} \propto z^{\gamma}$ cho đầu Direction. |
| `balance_direction_prior` | `bool` | `True` | Boolean | Cân bằng trọng số 50/50 dương/âm theo từng tầng $z \ge 1$ qua `compute_direction_sample_weights`. |
| `turnover_penalty` | `float` | `0.0` | `>= 0.0` | Phạt độ giật dự báo $\lambda_{\text{turn}} \cdot \overline{\text{churn}}$ trên các fold WF. |
| `symmetry_penalty` | `float` | `0.0` | `>= 0.0` | Phạt lệch chiều $\lambda_{\text{sym}} \cdot \overline{\text{asym}}$ trên các fold WF. |
| `tail_inversion_penalty` | `float` | `0.0` | `>= 0.0` | Phạt đảo chiều đuôi cực đoan $\lambda_{\text{tail}} \cdot \overline{\text{tail\_inv}}$ (`calc_tail_inversion_penalty`). |
| `ic_window` | `int \| None` | `None` | `>= 20` hoặc `None` | Độ dài cửa sổ con cho `fold_subwindow_ics()`; `None` tự chọn $\max(20, \min(500, n // 4))$. |
| `refit_on_train_cal` | `bool` | `False` | Boolean | Cờ opt-in cho phép Phase 05 refit mô hình cuối trên `Train + Cal-A + Cal-B` sau khi khóa siêu tham số, `w`, `T`. |
| `device` | `Literal["auto", "cpu", "cuda"]` | `"auto"` | Thuộc tập literal | Thiết bị huấn luyện cho cả tuning và refit. |
| `random_state` | `int` | `42` | Số nguyên | Seed cơ sở cho `TPESampler` (`random_state + idx * 500`) và GBDT. |
| *(từ `[split]`)* `horizon_h` | `int` | *(bắt buộc)* | `>= 1` | Truyền vào `embargo_bars` của `ExpandingWalkForwardSplitter`. |

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.1. Modern GBDT Wrappers & Factorized Multi-Head (`candidates.py`, `factorized.py`)

- **Wrapper thống nhất (`BaseGBDCandidate`):** `CatBoostCandidate`, `LightGBMCandidate`, `XGBoostCandidate` đều hỗ trợ `sample_weight`, ép đầu vào sang `np.float32`, chuẩn hóa đầu ra `predict_proba` về `[N, C]` float32 và tính `complexity_score() -> (0, 1]`. Riêng `LightGBMCandidate` chạy `_quantize_booster_to_float32()` sau mỗi lần `fit()` để bảo toàn sai số ONNX $< 10^{-4}$.
- **Kiến trúc Factorized (`FactorizedGBDCandidate`):** Với nhãn đa lớp đối xứng lẻ $y \in \{0, \dots, C-1\}$ (tâm $m = (C-1)/2$, ví dụ 5 lớp `tb5_label`):
  - **Regime Head:** Dự báo mức độ biến động không dấu $z = |y - m| \in \{0, \dots, m\}$ trên tập cột `X_reg` (`regime_feature_idx`), dùng trọng số power-balanced (`regime_balance_power`) và đảo Bayes prior-shift $q_{\text{obs}} = \text{normalize}(\max(q_{\text{tilde}}, 10^{-7}) \cdot w^{-1})$. Có **binary $K_z=2$ guard** tự động fallback về flat nếu chỉ còn 1 trạng thái $z$.
  - **Direction Head:** Dự báo xác suất chiều nhị phân $d = \mathbb{I}(y > m)$ trên lát cắt non-neutral $\{z \ge 1\}$ với tập cột `X_dir` (`direction_feature_idx`) và trọng số `compute_direction_sample_weights` (`direction_tier_power`, `balance_direction_prior`).
  - **Ghép xác suất chung:** $P(y = m) = q_{\text{obs}}(z=0)$; với $k \ge 1$, $P(y = m + k) = q_{\text{obs}}(z=k) \cdot p_{\text{dir}}$ và $P(y = m - k) = q_{\text{obs}}(z=k) \cdot (1 - p_{\text{dir}})$.

### 4.2. Không gian tìm kiếm tinh mịn (`_suggest_tuning_params` & `_suggest_regime_tuning_params`)

Biên thích ứng theo số mẫu Train $N$ (`adaptive_leaf_bounds`, `adaptive_child_weight_bounds` trong `validation.py`):

| Mô hình | Siêu tham số | Khoảng gợi ý chuẩn (`_suggest_tuning_params`) |
| :--- | :--- | :--- |
| **LightGBM** | `n_estimators` | Int: `[50, 300]`, `step=10` (`[50, 400]` cho Regime head) |
| | `learning_rate` | Float log-uniform: `[0.01, 0.08]` (`[0.01, 0.10]` cho Regime) |
| | `num_leaves` | Int: `[7, 47]` (`[7, 63]` cho Regime) |
| | `max_depth` | Int: `[3, 7]` (`[3, 8]` cho Regime) |
| | `subsample`, `colsample_bytree` | Float uniform: `[0.7, 1.0]` |
| | `min_child_samples` | Int: `[max(10, N//1000), max(30, min(300, N//200))]` |
| | `reg_alpha`, `reg_lambda` | Float log-uniform: `[1e-3, 10.0]` |
| **XGBoost** | `n_estimators` | Int: `[50, 300]`, `step=10` (`[50, 400]` cho Regime) |
| | `learning_rate` | Float log-uniform: `[0.01, 0.08]` |
| | `max_depth` | Int: `[3, 7]` (`[3, 8]` cho Regime) |
| | `subsample`, `colsample_bytree` | Float uniform: `[0.7, 1.0]` |
| | `min_child_weight` | Int: `[max(2, N//5000), max(15, min(60, N//1000))]` |
| | `reg_alpha`, `reg_lambda` | Float log-uniform: `[1e-3, 10.0]` |
| **CatBoost** | `n_estimators` | Int: `[50, 300]`, `step=10` (`[50, 400]` cho Regime) |
| | `learning_rate` | Float log-uniform: `[0.01, 0.08]` (`[0.01, 0.10]` cho Regime) |
| | `depth` | Int: `[3, 7]` (`[3, 8]` cho Regime) |
| | `l2_leaf_reg` | Float log-uniform: `[2.0, 20.0]` (`[1.0, 20.0]` cho Regime) |
| | `subsample` | Float uniform: `[0.7, 1.0]` |

### 4.3. Multivariate TPE, Hyperband & Hàm mục tiêu

- **Sampler & Pruner:** `TPESampler(multivariate=True, seed=cfg.random_state + idx * 500)` + `HyperbandPruner(min_resource=1, max_resource=cfg.n_wf_folds, reduction_factor=3)`. Chỉ kiểm tra cắt tỉa khi `step >= 1` để tránh prune sớm ở fold đầu tiên.
- **Điểm độ phức tạp:**
  $$C(\theta) = 0.4 \cdot \text{clip01}\!\left(\frac{n_{\text{est}}}{500}\right) + 0.4 \cdot \text{clip01}(\text{structure}) + 0.2 \cdot \text{clip01}\!\left(\frac{\text{lr}}{0.3}\right)$$
- **Chế độ `ic_sharpe` (1-study):**
  $$\text{obj}_{\le \text{step}} = \text{IC\_Sharpe}_{\le \text{step}} - \lambda_{\text{complexity}} \cdot C(\theta) - \lambda_{\text{turn}} \cdot \overline{\text{churn}} - \lambda_{\text{sym}} \cdot \overline{\text{asym}} - \lambda_{\text{tail}} \cdot \overline{\text{tail\_inv}}$$
- **Chế độ `dual_head` (2-study độc lập cho factorized odd-multiclass):**
  - **Study 1 (Regime Head):** $\text{obj}_{\text{reg}} = -\overline{\text{LogLoss}}(q_{\text{obs}}, z) - \lambda_{\text{reg}} \cdot C(\theta_{\text{reg}})$ trên `regime_tuning_trials` trials.
  - **Study 2 (Direction Head):** $\text{obj}_{\text{dir}} = \text{IC\_Sharpe}_{\text{dir}} - \alpha_{\text{dir}}(\overline{\text{LL}}_{\text{dir}} - \ln 2) - \lambda_{\text{complexity}} \cdot C(\theta_{\text{dir}}) - \lambda_{\text{turn}} \cdot \overline{\text{churn}} - \lambda_{\text{sym}} \cdot \overline{\text{asym}} - \lambda_{\text{tail}} \cdot \overline{\text{tail\_inv}}$ trên `tuning_trials` trials.
  - `TunedCandidate.best_params` lưu dạng lồng `{"regime": best_reg, "direction": best_dir}`; Phase 04 & 05 dùng `unpack_head_params()` để tái dựng cấu trúc 2 đầu.

### 4.4. Ba ngữ cảnh Refit (Zero Look-Ahead)

1. **Full-Train Refit (cuối Phase 03):** Tạo ứng viên mới với `best_params` và fit trên toàn bộ `train_seg` → `TunedCandidate.fitted_model`. Dùng trực tiếp ở chế độ Static 5-way trên `Cal-A`/`Cal-B`.
2. **OOF Refit (Phase 04 — `fit_oof_candidates` trong `stages/candidates.py`):** Khi dữ liệu nhỏ chạy OOF mode (`split.cal_a is None`), huấn luyện bản sao mới chỉ trên `tr_a` (dự đoán `cal_a_idx`) và chỉ trên `tr_b` (dự đoán `cal_b_idx`) để chống rò rỉ nội bộ.
3. **Opt-in Train+Cal Refit (Phase 05 — `cfg.models.refit_on_train_cal`):** Mặc định `False`. Khi bật ở Static 5-way, chỉ chạy sau khi đã khóa `(best_params, w, T)`: nối `Train + Cal-A + Cal-B` đã qua `funnel.transform()` để refit `packaging_candidates`. `Val` và `OOS` hoàn toàn không chạm tới.

---

## 5. Data Contracts & Artifacts

- **Pydantic Schemas (`models/tuner.py`):**
  - `TunedCandidate(frozen=True)`: `model_name`, `best_params`, `best_score`, `best_ic_sharpe`, `complexity_score`, `fitted_model`.
  - `TuningResult(frozen=True)`: `tuned_candidates: list[TunedCandidate]`, `study_summaries: dict[str, Any]`.
- **Artifact (`runs/<run>/03_models/03_tuning_report.json`):** Đăng ký trong `00_run_manifest.json` dưới `"phase": "03_models"`, khóa `"tuning_report"`, chứa `tuned_candidates` (đã loại bỏ `fitted_model`) và `study_summaries` (gồm `mode: "dual_head"` với 2 nhánh `"regime"` / `"direction"` khi chạy dual-head).

---

## 6. Invariants, Hard Gates & Exceptions

| Quy tắc / Ngoại lệ | Cơ chế thực thi |
| :--- | :--- |
| **RULE-1 (Zero Look-Ahead Leakage)** | `DeepOptunaTuner.tune()` chỉ chạy trên `train_seg` với `embargo_bars = cfg.split.horizon_h` và `shuffle=False`. `Val` và `OOS` không bao giờ tham gia fit. |
| **Numerical Precision Contract** | `X` ép kiểu `np.float32`; `LightGBMCandidate` tự động `_quantize_booster_to_float32()` sau `fit()`. |
| **Pruning Guard** | `if step >= 1 and trial.should_prune()` ngăn Hyperband loại nhầm trial sau 1 fold. |
| **`InvalidDataError`** | Ném khi `UNSUPERVISED`, `enabled_models` rỗng, `n_samples < 20`, tên mô hình không hỗ trợ, hoặc cấu hình splitter/`ic_window` không hợp lệ. |
| **`ModelError`** | Ném nếu bất kỳ fold huấn luyện hoặc bước refit nào có `< 2` lớp nhãn duy nhất. |

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### Mã nguồn (Source Files)
- [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py) — `ModelsConfig`.
- [`src/quantautoml/models/candidates.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/candidates.py) — `BaseGBDCandidate`, `CatBoostCandidate`, `LightGBMCandidate`, `XGBoostCandidate`, `create_candidate()`, `complexity_score()`.
- [`src/quantautoml/models/factorized.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/factorized.py) — `FactorizedGBDCandidate`, `compute_direction_sample_weights()`, `unpack_head_params()`.
- [`src/quantautoml/models/validation.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/validation.py) — `ExpandingWalkForwardSplitter`, `fold_subwindow_ics()`, `adaptive_leaf_bounds()`, `adaptive_child_weight_bounds()`, `calc_tail_inversion_penalty()`.
- [`src/quantautoml/models/tuner.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/tuner.py) — `DeepOptunaTuner`, `TunedCandidate`, `TuningResult`.
- [`src/quantautoml/stages/models.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/stages/models.py) — `run_models_stage()` & xuất `03_models/03_tuning_report.json`.
- [`src/quantautoml/stages/candidates.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/stages/candidates.py) — `fit_oof_candidates()` dùng cho OOF Phase 04 và `refit_on_train_cal` Phase 05.

### Kiểm thử (Test Files)
- [`tests/unit/test_tuner.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_tuner.py)
- [`tests/unit/test_candidates.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_candidates.py)
- [`tests/unit/test_dual_head_contracts.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_dual_head_contracts.py)
- [`tests/unit/test_models_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_models_config.py)
- [`tests/unit/test_pipeline_packaging.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_pipeline_packaging.py)
- [`tests/integration/test_zero_leakage_models.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_zero_leakage_models.py)
