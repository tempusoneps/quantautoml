# Đặc tả kỹ thuật: Tinh chỉnh Siêu tham số Sâu & Cơ chế Refit (Phase 03b)

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

Tài liệu này đặc tả phần thứ hai của **Phase 03 (`03_models`)** — **Deep Optuna Hyperparameter Tuning** — và các cơ chế tái huấn luyện (refit) mô hình đã tinh chỉnh ở các phase kế tiếp trong `run_pipeline()`.

Sau khi `ModelDecisionEngine` xác định danh sách `selected_models` (1 mô hình nếu `single_model`, hoặc 2–3 mô hình nếu `ensemble`), `DeepOptunaTuner` tiến hành tối ưu siêu tham số chuyên sâu bằng **Bayesian Optimization (`TPESampler(multivariate=True)`)** kết hợp cắt tỉa sớm **`HyperbandPruner`** trên các fold Walk-Forward, tối đa hóa **IC Sharpe có phạt độ phức tạp (Complexity-Penalized IC Sharpe)** và tái huấn luyện mô hình tốt nhất trên toàn bộ tập Train.

**Phạm vi bao gồm:**
- Không gian tìm kiếm tinh mịn `_suggest_tuning_params()` (kế thừa biên thích ứng mẫu từ `tournament.py`).
- Vòng lặp tối ưu hóa `DeepOptunaTuner.tune()` với Multivariate TPE, Hyperband pruning và hàm mục tiêu phạt độ phức tạp.
- Cơ chế refit trên toàn bộ tập Train ngay sau tuning (`TunedCandidate.fitted_model`).
- Cơ chế refit OOF trong Phase 04 (`_fit_oof_candidates`) cho chế độ dữ liệu nhỏ không có `cal_a`/`cal_b` tĩnh.
- Cơ chế refit tùy chọn `refit_on_train_cal` trong Phase 05 trước khi đóng gói ONNX Model Bundle.
- Xuất báo cáo `03_models/03_tuning_report.json`.

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    In["Input: selected_models từ DecisionReport\n+ train_seg (X_train, y_train) + horizon_h"] --> Guard{"models_to_tune rỗng hoặc\nUNSUPERVISED hoặc n_samples < 20?"}
    Guard -->|Có| Err["Raise InvalidDataError"]
    Guard -->|Không| Split["ExpandingWalkForwardSplitter\n(n_folds=cfg.n_wf_folds, min_train_ratio=0.5, embargo_bars=horizon_h)"]

    Split --> ModelLoop["Duyệt từng (idx, model_name) trong selected_models"]
    ModelLoop --> Study["Optuna Study (direction='maximize')\nTPESampler(multivariate=True, seed=random_state + idx*500)\nHyperbandPruner(min_resource=1, max_resource=n_wf_folds, reduction_factor=3)"]

    Study --> Trial["Mỗi trial (n_trials = cfg.tuning_trials):\n1. _suggest_tuning_params(trial, model_name, n_samples)\n2. Tính complexity = candidate.complexity_score()"]
    Trial --> FoldLoop["Duyệt từng fold step = 0 .. n_wf_folds - 1:\n- fit(X[train_idx], y[train_idx]) & predict(X[test_idx])\n- Tích lũy sub_ics bằng fold_subwindow_ics()\n- ic_sharpe = calc_ic_sharpe(sub_ics)\n- obj = ic_sharpe - complexity_penalty * complexity\n- trial.report(obj, step=step)"]
    FoldLoop --> Prune{"step >= 1 và trial.should_prune()?"}
    Prune -->|Có| RaisePrune["Raise optuna.TrialPruned()"]
    Prune -->|Không| DoneFold["Hoàn tất mọi fold:\nLưu user_attrs (ic_sharpe, complexity)\nTrả về objective_val"]

    DoneFold --> BestRefit["Lấy study.best_params & best_value\nRefit ứng viên mới trên TOÀN BỘ train_seg (X_train, y_train)"]
    BestRefit --> Result["Đóng gói TunedCandidate & study_summaries -> TuningResult"]
    Result --> Art["Ghi 03_models/03_tuning_report.json"]

    Result --> P4["Phase 04 (Ensemble & Calibration):\nStatic mode: dùng fitted_model trên Cal-A/Cal-B\nOOF mode: _fit_oof_candidates() fit lại trên tr_a và tr_b"]
    P4 --> P5Check{"Phase 05: cfg.models.refit_on_train_cal == True\nvà có static cal_a, cal_b?"}
    P5Check -->|Có| TrainCalRefit["Nối Train + Cal-A + Cal-B (sau funnel.transform)\n_fit_oof_candidates() refit với best_params đã khóa\n(Val và OOS giữ nguyên không chạm tới)"]
    P5Check -->|Không| Export["ONNXBundleExporter.export() dùng tuned_candidates (Train-only)"]
    TrainCalRefit --> Export
```

---

## 3. Cấu hình (Configuration Contract)

Các tham số điều khiển Phase 03b và cơ chế refit nằm trong `ModelsConfig` (`[models]` trong `config.toml`, `src/quantautoml/common/config.py`):

| Khóa cấu hình (`[models]`) | Kiểu dữ liệu | Giá trị mặc định | Ràng buộc / Validation | Vai trò trong Phase 03b & Refit |
| :--- | :--- | :--- | :--- | :--- |
| `tuning_trials` | `int` | `50` | `>= 1` | Số lượng trial Optuna TPE chạy cho **mỗi** mô hình trong `selected_models`. |
| `n_wf_folds` | `int` | `5` | `>= 2` | Số fold Walk-Forward đồng thời là `max_resource` của `HyperbandPruner`. |
| `complexity_penalty` | `float` | `0.25` | `>= 0.0` | Hệ số phạt $\lambda_{\text{complexity}}$ nhân với `complexity_score()` trong hàm mục tiêu. Đặt `0.0` để tắt phạt độ phức tạp. |
| `ic_window` | `int \| None` | `None` | `>= 20` (hoặc `None`) | Độ dài cửa sổ con cho `fold_subwindow_ics()`; `None` tự động chọn $\max(20, \min(500, n // 4))$. |
| `random_state` | `int` | `42` | Số nguyên | Seed cơ sở cho `TPESampler` (`random_state + idx * 500`) và quá trình `fit()` của GBDT. |
| `device` | `Literal["auto", "cpu", "cuda"]` | `"auto"` | Thuộc tập literal | Thiết bị huấn luyện cho cả quá trình tuning lẫn các bước refit. |
| `refit_on_train_cal` | `bool` | `False` | Boolean | Cờ opt-in cho phép Phase 05 refit mô hình cuối trên `Train + Cal-A + Cal-B` sau khi đã khóa siêu tham số, trọng số ensemble và temperature. |
| `tuning_objective` | `Literal["ic_sharpe", "dual_head"]` | `"ic_sharpe"` | Thuộc tập literal | `"ic_sharpe"`: chạy 1 Optuna study chung; `"dual_head"`: chạy 2 Optuna study độc lập (Regime `-LogLoss` + Direction `IC Sharpe - α·LogLoss`) cho bài toán factorized odd-multiclass. |
| `regime_tuning_trials` | `int` | `40` | `>= 1` | Số lượng trial Optuna TPE dành cho **Study 1 (Regime Head)** khi `tuning_objective = "dual_head"`. |
| `regime_complexity_penalty` | `float` | `0.02` | `>= 0.0` | Hệ số phạt độ phức tạp $\lambda_{\text{reg}}$ cho đầu Regime (nhẹ hơn `complexity_penalty` để tránh underfit lớp biên). |
| `direction_logloss_weight` | `float` | `0.25` | `>= 0.0` | Trọng số phạt vượt chuẩn Binary LogLoss $\alpha_{\text{dir}}$ trong **Study 2 (Direction Head)** khi `tuning_objective = "dual_head"`. |
| `turnover_penalty` | `float` | `0.0` | `>= 0.0` | Hệ số phạt độ giật dự báo $\lambda_{\text{turn}} \cdot \overline{\text{churn}}$ trên các fold Walk-Forward, với $\text{churn}(\hat{y}) = \text{clip}(1 - \text{corr}(z_{t-1}, z_t), 0, 2)$ (bất biến thang đo). |
| `symmetry_penalty` | `float` | `0.0` | `>= 0.0` | Hệ số phạt lệch chiều $\lambda_{\text{sym}} \cdot \overline{\text{asym}}$ trên các fold Walk-Forward ($\left|\text{Recall}_+ - \text{Recall}_-\right|$ cho đầu nhị phân hoặc chênh lệch hit-rate quanh trung vị). |
| `balance_direction_prior` | `bool` | `True` | Boolean | Cân bằng trọng số 50/50 dương/âm theo từng tầng $z \ge 1$ qua `compute_direction_sample_weights` trong Study 2 (Direction Head) và mọi bước refit. |
| `tail_inversion_penalty` | `float` | `0.0` | `>= 0.0` | Hệ số phạt đảo chiều đuôi cực đoan $\lambda_{\text{tail}} \cdot \overline{\text{tail\_inv}}$ (`calc_tail_inversion_penalty`) trên các fold Walk-Forward cho cả single-study và Study 2 (Direction Head). |
| *(từ `[split]`)* `horizon_h` | `int` | *(bắt buộc)* | `>= 1` | Truyền vào `embargo_bars` của `ExpandingWalkForwardSplitter`. |

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.1. Không gian tìm kiếm tinh mịn (`_suggest_tuning_params`)

So với Phase 03a (Tournament dùng `n_estimators` rời rạc `[50, 100, 150, 250]`), `DeepOptunaTuner` mở rộng `n_estimators` thành lưới số nguyên mịn `[50, 300]` với bước nhảy `10`, đồng thời giữ nguyên cơ chế biên thích ứng theo kích thước tập huấn luyện $N$ (`adaptive_leaf_bounds`, `adaptive_child_weight_bounds` từ `tournament.py`):

| Mô hình | Siêu tham số | Phân phối / Khoảng gợi ý trong Deep Tuning |
| :--- | :--- | :--- |
| **LightGBM** | `n_estimators` | Int: `[50, 300]`, `step=10` |
| | `learning_rate` | Float log-uniform: `[0.01, 0.08]` |
| | `num_leaves` | Int: `[7, 47]` |
| | `max_depth` | Int: `[3, 7]` |
| | `subsample` | Float uniform: `[0.7, 1.0]` |
| | `colsample_bytree` | Float uniform: `[0.7, 1.0]` |
| | `min_child_samples` | Int: `[lo, hi]` với $\text{lo}=\max(10, \lfloor N/1000 \rfloor)$, $\text{hi}=\max(30, \min(300, \lfloor N/200 \rfloor))$ |
| | `reg_alpha`, `reg_lambda` | Float log-uniform: `[1e-3, 10.0]` |
| **XGBoost** | `n_estimators` | Int: `[50, 300]`, `step=10` |
| | `learning_rate` | Float log-uniform: `[0.01, 0.08]` |
| | `max_depth` | Int: `[3, 7]` |
| | `subsample` | Float uniform: `[0.7, 1.0]` |
| | `colsample_bytree` | Float uniform: `[0.7, 1.0]` |
| | `min_child_weight` | Int: `[lo, hi]` với $\text{lo}=\max(2, \lfloor N/5000 \rfloor)$, $\text{hi}=\max(15, \min(60, \lfloor N/1000 \rfloor))$ |
| | `reg_alpha`, `reg_lambda` | Float log-uniform: `[1e-3, 10.0]` |
| **CatBoost** | `n_estimators` | Int: `[50, 300]`, `step=10` |
| | `learning_rate` | Float log-uniform: `[0.01, 0.08]` |
| | `depth` | Int: `[3, 7]` |
| | `l2_leaf_reg` | Float log-uniform: `[2.0, 20.0]` |
| | `subsample` | Float uniform: `[0.7, 1.0]` |

---

### 4.2. Bộ lấy mẫu Multivariate TPE & Cắt tỉa Hyperband

Với mỗi mô hình thứ `idx` trong `models_to_tune`:
- **Sampler:** `optuna.samplers.TPESampler(multivariate=True, seed=cfg.random_state + idx * 500)` — mô hình hóa phân phối đồng thời giữa các siêu tham số tương tác mạnh (ví dụ `learning_rate` và `n_estimators`, `max_depth` và `num_leaves`).
- **Pruner:** `optuna.pruners.HyperbandPruner(min_resource=1, max_resource=cfg.n_wf_folds, reduction_factor=3)`.
- **Bảo vệ chống cắt sớm ở fold đầu tiên:**
  - Tại mỗi fold `step` ($0 \le \text{step} < \text{n\_wf\_folds}$), giá trị mục tiêu tích lũy `objective_val` được báo cáo qua `trial.report(objective_val, step=step)` trên **cùng thang đo chính xác** với hàm mục tiêu cuối cùng.
  - Chỉ kiểm tra cắt tỉa khi `step >= 1` (`if step >= 1 and trial.should_prune(): raise optuna.TrialPruned()`), đảm bảo mọi trial được đánh giá ít nhất 2 fold trước khi bị dừng.

---

### 4.3. Hàm mục tiêu Phạt Độ phức tạp (Complexity-Penalized IC Sharpe)

Trước vòng lặp fold, tuner tính trước điểm độ phức tạp $C(\theta) \in (0, 1]$ thông qua `candidate.complexity_score()` (`candidates.py`):
$$C(\theta) = 0.4 \cdot \text{clip01}\!\left(\frac{n_{\text{est}}}{500}\right) + 0.4 \cdot \text{clip01}(\text{structure}) + 0.2 \cdot \text{clip01}\!\left(\frac{\text{lr}}{0.3}\right)$$
trong đó $\text{clip01}(v) = \min(1.0, \max(0.01, v))$, và:
- LightGBM: $\text{structure} = \min(\text{num\_leaves}, 2^{\text{max\_depth}}) / 64$ (khi `max_depth > 0`, ngược lại $\text{num\_leaves} / 64$).
- XGBoost: $\text{structure} = \text{max\_depth} / 10$.
- CatBoost: $\text{structure} = \text{depth} / 10$.

Sau khi tích lũy danh sách `sub_ics` từ `fold_subwindow_ics()` qua các fold $0 \dots \text{step}$:
$$\text{IC\_Sharpe}_{\le \text{step}} = \text{calc\_ic\_sharpe}(\text{sub\_ics})$$
$$\text{objective\_val}_{\le \text{step}} = \text{IC\_Sharpe}_{\le \text{step}} - \lambda_{\text{complexity}} \cdot C(\theta) - \lambda_{\text{turn}} \cdot \overline{\text{churn}}_{\le \text{step}} - \lambda_{\text{sym}} \cdot \overline{\text{asym}}_{\le \text{step}} - \lambda_{\text{tail}} \cdot \overline{\text{tail\_inv}}_{\le \text{step}}$$
với $\lambda_{\text{complexity}} = \text{cfg.complexity\_penalty}$ (mặc định `0.25`), $\lambda_{\text{turn}} = \text{cfg.turnover\_penalty}$ (mặc định `0.0`), $\lambda_{\text{sym}} = \text{cfg.symmetry\_penalty}$ (mặc định `0.0`), và $\lambda_{\text{tail}} = \text{cfg.tail\_inversion\_penalty}$ (mặc định `0.0`). Ở chế độ `dual_head`, các khoản phạt persistence, symmetry & tail inversion được áp vào **Study 2 (Direction Head)** cùng thành phần $-\alpha_{\text{dir}}(\text{LL}_{\text{dir}} - \ln 2)$ và dùng `compute_direction_sample_weights(..., balance_prior=cfg.balance_direction_prior)`.

Khi trial hoàn tất toàn bộ fold không bị prune, tuner ghi `ic_sharpe` và `complexity` vào `trial.user_attrs` để tách biệt hiệu năng thô (`best_ic_sharpe`) khỏi điểm đã phạt (`best_score`).

---

### 4.4. Các Cơ chế Refit (Train Refit, OOF Refit & `refit_on_train_cal`)

Hệ thống phân tách chặt chẽ 3 ngữ cảnh refit để tối ưu hóa lượng dữ liệu sử dụng mà vẫn giữ tuyệt đối bất biến chống rò rỉ (RULE-1):

1. **Refit trên toàn bộ tập Train (cuối Phase 03b — `DeepOptunaTuner.tune`):**
   - Ngay sau khi `study.optimize()` kết thúc, tuner tạo một `BaseGBDCandidate` mới với `study.best_params` và gọi `refitted_model.fit(X, y)` trên toàn bộ `train_seg`.
   - Đối tượng `refitted_model` được lưu trong `TunedCandidate.fitted_model` và dùng trực tiếp ở chế độ Static 5-way để sinh dự đoán trên `Cal-A` và `Cal-B` (Phase 04).
2. **OOF Refit trong Phase 04 (`_fit_oof_candidates` trong `pipeline.py`):**
   - Khi splitter chạy ở chế độ OOF (`split.cal_a is None` và `split.oof_folds` có $\ge 2$ fold), Phase 04 **tuyệt đối không dùng** `fitted_model` đã fit trên toàn bộ `train_seg` (vì sẽ gây rò rỉ nội bộ).
   - Thay vào đó, `pipeline.py` lấy 2 fold cuối `tr_a, cal_a_idx = split.oof_folds[-2]` và `tr_b, cal_b_idx = split.oof_folds[-1]`, rồi gọi `_fit_oof_candidates()` để huấn luyện các bản sao mới với `cand.best_params` chỉ trên `tr_a` (dự đoán cho `cal_a_idx`) và chỉ trên `tr_b` (dự đoán cho `cal_b_idx`).
3. **Opt-in Refit trên `Train + Cal-A + Cal-B` trong Phase 05 (`cfg.models.refit_on_train_cal`):**
   - Mặc định là `False`. Chỉ kích hoạt trong `run_pipeline()` ngay trước bước `ONNXBundleExporter.export()` khi đồng thời thỏa mãn:
     - `cfg.models.refit_on_train_cal is True`,
     - `split.cal_a is not None` và `split.cal_b is not None` (chế độ Static 5-way),
     - Nhãn `y` đầy đủ trên cả `train`, `cal_a`, `cal_b`.
   - Tại thời điểm này, mọi quyết định chọn mô hình, siêu tham số (`best_params`), trọng số ensemble (`ensemble_result`) và nhiệt độ hiệu chuẩn (`calibration_result`) **đều đã được khóa cố định**.
   - Pipeline áp dụng `funnel.transform()` (nếu có) lên `train`, `cal_a`, `cal_b`, nối theo `axis=0` thành `X_refit`, `y_refit`, và gọi `_fit_oof_candidates()` trên toàn bộ chỉ số `0..len(X_refit)-1` để thu về `packaging_candidates`.
   - Hai tập `Val` (dùng kiểm tra sai số số học ONNX) và `OOS` (dùng backtest mù) hoàn toàn không bị chạm tới. Lưu ý: thống kê drift đầu vào của `ONNXBundleExporter` vẫn được tính trên `split.train.X`.

---

## 5. Data Contracts & Artifacts

### 5.1. Pydantic Schemas (`models/tuner.py`)

| Schema | Cấu hình Pydantic | Các trường dữ liệu |
| :--- | :--- | :--- |
| `TunedCandidate` | `frozen=True`, `arbitrary_types_allowed=True` | `model_name: str`, `best_params: dict[str, Any]`, `best_score: float`, `best_ic_sharpe: float`, `complexity_score: float`, `fitted_model: BaseGBDCandidate` |
| `TuningResult` | `frozen=True`, `arbitrary_types_allowed=True` | `tuned_candidates: list[TunedCandidate]`, `study_summaries: dict[str, Any]` |

Mỗi mục trong `study_summaries[model_name]` là một dictionary gồm 4 khóa:
- `n_trials: int` — tổng số trial đã chạy (bao gồm cả pruned).
- `n_pruned: int` — số trial có trạng thái `optuna.trial.TrialState.PRUNED`.
- `best_score: float` — giá trị mục tiêu tốt nhất (đã trừ phạt độ phức tạp).
- `best_params: dict[str, Any]` — bộ siêu tham số tối ưu.

### 5.2. Artifact xuất ra dưới `runs/<run>/`

- **`03_models/03_tuning_report.json`** (đăng ký trong `00_run_manifest.json` dưới `"phase": "03_models"`, khóa `"tuning_report"`):
  - `tuned_candidates`: danh sách bản ghi đã loại bỏ đối tượng `fitted_model` không tuần tự hóa JSON, chỉ giữ lại `model_name`, `best_params`, `best_score`, `best_ic_sharpe`, `complexity_score`.
  - `study_summaries`: từ điển tóm tắt Optuna study cho từng mô hình đã tinh chỉnh.

---

## 6. Invariants, Hard Gates & Exceptions

| Quy tắc / Ngoại lệ | Cơ chế thực thi trong mã nguồn |
| :--- | :--- |
| **RULE-1 (Zero Look-Ahead Leakage)** | `DeepOptunaTuner.tune()` chỉ chạy trên `train_seg` với `embargo_bars = cfg.split.horizon_h`. Ở chế độ OOF, Phase 04 tạo bản sao fit riêng trên `tr_a`/`tr_b` qua `_fit_oof_candidates()`. Khi bật `refit_on_train_cal=True`, quá trình refit chỉ dùng `Train + Cal-A + Cal-B` sau khi toàn bộ tham số đã khóa; `Val` và `OOS` tuyệt đối không tham gia fit. |
| **Rank Metric Consistency** | Hàm mục tiêu của Optuna tối đa hóa `calc_ic_sharpe(sub_ics)` dựa trên Spearman Rank IC theo cửa sổ con, trừ đi `complexity_penalty * complexity_score`. |
| **Numerical Precision Contract** | Mọi mô hình refit đi qua `create_candidate()` với `X` ép kiểu `np.float32`; riêng `LightGBMCandidate` tự động chạy `_quantize_booster_to_float32()` sau mỗi lần `fit()` (cả trong tuning lẫn refit) để đảm bảo sai số Python vs ONNX $< 10^{-4}$. |
| **Pruning Guard** | `if step >= 1 and trial.should_prune()` ngăn Hyperband loại bỏ nhầm trial chỉ dựa trên 1 fold đầu tiên duy nhất. |
| **`InvalidDataError`** | Ném khi: `task_type == TaskType.UNSUPERVISED`, `models_to_tune` rỗng, `n_samples < 20`, tên mô hình không được hỗ trợ trong `_suggest_tuning_params()`, hoặc cấu hình `ExpandingWalkForwardSplitter` / `ic_window` không hợp lệ. |
| **`ModelError`** | Ném nếu bất kỳ fold huấn luyện hoặc quá trình refit nào chỉ chứa `< 2` lớp nhãn duy nhất. |

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### Mã nguồn (Source Files)
- [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py) — `ModelsConfig` (`tuning_trials`, `complexity_penalty`, `refit_on_train_cal`, `ic_window`, `device`, `random_state`).
- [`src/quantautoml/models/tuner.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/tuner.py) — `DeepOptunaTuner`, `TunedCandidate`, `TuningResult`, `_suggest_tuning_params()`.
- [`src/quantautoml/models/candidates.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/candidates.py) — `create_candidate()`, `complexity_score()`, `_complexity()`, `_quantize_booster_to_float32()`.
- [`src/quantautoml/models/tournament.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/tournament.py) — `fold_subwindow_ics()`, `adaptive_leaf_bounds()`, `adaptive_child_weight_bounds()`.
- [`src/quantautoml/models/validation.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/validation.py) — `ExpandingWalkForwardSplitter`.
- [`src/quantautoml/pipeline.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py) — Phase 03b tuning & xuất `03_tuning_report.json` (dòng 157–189), OOF refit Phase 04 (dòng 219–236), `refit_on_train_cal` Phase 05 (dòng 321–348), và helper `_fit_oof_candidates()` (dòng 500–521).

### Kiểm thử (Test Files)
- [`tests/unit/test_tuner.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_tuner.py) — Kiểm thử `DeepOptunaTuner`, Multivariate TPE, Hyperband pruning, complexity penalty và refit trên tập Train.
- [`tests/unit/test_candidates.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_candidates.py) — Kiểm thử `complexity_score()`, float32 quantization và hợp đồng wrapper.
- [`tests/unit/test_models_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_models_config.py) — Kiểm định cấu hình `ModelsConfig` bao gồm `tuning_trials`, `complexity_penalty`, `refit_on_train_cal`.
- [`tests/unit/test_pipeline_packaging.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_pipeline_packaging.py) — Kiểm thử tích hợp đường ống đóng gói và cơ chế `refit_on_train_cal`.
- [`tests/integration/test_zero_leakage_models.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_zero_leakage_models.py) — Kiểm thử tích hợp bất biến Zero Look-Ahead Leakage (RULE-1) cho tuning và các bước huấn luyện mô hình.

---

## 8. Bổ sung v1.4 (Dual-Head Optuna Tuning: `models.tuning_objective = "dual_head"`)

Khi `cfg.tuning_objective == "dual_head"`, `cfg.multiclass_mode == "factorized"`, và tập nhãn Train là bài toán đa lớp đối xứng lẻ ($C \ge 3$ lẻ, đủ $\ge 2$ trạng thái $z$ và $\ge 2$ chiều trong $\{z \ge 1\}$), `DeepOptunaTuner.tune(..., regime_feature_idx=..., direction_feature_idx=...)` chạy **2 Optuna Study độc lập** trên cùng bộ `ExpandingWalkForwardSplitter(embargo_bars=horizon_h)` cho từng mô hình được chọn:

1. **Study 1 — Regime Head (`n_trials = cfg.regime_tuning_trials`, seed `random_state + idx * 500`):**
   - Không gian tìm kiếm rộng hơn (`_suggest_regime_tuning_params`): `n_estimators` trong `[50, 400]` (step 10), `learning_rate` trong `[0.01, 0.10]`, `max_depth` / `depth` trong `[3, 8]`, LightGBM `num_leaves` trong `[7, 63]`, `colsample_bytree` trong `[0.6, 1.0]`, CatBoost `l2_leaf_reg` trong `[1.0, 20.0]`.
   - Trên từng fold `(tr, te)`: fit đầu Regime trên `(X_reg[tr], z[tr])` với trọng số power-balanced (`regime_balance_power`), dự báo `q_tilde` trên `X_reg[te]`, áp dụng **Bayes prior-shift inversion** $q_{\text{obs}} = \text{normalize}(\max(q_{\text{tilde}}, 10^{-7}) \cdot w^{-1})$ giống hệt lúc suy luận thực tế, rồi tính unweighted multiclass LogLoss trên `z[te]`.
   - Hàm mục tiêu tại bước `step`:
     $$\text{obj}_{\text{reg}} = -\overline{\text{LogLoss}}(q_{\text{obs}}, z) - \text{regime\_complexity\_penalty} \cdot C(\theta_{\text{reg}})$$
     với `HyperbandPruner` chỉ cắt tỉa từ `step >= 1`.

2. **Study 2 — Direction Head (`n_trials = cfg.tuning_trials`, seed `random_state + idx * 500 + 250`):**
   - Dùng không gian regularization chặt `_suggest_tuning_params` (`n_estimators: 50..300`, `depth: 3..7`).
   - Trên từng fold `(tr, te)`: lọc lát cắt non-neutral $\{z \ge 1\}$, fit đầu Direction nhị phân trên `(X_dir[tr & {z>=1}], d)` với trọng số $w_{\text{dir}} \propto z^{\text{direction\_tier\_power}}$, dự báo $p_{\text{dir}}$ trên `X_dir[te & {z>=1}]`.
   - Tích lũy `fold_subwindow_ics(p_dir, y[te & {z>=1}], ic_window=cfg.ic_window)` và binary LogLoss $\overline{\text{LL}}_{\text{dir}}$ so với $d$.
   - Hàm mục tiêu tại bước `step`:
     $$\text{obj}_{\text{dir}} = \text{IC\_Sharpe}_{\text{dir}} - \text{direction\_logloss\_weight} \cdot (\overline{\text{LL}}_{\text{dir}} - \ln 2) - \text{complexity\_penalty} \cdot C(\theta_{\text{dir}})$$

3. **Refit & Schema đầu ra:**
   - Refit 1 `FactorizedGBDCandidate` cuối trên toàn bộ `Train` với `regime_params=best_reg`, `direction_params=best_dir`, `regime_feature_idx`, `direction_feature_idx`.
   - `TunedCandidate.best_params` lưu cấu trúc lồng `{"regime": best_reg, "direction": best_dir}`; `study_summaries[model_name]` lưu `"mode": "dual_head"` kèm 2 nhánh chi tiết `"regime"` (`n_trials`, `n_pruned`, `best_score`, `best_logloss`, `best_params`) và `"direction"` (`n_trials`, `n_pruned`, `best_score`, `best_ic_sharpe`, `best_logloss`, `best_params`).
   - Phase 04 (OOF refit) và Phase 05 (`refit_on_train_cal`) dùng `unpack_head_params(cand.best_params)` cùng `regime_feature_idx` / `direction_feature_idx` để tái dựng chính xác cấu trúc 2 đầu.
   - Khi `tuning_objective == "ic_sharpe"` hoặc bài toán không thỏa factorized odd-multiclass, tuner tự động chạy luồng 1-study truyền thống (vẫn giữ truyền `regime_feature_idx` / `direction_feature_idx` nếu có).
- **Kiểm thử hợp đồng:** `tests/unit/test_dual_head_contracts.py`.
