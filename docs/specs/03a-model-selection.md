# Đặc tả kỹ thuật: Lựa chọn Mô hình — GBDT Trio Tournament & Decision Engine (Phase 03a)

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

Tài liệu này đặc tả phần đầu của **Phase 03 (`03_models`)** trong Quant AutoML Pipeline, chịu trách nhiệm đánh giá công bằng giữa các ứng viên thuộc nhóm **Modern GBDT Trio** (`lightgbm`, `xgboost`, `catboost`) trên tập huấn luyện và đưa ra quyết định có cấu trúc: **chọn một mô hình tốt nhất (`single_model`)** hay **kết hợp thành tổ hợp (`ensemble`, $K \le 3$)**.

**Phạm vi bao gồm:**
- Lớp bao thống nhất cho các mô hình GBDT (`BaseGBDCandidate`, `LightGBMCandidate`, `XGBoostCandidate`, `CatBoostCandidate`, `create_candidate`, `resolve_device`).
- Bộ chia chuỗi thời gian mở rộng có embargo (`ExpandingWalkForwardSplitter`).
- Giải đấu ngân sách đồng đều (`ModelTournament`) sử dụng `RandomSampler` trên chuỗi Walk-Forward với thước đo **Spearman Rank IC** và **IC Sharpe**.
- Động cơ quyết định 3 cổng cứng (`ModelDecisionEngine`): Đa dạng tương quan (kèm cắt tỉa tham lam), Độ lợi biên (Marginal Gain), và Tính nhất quán Walk-Forward (WF Consistency) nhằm thực thi nguyên tắc **Earn Its Place**.
- Điều phối trong `run_pipeline()` và xuất các báo cáo JSON (`01_tournament_report.json`, `02_decision_report.json`).

**Ngoài phạm vi:** Tinh chỉnh siêu tham số sâu bằng Optuna Multivariate TPE & Hyperband (xem [`03-tuning.md`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/specs/03-tuning.md)) và tối ưu hóa trọng số SLSQP / hiệu chuẩn xác suất (Phase 04).

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    In["Input: train_seg (X_train: float32, y_train) + task_type + horizon_h"] --> Guard{"y_train is None hoặc UNSUPERVISED?"}
    Guard -->|Có| Err["Raise InvalidDataError"]
    Guard -->|Không| SingleCheck{"len(unique(enabled_models)) == 1?"}
    SingleCheck -->|Có| SkipTour["Bỏ qua ModelTournament (0 trial)\nDecisionType.SINGLE_MODEL\nselected_models = [only_model]"]
    SkipTour --> Art2
    SingleCheck -->|Không| Split["ExpandingWalkForwardSplitter\n(n_folds=cfg.n_wf_folds, min_train_ratio=0.5, embargo_bars=horizon_h)"]

    Split --> Loop["ModelTournament.run()\nDuyệt từng model trong enabled_models"]
    Loop --> Optuna["Optuna Study (direction='maximize')\nRandomSampler(seed=random_state + model_idx*1000)\nn_trials = cfg.tournament_trials"]
    Optuna --> Sample["_sample_params(trial, model_name, n_samples)\n+ adaptive_leaf_bounds / adaptive_child_weight_bounds"]
    Sample --> WFEval["Trên mỗi Walk-Forward fold:\n1. create_candidate() & fit(X[train_idx], y[train_idx])\n2. predict(X[test_idx]) -> float32 score\n3. calc_rank_ic() & fold_subwindow_ics()"]
    WFEval --> Score["Tính mean_ic & ic_sharpe = calc_ic_sharpe(sub_ics)\nLưu TrialScore & OOF predictions"]
    Score --> Rank["Xếp hạng theo (ic_sharpe, mean_ic) giảm dần\nTạo TournamentResult"]

    Rank --> Art1["Ghi 03_models/01_tournament_report.json"]
    Rank --> DE["ModelDecisionEngine.evaluate(tournament_result, train_seg.y)"]

    DE --> TopK["Chọn tối đa K <= 3 mô hình đứng đầu\n(best_per_model sắp giảm dần)"]
    TopK --> G1["Cổng 1 — Diversity & Greedy Pruning:\nTính mean per-fold Spearman corr giữa các cặp\nLoại mô hình yếu hơn nếu rho >= diversity_threshold"]
    G1 --> ActiveCheck{"Còn >= 2 mô hình active?"}
    ActiveCheck -->|Không| Fallback["DecisionType.SINGLE_MODEL\nselected_models = [best_single_name]"]
    ActiveCheck -->|Có| EnsPred["Tạo dự đoán Equal-Weight Ensemble:\nTrung bình rankdata(pred) / fold_len trong từng fold"]
    EnsPred --> G2["Cổng 2 — Marginal Gain:\nic_ens - ic_single >= marginal_gain_threshold"]
    EnsPred --> G3["Cổng 3 — WF Consistency:\nTỷ lệ fold (ic_ens > ic_single + 1e-12) >= wf_consistency_threshold"]
    G2 --> FinalGate{"Cả 3 cổng đều PASS?"}
    G3 --> FinalGate
    FinalGate -->|Có| EnsOut["DecisionType.ENSEMBLE\nselected_models = active_models"]
    FinalGate -->|Không| Fallback

    EnsOut --> Art2["Ghi 03_models/02_decision_report.json"]
    Fallback --> Art2
    Art2 --> Next["Chuyển selected_models sang DeepOptunaTuner (Phase 03b)"]
```

---

## 3. Cấu hình (Configuration Contract)

Các tham số điều khiển Phase 03a nằm trong khối `[models]` của file `config.toml`, được kiểm định nghiêm ngặt bởi `ModelsConfig` (Pydantic v2, `frozen=True`, `extra="forbid"`) trong `src/quantautoml/common/config.py`. Ngoài ra, `embargo_bars` được lấy trực tiếp từ `split.horizon_h`.

| Khóa cấu hình (`[models]`) | Kiểu dữ liệu | Giá trị mặc định | Ràng buộc / Validation | Vai trò trong Phase 03a |
| :--- | :--- | :--- | :--- | :--- |
| `tournament_trials` | `int` | `30` | `>= 1` | Số lượng trial ngẫu nhiên cấp cho **mỗi** mô hình trong `enabled_models`. |
| `n_wf_folds` | `int` | `5` | `>= 2` | Số fold mở rộng trong `ExpandingWalkForwardSplitter`. |
| `diversity_threshold` | `float` | `0.88` | `(0.0, 1.0]` | Ngưỡng tương quan Spearman cặp tối đa cho phép. Cặp có $\rho \ge \text{threshold}$ sẽ bị cắt tỉa mô hình yếu hơn (tương đương độ đa dạng $1 - \rho > 0.12$). |
| `marginal_gain_threshold` | `float` | `0.015` | `>= 0.0` | Độ chênh lệch Rank IC tối thiểu ($\text{IC}_{\text{ens}} - \text{IC}_{\text{single}}$) để kích hoạt Ensemble. |
| `wf_consistency_threshold` | `float` | `0.60` | `(0.0, 1.0]` | Tỷ lệ tối thiểu số fold Walk-Forward mà Equal-Weight Ensemble vượt trội chặt chẽ Single Best Model. |
| `ic_window` | `int \| None` | `None` | `>= 20` (hoặc `None`) | Độ dài cửa sổ con tính `fold_subwindow_ics`. Nếu `None`, tự động chọn $\max(20, \min(500, n // 4))$. |
| `random_state` | `int` | `42` | Số nguyên | Seed cơ sở cho `RandomSampler` và quá trình huấn luyện GBDT. |
| `device` | `Literal["auto", "cpu", "cuda"]` | `"auto"` | Thuộc tập literal | Thiết bị tính toán (`auto` tự dò GPU qua `nvidia-smi -L`). |
| `enabled_models` | `list[str]` | `["lightgbm", "xgboost", "catboost"]` | Không rỗng; mỗi phần tử thuộc `{"lightgbm", "xgboost", "catboost"}` | Danh sách các họ mô hình GBDT tham gia giải đấu. Nếu chỉ có đúng 1 mô hình duy nhất (sau khử trùng lặp), `run_models_stage` tự động bỏ qua `ModelTournament` (0 trial) và đi thẳng sang `DeepOptunaTuner`. |
| `tuning_objective` | `Literal["ic_sharpe", "dual_head"]` | `"ic_sharpe"` | Thuộc tập literal | Hàm mục tiêu cho Tournament & Tuning: `"ic_sharpe"` (mặc định) hoặc `"dual_head"` (kết hợp phạt LogLoss trong Tournament và tách 2 study Optuna ở Phase 03b). |
| `tournament_logloss_weight` | `float` | `0.25` | `>= 0.0` | Trọng số phạt vượt chuẩn LogLoss đa lớp trong Tournament khi `tuning_objective = "dual_head"` trên bài toán đa lớp: $\text{obj} = \text{ic\_sharpe} - w_{\text{ll}} \cdot (\text{mean\_logloss} - \ln C)$. |
| `balance_direction_prior` | `bool` | `True` | Boolean | Cân bằng trọng số 50/50 giữa chiều dương và chiều âm trong từng tầng độ lớn $z \ge 1$ của Direction Head (`compute_direction_sample_weights`) nhằm triệt tiêu thiên kiến xu hướng bull/bear lịch sử của tập Train mà vẫn giữ nguyên tỷ lệ trọng số tầng $z^{\gamma}$. |
| `tail_inversion_penalty` | `float` | `0.0` | `>= 0.0` | Trọng số phạt đảo chiều đuôi cực đoan (`calc_tail_inversion_penalty`: phạt khi phân vị D9 thấp hơn D7–D8 hoặc D0 cao hơn D1–D2, bất biến thang đo theo $\sigma_y$) trong `ModelTournament` và `DeepOptunaTuner`. |
| *(từ `[split]`)* `horizon_h` | `int` | *(bắt buộc)* | `>= 1` | Truyền vào `embargo_bars` của `ExpandingWalkForwardSplitter` để chặn rò rỉ nhãn tương lai giữa train fold và test fold. |

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.1. Hợp đồng thống nhất cho GBDT Trio (`candidates.py`)

Mọi mô hình kế thừa từ `BaseGBDCandidate` và được khởi tạo qua factory `create_candidate(name, task_type, params, random_state, device)`.

1. **Xác định thiết bị (`resolve_device`):**
   - `"auto"` gọi `_cuda_available()` (cache 1 lần bằng `@lru_cache(maxsize=1)`): kiểm tra `nvidia-smi -L` với timeout 3 giây; trả về `"cuda"` nếu `returncode == 0` và stdout không rỗng, ngược lại `"cpu"`.
2. **Mã hóa nhãn (`_encode_labels`):**
   - Ánh xạ nhãn đầu vào $y$ sang các số nguyên liên tiếp $0, \dots, k-1$ (`np.int32`) bằng `np.unique(..., return_inverse=True)` (bắt buộc cho XGBoost) và lưu mảng nhãn gốc tăng dần vào `self.classes_`.
   - Nếu số lớp duy nhất trong tập huấn luyện $< 2$, ném `ModelError`.
3. **Chuẩn hóa điểm xếp hạng liên tục (`predict`):**
   - `predict_proba(X)` luôn ép `X` sang `np.float32` và trả về mảng xác suất hình dạng `(n_samples, n_classes)` kiểu `np.float32`.
   - `predict(X)` tạo điểm số 1D `np.float32` dùng cho Spearman Rank IC:
     - `BINARY_CLASSIFICATION`: trả về xác suất lớp dương `probs[:, 1].copy()`.
     - `MULTICLASS_CLASSIFICATION`: trả về giá trị kỳ vọng theo nhãn gốc:
       $$\hat{s}_i = \sum_{c \in \text{classes\_}} c \cdot P(y_i = c) = \text{probs} \cdot \text{classes\_}$$
4. **Cấu hình mặc định & Đặc thù từng thư viện:**
   - **`LightGBMCandidate` (`"lightgbm"`):**
     - Mặc định: `n_estimators=100`, `learning_rate=0.05`, `num_leaves=31`, `max_depth=-1`, `verbose=-1`, `n_jobs=-1`.
     - `objective`: `"binary"` nếu là bài toán nhị phân **hoặc** fold huấn luyện chỉ có đúng 2 lớp; ngược lại `"multiclass"`.
     - **Lượng tử hóa Float32 ngay sau `fit()` (`_quantize_booster_to_float32`):** LightGBM lưu ngưỡng tách cây (`threshold=`) và giá trị lá (`leaf_value=`) ở `float64`, trong khi ONNX `TreeEnsembleClassifier` dùng `float32`. Phương thức này đọc `model_to_string()`, bỏ dòng `tree_sizes=`, ép toàn bộ `threshold` (giữ nguyên giá trị sentinel `-1e-35` của `zero_as_missing` trong sai số `< 1e-40`) và `leaf_value` về `float(np.float32(...))` rồi nạp lại `lgb.Booster`. Điều này đảm bảo Python và ONNX Runtime rẽ nhánh giống hệt nhau trên các mẫu biên.
   - **`XGBoostCandidate` (`"xgboost"`):**
     - Mặc định: `n_estimators=100`, `learning_rate=0.05`, `max_depth=6`, `tree_method="hist"`, `verbosity=0`.
     - Thiết bị: `device="cuda"` khi `self.device == "cuda"`, ngược lại `n_jobs=-1`.
     - `eval_metric`: `"logloss"` (nhị phân) hoặc `"mlogloss"` (đa lớp).
   - **`CatBoostCandidate` (`"catboost"`):**
     - Mặc định: `iterations=n_estimators` (100), `learning_rate=0.05`, `depth=6`, `verbose=0`, `allow_writing_files=False`. Ánh xạ khóa `n_estimators` sang `iterations`.
     - Thiết bị: `task_type="GPU"` khi `self.device == "cuda"`, ngược lại `thread_count=-1`.
     - Tự động đặt `bootstrap_type="Bernoulli"` (qua `setdefault`) khi có tham số `subsample` (vì bootstrap mặc định `Bayesian` của CatBoost không hỗ trợ `subsample`).
     - `loss_function`: `"Logloss"` (nhị phân) hoặc `"MultiClass"` (đa lớp).
5. **Điểm độ phức tạp (`complexity_score`):**
   - Được định nghĩa chuẩn hóa trong $(0, 1]$ bằng công thức kết hợp (dùng trong Phase 03b Tuning):
     $$\text{clip01}(v) = \min(1.0, \max(0.01, v))$$
     $$\text{complexity} = 0.4 \cdot \text{clip01}\!\left(\frac{n_{\text{est}}}{500}\right) + 0.4 \cdot \text{clip01}(\text{structure}) + 0.2 \cdot \text{clip01}\!\left(\frac{\text{lr}}{0.3}\right)$$
   - Trong đó $\text{structure}$ bằng $\min(\text{num\_leaves}, 2^{\text{max\_depth}}) / 64$ cho LightGBM (nếu `max_depth > 0`, ngược lại $\text{num\_leaves}/64$), $\text{max\_depth}/10$ cho XGBoost, và $\text{depth}/10$ cho CatBoost.

---

### 4.2. Chia Walk-Forward Mở rộng có Embargo (`ExpandingWalkForwardSplitter`)

Với tổng số mẫu $N$ của `train_seg`, `n_folds = cfg.n_wf_folds`, `min_train_ratio = 0.5`, `embargo_bars = cfg.split.horizon_h`:
- Độ dài tập huấn luyện ban đầu: $L_0 = \lfloor N \cdot 0.5 \rfloor$ (yêu cầu $L_0 > \text{embargo\_bars}$).
- Tổng số mẫu kiểm tra: $N_{\text{test}} = N - L_0$ (yêu cầu $N_{\text{test}} \ge \text{n\_folds}$).
- Với mỗi fold $k \in \{0, 1, \dots, \text{n\_folds} - 1\}$:
  $$\text{test\_start}_k = L_0 + \left\lfloor \frac{k \cdot N_{\text{test}}}{\text{n\_folds}} \right\rfloor, \qquad \text{test\_end}_k = \begin{cases} L_0 + \left\lfloor \frac{(k+1) \cdot N_{\text{test}}}{\text{n\_folds}} \right\rfloor & k < \text{n\_folds} - 1 \\ N & k = \text{n\_folds} - 1 \end{cases}$$
  $$\text{train\_end}_k = \text{test\_start}_k - \text{embargo\_bars}$$
- Trả về cặp mảng chỉ số tăng nghiêm ngặt kiểu `np.int32`: `train_idx = [0, train_end_k)` và `test_idx = [test_start_k, test_end_k)`. Không bao giờ xáo trộn dữ liệu (`shuffle=False`).

---

### 4.3. Giải đấu Ngân sách Đồng đều (`ModelTournament`)

- **Độc lập và công bằng:** Mỗi mô hình `model_name` ở vị trí `model_idx` trong `cfg.enabled_models` chạy một Optuna Study riêng với `RandomSampler(seed=cfg.random_state + model_idx * 1000)` và đúng `cfg.tournament_trials` thử nghiệm.
- **Không gian tìm kiếm có biên thích ứng kích thước mẫu (`_sample_params`):**
  - Biên thích ứng chống quá khớp trên tập dữ liệu lớn:
    - LightGBM `adaptive_leaf_bounds(N)`: $\text{lo} = \max(10, \lfloor N/1000 \rfloor)$, $\text{hi} = \max(30, \min(300, \lfloor N/200 \rfloor))$, trả về $(\text{lo}, \max(\text{lo}, \text{hi}))$.
    - XGBoost `adaptive_child_weight_bounds(N)`: $\text{lo} = \max(2, \lfloor N/5000 \rfloor)$, $\text{hi} = \max(15, \min(60, \lfloor N/1000 \rfloor))$, trả về $(\text{lo}, \max(\text{lo}, \text{hi}))$.

| Mô hình | Siêu tham số | Phân phối / Khoảng lấy mẫu trong Tournament |
| :--- | :--- | :--- |
| **LightGBM** | `n_estimators` | Categorical: `[50, 100, 150, 250]` |
| | `learning_rate` | Float log-uniform: `[0.01, 0.08]` |
| | `num_leaves` | Int: `[7, 47]` |
| | `max_depth` | Int: `[3, 7]` |
| | `min_child_samples` | Int: `[leaf_lo, leaf_hi]` (`adaptive_leaf_bounds`) |
| | `subsample`, `colsample_bytree` | Float uniform: `[0.7, 1.0]` |
| | `reg_alpha`, `reg_lambda` | Float log-uniform: `[1e-3, 10.0]` |
| **XGBoost** | `n_estimators` | Categorical: `[50, 100, 150, 250]` |
| | `learning_rate` | Float log-uniform: `[0.01, 0.08]` |
| | `max_depth` | Int: `[3, 7]` |
| | `min_child_weight` | Int: `[cw_lo, cw_hi]` (`adaptive_child_weight_bounds`) |
| | `subsample`, `colsample_bytree` | Float uniform: `[0.7, 1.0]` |
| | `reg_alpha`, `reg_lambda` | Float log-uniform: `[1e-3, 10.0]` |
| **CatBoost** | `n_estimators` | Categorical: `[50, 100, 150, 250]` |
| | `learning_rate` | Float log-uniform: `[0.01, 0.08]` |
| | `depth` | Int: `[3, 7]` |
| | `l2_leaf_reg` | Float log-uniform: `[2.0, 20.0]` |
| | `subsample` | Float uniform: `[0.7, 1.0]` |

- **Đánh giá trên cửa sổ con (`fold_subwindow_ics`):**
  - Để tránh ước lượng độ lệch chuẩn không ổn định chỉ từ 2–5 giá trị IC cấp fold và tránh Nghịch lý Simpson trên chuỗi intraday dài, mỗi fold có độ dài $n \ge 40$ (`_MIN_FOLD_FOR_SUBWINDOWS`) được chia thành các cửa sổ không chồng lấp độ dài `sub_w`:
    - Nếu `ic_window` được cấu hình: $\text{sub\_w} = \min(\text{ic\_window}, \max(20, \lfloor n / 4 \rfloor))$.
    - Nếu `ic_window` là `None`: $\text{sub\_w} = \max(20, \min(500, \lfloor n / 4 \rfloor))$.
  - Nếu $\lfloor n / \text{sub\_w} \rfloor \ge 2$ và có ít nhất 2 cửa sổ hợp lệ (không `NaN`) từ `calc_rolling_ic(pred, y_fold, window=sub_w)`, trả về danh sách các giá trị IC cửa sổ con đó; ngược lại fallback về `[calc_rank_ic(pred, y_fold)[0]]`.
- **Hàm mục tiêu & Xếp hạng:**
  - `mean_ic = mean(fold_ics)` (trung bình Rank IC trên các fold).
  - `ic_sharpe = calc_ic_sharpe(sub_ics)` với `annualization_factor=1.0`, tức $\text{ICIR} = \mu(\text{sub\_ics}) / \sigma_{\text{ddof}=1}(\text{sub\_ics})$ (trả về `0.0` nếu `< 2` điểm hợp lệ hoặc $\sigma \le 10^{-12}$).
  - Các trial của từng mô hình và bảng xếp hạng tổng (`rankings`) đều được sắp xếp giảm dần theo tuple `(ic_sharpe, mean_ic)`. Dự đoán OOF (`oof_predictions[model_name]`) được lưu từ trial tốt nhất của mỗi mô hình.

---

### 4.4. Động cơ Quyết định 3 Cổng Cứng (`ModelDecisionEngine`)

Đầu vào là `TournamentResult` và mảng nhãn `y_true` của `train_seg`. Các mô hình trong `best_per_model` được sắp xếp giảm dần theo `(ic_sharpe, mean_ic)` và lấy tối đa $K \le 3$ ứng viên hàng đầu (`candidate_models`).

1. **Trường hợp biên:**
   - Rỗng: trả về `SINGLE_MODEL`, `selected_models=[]`.
   - Chỉ có 1 mô hình: trả về `SINGLE_MODEL`, `selected_models=[best_single_name]`, `diversity_score=1.0`, `marginal_gain=0.0`, `wf_consistency=1.0`.
2. **Cổng 1 — Đa dạng & Cắt tỉa tham lam (`_prune_correlated_candidates`):**
   - Khôi phục lát cắt từng fold (`fold_slices`) từ `fold_test_lens` (nếu rỗng thì dùng `[n_test]`; ném `InvalidDataError` nếu `sum(fold_lens) != n_test`).
   - Với mọi cặp $(m_1, m_2)$ trong `candidate_models`, tính trung bình tương quan Spearman theo từng fold để tránh sai lệch do dịch chuyển thang đo giữa các fold:
     $$\bar{\rho}(m_1, m_2) = \frac{1}{F} \sum_{f=1}^{F} \rho_{\text{Spearman}}\!\left(\hat{y}^{(m_1)}_f, \hat{y}^{(m_2)}_f\right)$$
   - Lặp chừng nào còn $\ge 2$ mô hình đang hoạt động (`active`): tìm tất cả cặp vi phạm $\bar{\rho}(m_1, m_2) \ge \text{diversity\_threshold}$. Nếu có, chọn cặp có $(\bar{\rho}, j)$ lớn nhất (tương quan cao nhất; hòa thì ưu tiên loại mô hình xếp hạng thấp hơn $j$), loại mô hình yếu hơn $m_2$ khỏi `active` và ghi vào `pruned_models`.
   - Nếu sau cắt tỉa còn $< 2$ mô hình `active`: lập tức fallback về `SINGLE_MODEL` với `diversity_score = 1.0 - max(pairwise_corrs.values())`, `marginal_gain = 0.0`, `wf_consistency = 0.0`.
   - Ngược lại, `diversity_score = 1.0 - max(active_corrs)`.
3. **Tạo dự đoán Equal-Weight Ensemble chuẩn hóa thứ hạng trong từng fold:**
   - Trên mỗi fold $f$ độ dài $L_f$:
     $$\hat{y}^{\text{ens}}_f = \frac{1}{|A|} \sum_{m \in A} \frac{\text{rankdata}(\hat{y}^{(m)}_f)}{L_f}$$
4. **Cổng 2 — Độ lợi biên (Marginal Gain):**
   - $\text{marginal\_gain} = \text{RankIC}(\hat{y}^{\text{ens}}, y_{\text{test}}) - \text{RankIC}(\hat{y}^{\text{single\_best}}, y_{\text{test}})$.
   - Đạt khi $\text{marginal\_gain} \ge \text{cfg.marginal\_gain\_threshold}$ (mặc định `0.015`).
5. **Cổng 3 — Tính nhất quán Walk-Forward (WF Consistency):**
   - Đếm số fold mà $\text{RankIC}(\hat{y}^{\text{ens}}_f, y_f) > \text{RankIC}(\hat{y}^{\text{single\_best}}_f, y_f) + 10^{-12}$ (`_TIE_TOL`, yêu cầu vượt trội nghiêm ngặt, không tính hòa).
   - $\text{wf\_consistency} = \frac{n_{\text{outperform}}}{F}$.
   - Đạt khi $\text{wf\_consistency} \ge \text{cfg.wf\_consistency\_threshold}$ (mặc định `0.60`).
6. **Quyết định cuối cùng:**
   - Nếu cả 3 cổng đều đạt: `DecisionType.ENSEMBLE`, `selected_models = active_models`.
   - Nếu bất kỳ cổng nào thất bại: fallback `DecisionType.SINGLE_MODEL`, `selected_models = [best_single_name]` kèm chuỗi lý do chi tiết trong `rationale`.

---

## 5. Data Contracts & Artifacts

### 5.1. Pydantic Schemas & Enums

| Kiểu dữ liệu | Vị trí | Các trường chính |
| :--- | :--- | :--- |
| `TrialScore` *(frozen)* | `models/tournament.py` | `trial_id: int`, `model_name: str`, `params: dict[str, Any]`, `fold_ics: list[float]`, `mean_ic: float`, `ic_sharpe: float`, `mean_logloss: float \| None = None` |
| `TournamentResult` *(frozen)* | `models/tournament.py` | `rankings: list[TrialScore]`, `best_per_model: dict[str, TrialScore]`, `oof_predictions: dict[str, list[float]]`, `test_indices: list[int]`, `fold_test_lens: list[int]` |
| `DecisionType` *(StrEnum)* | `models/decision_engine.py` | `SINGLE_MODEL = "single_model"`, `ENSEMBLE = "ensemble"` |
| `DecisionReport` *(frozen)* | `models/decision_engine.py` | `decision: DecisionType`, `selected_models: list[str]`, `pruned_models: list[str]`, `pairwise_correlations: dict[str, float]`, `diversity_score: float`, `marginal_gain: float`, `wf_consistency: float`, `rationale: str` |

### 5.2. Artifacts xuất ra dưới `runs/<run>/`

Khi `cfg.models is not None`, `run_models_stage()` ghi báo cáo cho Phase 03a và đăng ký đường dẫn tương đối vào `00_run_manifest.json` dưới mục `"phase": "03_models"`:

1. **`03_models/01_tournament_report.json`** *(chỉ ghi khi có $\ge 2$ mô hình duy nhất trong `enabled_models`)*: kết quả `tournament_result.model_dump()`, chứa toàn bộ bảng xếp hạng trial, cấu hình tốt nhất từng mô hình, mảng `oof_predictions`, `test_indices`, và `fold_test_lens`. Khi chỉ cấu hình 1 mô hình duy nhất, bước `ModelTournament` bị bỏ qua (0 trial, `tournament_result = None`) và tệp này không được tạo.
2. **`03_models/02_decision_report.json`**: kết quả `decision_report.model_dump()`, ghi nhận quyết định `single_model` hay `ensemble`, danh sách `selected_models`, `pruned_models`, ma trận tương quan cặp `pairwise_correlations`, 3 chỉ số cổng và `rationale` (với 1 mô hình duy nhất: `single_model`, `rationale = "Single enabled model (...); tournament skipped."`).

---

## 6. Invariants, Hard Gates & Exceptions

| Quy tắc / Ngoại lệ | Cơ chế thực thi trong mã nguồn |
| :--- | :--- |
| **RULE-1 (Zero Look-Ahead Leakage)** | `ModelTournament.run()` và `ModelDecisionEngine.evaluate()` trong `pipeline.py` chỉ nhận `train_seg` (tập Train sau khi qua `FeatureFunnel.transform()`). `ExpandingWalkForwardSplitter` chia theo thứ tự thời gian nghiêm ngặt (`shuffle=False`) và trừ `embargo_bars = cfg.split.horizon_h` khỏi cuối mỗi train fold. |
| **Rank Metric Consistency** | Mọi đánh giá trong Tournament và Decision Engine dùng `calc_rank_ic()`, `calc_rolling_ic()`, `calc_ic_sharpe()` dựa trên Spearman Rank IC. Không dùng MSE hay Accuracy thô. |
| **Earn Its Place** | `ModelDecisionEngine` áp đặt 3 cổng cứng (Diversity `< 0.88`, Marginal Gain `>= 0.015`, WF Consistency `>= 0.60`); nếu không đạt tự động fallback về Single Best Model. |
| **Numerical Precision Contract** | Tất cả đầu vào `X` và đầu ra `predict_proba` / `predict` dùng `np.float32`. `LightGBMCandidate._quantize_booster_to_float32()` lượng tử hóa ngưỡng cây và lá về `float32` ngay sau `fit()`. |
| **`InvalidDataError`** | Ném khi: `task_type == TaskType.UNSUPERVISED`, `split.train.y is None`, `n_samples < 20`, tham số splitter không hợp lệ (`n_folds < 2`, `min_train_ratio` ngoài `(0, 1)`, `embargo_bars < 0`, không đủ mẫu cho embargo/folds), `ic_window < 3`, tên mô hình hoặc `device` không hợp lệ, hoặc `sum(fold_test_lens) != n_test`. |
| **`ModelError`** | Ném khi: gọi `predict_proba()` trước khi `fit()`, hoặc tập huấn luyện của một fold có `< 2` lớp duy nhất (`_encode_labels`). |

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### Mã nguồn (Source Files)
- [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py) — `ModelsConfig` và `_ALLOWED_MODELS`.
- [`src/quantautoml/models/candidates.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/candidates.py) — `BaseGBDCandidate`, `LightGBMCandidate`, `XGBoostCandidate`, `CatBoostCandidate`, `create_candidate()`, `resolve_device()`, `_complexity()`.
- [`src/quantautoml/models/validation.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/validation.py) — `ExpandingWalkForwardSplitter`.
- [`src/quantautoml/models/tournament.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/tournament.py) — `ModelTournament`, `TrialScore`, `TournamentResult`, `fold_subwindow_ics()`, `adaptive_leaf_bounds()`, `adaptive_child_weight_bounds()`, `_sample_params()`.
- [`src/quantautoml/models/decision_engine.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/decision_engine.py) — `ModelDecisionEngine`, `DecisionType`, `DecisionReport`, `_prune_correlated_candidates()`.
- [`src/quantautoml/pipeline.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py) — Điều phối Phase 03a (`run_pipeline()`, dòng 133–156).
- [`src/quantautoml/metrics/ic.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/metrics/ic.py) — `calc_rank_ic()`, `calc_rolling_ic()`, `calc_icir()`, `calc_ic_sharpe()`.

### Kiểm thử (Test Files)
- [`tests/unit/test_models_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_models_config.py) — Kiểm định validation & mặc định của `ModelsConfig`.
- [`tests/unit/test_candidates.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_candidates.py) — Kiểm thử hợp đồng GBDT Trio, float32 quantization, `predict`/`predict_proba`, `complexity_score`, `resolve_device`.
- [`tests/unit/test_walk_forward.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_walk_forward.py) — Kiểm thử `ExpandingWalkForwardSplitter` và embargo.
- [`tests/unit/test_tournament.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_tournament.py) — Kiểm thử `ModelTournament`, `fold_subwindow_ics`, adaptive bounds và xếp hạng.
- [`tests/unit/test_decision_engine.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_decision_engine.py) — Kiểm thử 3 cổng cứng, greedy pruning và fallback `SINGLE_MODEL`.
- [`tests/integration/test_zero_leakage_models.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_zero_leakage_models.py) — Kiểm thử tích hợp bất biến chống rò rỉ dữ liệu (RULE-1) cho toàn bộ tầng mô hình.

---

## 8. Bổ sung v1.1 (Factorized Multi-Head GBDT & `sample_weight`)

- **Factorized Candidate ([`src/quantautoml/models/factorized.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/factorized.py)):** Bổ sung `FactorizedGBDCandidate` (bật qua `models.multiclass_mode = "factorized"`) tách bài toán đa lớp thành 2 đầu độc lập: đầu **Direction** ($P(d \mid x)$) và đầu **Regime** ($P(z \mid x)$), hợp nhất xác suất theo tích điều kiện và tự động bảo vệ nhánh nhị phân ($K_z = 2$).
- **Hỗ trợ `sample_weight`:** Các wrapper trong [`src/quantautoml/models/candidates.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/models/candidates.py) hỗ trợ truyền `sample_weight` đồng nhất cho LightGBM, XGBoost và CatBoost trong `tournament.py` và `tuner.py`.
- **Kiểm thử bổ sung:** [`tests/unit/test_factorized_candidates.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_factorized_candidates.py).

---

## 9. Bổ sung v1.4 (Decoupled Per-Head Routing & Dual-Head Tournament Objective)

- **Tách siêu tham số và lát cắt đặc trưng cho từng đầu (`FactorizedGBDCandidate` & `create_candidate`):**
  - Bổ sung 4 tham số tùy chọn: `regime_params`, `direction_params`, `regime_feature_idx`, `direction_feature_idx`.
  - Lưu lát cắt đã chuẩn hóa vào `regime_feature_idx_` và `direction_feature_idx_`; kiểm tra biên chỉ số trong cả `fit()` và `predict_proba()` (ném `InvalidDataError` nếu rỗng, âm hoặc $\ge X.\text{shape}[1]$).
  - Trong `fit()` và `predict_proba()`, đầu Regime chỉ nhận `X[:, regime_feature_idx_]` với `regime_params_`, đầu Direction chỉ nhận `X[:, direction_feature_idx_]` với `direction_params_`.
  - `complexity_score()` trả trung bình độ phức tạp của `regime_params_` và `direction_params_` (giữ miền $(0, 1]$).
  - Helper `unpack_head_params(params)` trong `src/quantautoml/stages/candidates.py` giải nén cấu trúc `{"regime": {...}, "direction": {...}}` (và giữ nguyên tương thích ngược cho `params` phẳng).
- **Định tuyến cột & mục tiêu lai trong `ModelTournament.run()`:**
  - Nhận thêm `regime_feature_idx` và `direction_feature_idx` từ `FeatureFunnel` và truyền vào `create_candidate(...)`.
  - Khi `cfg.tuning_objective == "dual_head"` và bài toán đa lớp: tính thêm `mean_logloss` (multiclass cross-entropy của `predict_proba(X[test_idx])` so với `y_enc[test_idx]`), chấm điểm trial bằng $\text{ic\_sharpe} - \text{tournament\_logloss\_weight} \cdot (\text{mean\_logloss} - \ln C)$ và xếp hạng trial theo `(objective_val, mean_ic)` (ghi nhận `TrialScore.mean_logloss`). Khi `tuning_objective == "ic_sharpe"`, hành vi giữ nguyên 100%.
- **Kiểm thử hợp đồng:** `tests/unit/test_dual_head_contracts.py`, `tests/unit/test_p0_p1_contracts.py`.
- **Cân bằng tiên nghiệm Direction & Phạt đảo chiều đuôi (v1.5):**
  - `compute_direction_sample_weights(z_dir, y_dir, tier_power, balance_prior=True)` trong `src/quantautoml/models/factorized.py` cân bằng đúng 50/50 tổng trọng số dương/âm trong từng tầng độ lớn $z \ge 1$ khi `balance_direction_prior = True`, bảo toàn tỷ lệ tầng $z^{\text{direction\_tier\_power}}$ và chuyển tiếp xuyên suốt qua `create_candidate`, `ModelTournament`, `DeepOptunaTuner`, và `fit_oof_candidates` (Phase 04/05).
  - `calc_tail_inversion_penalty(pred, y)` trong `src/quantautoml/models/tournament.py` đo độ đảo chiều phi đơn điệu giữa cực trị dự báo và vùng cận cực trị ($\max(0, (\bar{y}_{D7-D8} - \bar{y}_{D9})/\sigma_y) + \max(0, (\bar{y}_{D0} - \bar{y}_{D1-D2})/\sigma_y)$, giới hạn $\le 4.0$, trả `0.0` nếu $N < 50$ hoặc hằng số); trừ `tail_inversion_penalty * mean_tail_inv` vào mục tiêu Tournament khi `tail_inversion_penalty > 0`.
