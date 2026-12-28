# Đặc tả Kỹ thuật: Nonparametric Ensemble Selection & Probability Calibration (Phase 04)

Tài liệu này đặc tả giai đoạn **04_ensemble** của pipeline **Quant AutoML**, bao gồm bộ chọn tổ hợp không tham số (`SimpleEnsembleSelector`: `Equal Weights 1/K` vs `Best Single` kèm cổng Hurdle trên `Cal-A`), hiệu chuẩn xác suất bảo toàn thứ hạng bằng **Temperature Scaling** (`Cal-B`, kèm ECE guard), giải mã nhãn **Prior-Power** (`Cal-A + Cal-B`), và đo lường Expected Calibration Error (ECE).

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

### Mục tiêu
1. **Chọn tổ hợp không tham số (`SimpleEnsembleSelector`):** Tránh quá khớp trọng số bằng cách chỉ so sánh 2 ứng viên không tham số trên `Cal-A`: trọng số đều $1/K$ (`Equal Weights`) và mô hình đơn lẻ mạnh nhất (`Best Single`) theo rolling IC Sharpe. Chỉ chấp nhận `Equal Weights` khi vượt `Best Single` ít nhất `hurdle_ratio` (mặc định `+5%`).
2. **Hiệu chuẩn xác suất bảo toàn thứ hạng (`TemperatureCalibrator`):** Tối ưu 1 tham số nhiệt độ $T > 0$ theo Negative Log-Likelihood (NLL) trên `Cal-B` kèm **ECE non-degradation guard** (chỉ giữ $T$ nếu không làm xấu ECE) và kiểm chứng bất biến thứ hạng `verify_rank_invariance()`.
3. **Giải mã lớp thiểu số (`tune_prior_power_multipliers`):** Tùy chọn tối ưu hệ số prior-power $m_c(\beta) \propto \pi_c^{-\beta}$ trên `Cal-A + Cal-B` (chỉ ảnh hưởng `predict_class`, giữ nguyên 100% `predict_proba` và `Rank IC`).

### Phân vai tập dữ liệu `Cal-A` và `Cal-B`
- **`Cal-A`** (lát cắt sớm hơn): Đánh giá rolling IC Sharpe để chốt vector trọng số `weights` (`SimpleEnsembleSelector.fit`).
- **`Cal-B`** (lát cắt muộn hơn, gần `Val`/`OOS`): Sau khi khóa `weights`, kết hợp dự đoán trên `Cal-B` để fit nhiệt độ `T` (`TemperatureCalibrator.fit`).
- **`Cal-A + Cal-B`** (chỉ khi `tune_class_multipliers = true` ở bài toán đa lớp): Gom nhãn hiệu chuẩn trước `Val` để chọn $\beta$ giải mã lớp cứng.

### Phạm vi kích hoạt trong Pipeline
Phase `04_ensemble` chạy khi `cfg.ensemble is not None`, `tuning_result is not None`, và có đủ cặp `cal_a` / `cal_b` (từ `STATIC_5WAY` hoặc true-OOF trong `OOF_ASSISTED`). Ngược lại, phase được ghi nhận `"status": "skipped"` trong `00_run_manifest.json`.

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    Start["Đầu vào: split, funnel, tuning_result, cfg.ensemble"] --> CheckMode{"Chế độ chia dữ liệu?"}

    CheckMode -->|"STATIC_5WAY (cal_a & cal_b tồn tại)"| StaticSeg["Transform cal_a, cal_b qua funnel; dùng tuning_result.tuned_candidates"]
    CheckMode -->|"OOF_ASSISTED (len(oof_folds) >= 2)"| OofFit["Lấy fold[-2] cho Cal-A, fold[-1] cho Cal-B; fit_oof_candidates() huấn luyện clone trên tr_a, tr_b"]

    StaticSeg --> PredA["Thu thập điểm xếp hạng trên Cal-A: candidate_scores() -> shape (N_A, K)"]
    OofFit --> PredA

    PredA --> Sel["SimpleEnsembleSelector.fit(cal_a_preds, cal_a.y)"]
    Sel --> Hurdle{"K == 1 hoặc equal_ic_sharpe vượt best_single >= hurdle_ratio?"}

    Hurdle -->|"Đạt (is_ensemble_accepted=True)"| KeepW["weights = [1.0] (K=1) hoặc [1/K, ..., 1/K]"]
    Hurdle -->|"Không đạt (Fallback)"| FallbackW["Fallback: Best Single (one-hot)"]

    KeepW --> ReportEns["Ghi 04_ensemble/01_ensemble_report.json"]
    FallbackW --> ReportEns

    ReportEns --> CombB["Kết hợp dự đoán trên Cal-B bằng weights (probs [N_B, C] cho Multiclass; scores [N_B] cho Binary)"]
    CombB --> TempFit["TemperatureCalibrator.fit(cal_b_comb, cal_b.y): tối ưu T trong [min_temperature, 10.0] kèm ECE guard"]
    TempFit --> Mult{"Multiclass & tune_class_multipliers?"}
    Mult -->|"Có"| Prior["tune_prior_power_multipliers(Cal-A + Cal-B, y_train)"]
    Mult -->|"Không"| ReportCal["Ghi 04_ensemble/02_calibration_report.json"]
    Prior --> ReportCal
    ReportCal --> NextPhase["Chuyển sang Phase 05_packaging"]
```

---

## 3. Cấu hình (Configuration Contract)

Định nghĩa tại [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py) (`EnsembleConfig`, `frozen=True, extra="forbid"`):

| Khóa cấu hình | Kiểu dữ liệu | Mặc định | Ràng buộc (Pydantic) | Mô tả & Vai trò |
| :--- | :--- | :--- | :--- | :--- |
| `hurdle_ratio` | `float` | `0.05` | `ge=0.0` | Ngưỡng vượt trội tối thiểu về IC Sharpe (`+5%`) của `Equal Weights (1/K)` so với `Best Single`. |
| `max_ece_threshold` | `float` | `0.05` | `gt=0.0, le=1.0` | Ngưỡng tham chiếu ECE tối đa cho calibration. |
| `min_temperature` | `float` | `0.01` | `gt=0.0, le=1.0` | Cận dưới tối ưu nhiệt độ $T$ trong `TemperatureCalibrator`. |
| `ic_window` | `int \| None` | `None` | `ge=20` (khi khác `None`) | Độ dài cửa sổ rolling IC để tính IC Sharpe; `None` kích hoạt chế độ thích ứng. |
| `random_state` | `int` | `42` | `int` | Seed cho `TemperatureCalibrator`. |
| `tune_class_multipliers` | `bool` | `True` | `bool` | Bật/tắt tối ưu hệ số prior-power `class_multipliers` cho giải mã nhãn đa lớp. |
| `max_accuracy_drop` | `float` | `0.02` | `ge=0.0, le=0.20` | Mức giảm Accuracy tối đa cho phép khi chọn $\beta$ trong `tune_prior_power_multipliers`. |

---

## 4. Chi tiết thuật toán (Algorithm Details)

### 4.1. Chọn tổ hợp không tham số — `SimpleEnsembleSelector` (`ensemble/selector.py`)
1. **Cửa sổ Rolling IC (`_resolve_ic_window`):**
   - `ic_window is None`: $w = \max(10, \min(500, \lfloor N / 10 \rfloor))$.
   - `ic_window` tường minh ($\ge 3$): $w = \min(\text{ic\_window}, \max(10, \lfloor N / 4 \rfloor))$.
   - Nếu $\lfloor N / w \rfloor < 2$: hạ về $\max(3, \lfloor N / 2 \rfloor)$.
2. **Trường hợp $K = 1$:** Trả ngay `weights=[1.0]`, `is_ensemble_accepted=True`, `hurdle_ratio_achieved=0.0`, `fallback_reason=None`.
3. **Trường hợp $K \ge 2$:**
   - Tính `single_scores[k] = _calc_series_ic_sharpe(preds[:, k], target)` → `best_single_score = max(single_scores)`.
   - Tính `equal_score = _calc_series_ic_sharpe(preds @ (1/K), target)`.
   - Tính `hurdle_achieved = (equal_score - best_single_score) / abs(best_single_score)` (nếu `best_single_score > 1e-6`, ngược lại dùng hiệu trực tiếp).
   - Nếu `hurdle_achieved >= hurdle_ratio`: chấp nhận `weights = [1/K, ..., 1/K]`; ngược lại fallback về vector one-hot tại `argmax(single_scores)`.
   - Tính `overall_rank_ic = calc_rank_ic(preds @ final_weights, target)[0]`.

### 4.2. Hiệu chuẩn xác suất & Prior-Power Decoder — `TemperatureCalibrator` (`ensemble/calibration.py`)
- Tối ưu $T \in [\text{min\_temperature}, 10.0]$ theo NLL (Binary hoặc Multiclass) bằng `scipy.optimize.minimize_scalar(..., method="bounded")`.
- **ECE guard:** Nếu $T$ tối ưu làm xấu ECE so với chưa hiệu chuẩn (`calibrated_ece > uncalibrated_ece`), tự động giữ `T = 1.0`.
- **Rank invariance:** Kiểm chứng `verify_rank_invariance()` (Spearman $\ge 1 - 10^{-5}$ cho Binary; bảo toàn `argmax` cho Multiclass).
- **Prior-Power Decoder:** Khi `tune_class_multipliers=True` (Multiclass), quét $\beta \in \{0.05, 0.10, \dots, 1.00\}$ với $m_c(\beta) \propto \pi_c^{-\beta}$ trên `Cal-A + Cal-B` nhằm tối đa hóa `0.5 * Macro-F1 + 0.5 * Balanced Accuracy` dưới ràng buộc `acc >= acc_0 - max_accuracy_drop`.

---

## 5. Data Contracts & Artifacts

### 5.1. Pydantic Contracts

**`EnsembleWeightsResult`** ([`src/quantautoml/ensemble/selector.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/selector.py), `frozen=True`):
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `weights` | `list[float]` | Trọng số cuối cùng (`[1.0]`, `[1/K, ...]`, hoặc one-hot `Best Single`). |
| `is_ensemble_accepted` | `bool` | `True` nếu vượt Hurdle Gate (hoặc $K=1$). |
| `ensemble_ic_sharpe` | `float` | Rolling IC Sharpe của tổ hợp được chọn. |
| `best_single_ic_sharpe` | `float` | Rolling IC Sharpe cao nhất trong các mô hình đơn lẻ. |
| `equal_weights_ic_sharpe` | `float` | Rolling IC Sharpe của tổ hợp `Equal Weights (1/K)`. |
| `hurdle_ratio_achieved` | `float` | Tỷ lệ vượt trội đạt được của `Equal Weights` so với `Best Single`. |
| `fallback_reason` | `str \| None` | Lý do fallback nếu không vượt Hurdle; `None` nếu được chấp nhận. |
| `ic_window_used` | `int` | Độ dài cửa sổ rolling IC thực tế đã dùng. |
| `single_model_scores` | `list[float]` | Điểm IC Sharpe của từng mô hình thành phần trên `Cal-A`. |
| `overall_rank_ic` | `float` | Spearman Rank IC tổng thể của dự đoán cuối cùng trên `Cal-A`. |

**`CalibrationResult`** ([`src/quantautoml/ensemble/calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/calibration.py), `frozen=True`):
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `temperature` | `float` | Nhiệt độ tối ưu $T \in [\text{min\_temperature}, 10.0]$ (hoặc `1.0` nếu guard kích hoạt). |
| `uncalibrated_ece` | `float` | ECE trên `Cal-B` trước hiệu chuẩn. |
| `calibrated_ece` | `float` | ECE trên `Cal-B` sau hiệu chuẩn. |
| `rank_ic_preserved` | `bool` | Kết quả kiểm chứng `verify_rank_invariance()`. |
| `method` | `str` | Mặc định `"temperature_scaling"`. |
| `class_multipliers` | `list[float]` | Hệ số nhân giải mã prior-power (rỗng nếu tắt). |
| `prior_power_beta` | `float` | Giá trị $\beta$ đã chọn (`0.0` nếu tắt). |

### 5.2. Artifacts sinh ra dưới `runs/<run>/`
- `04_ensemble/01_ensemble_report.json` (`EnsembleWeightsResult.model_dump()`)
- `04_ensemble/02_calibration_report.json` (`CalibrationResult.model_dump()`)
- Đăng ký trong `00_run_manifest.json` dưới `"phase": "04_ensemble"`.

---

## 6. Invariants & Bản đồ mã nguồn (Source & Test Map)

- **RULE-1 (Zero Look-Ahead Leakage):** `SimpleEnsembleSelector` chỉ đọc `Cal-A`; `TemperatureCalibrator` chỉ đọc `Cal-B`; `OOF_ASSISTED` dùng `fit_oof_candidates` trên `tr_a`/`tr_b`; `Val` và `OOS` không bao giờ tham gia fit.
- **Rank Invariance:** Bắt buộc dùng Temperature Scaling ($T > 0$), kiểm chứng qua `verify_rank_invariance()`.

### Mã nguồn & Kiểm thử
- [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py) — `EnsembleConfig`.
- [`src/quantautoml/ensemble/selector.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/selector.py) — `SimpleEnsembleSelector`, `EnsembleWeightsResult`.
- [`src/quantautoml/ensemble/calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/ensemble/calibration.py) — `TemperatureCalibrator`, `CalibrationResult`, `tune_prior_power_multipliers`.
- [`src/quantautoml/stages/ensemble.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/stages/ensemble.py) — `prepare_calibration_inputs`, `run_ensemble_stage`.
- [`tests/unit/test_simple_ensemble_selector.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_simple_ensemble_selector.py), [`tests/unit/test_ensemble_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_ensemble_config.py), [`tests/unit/test_temperature_calibration.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_temperature_calibration.py), [`tests/integration/test_zero_leakage_ensemble.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_zero_leakage_ensemble.py).
