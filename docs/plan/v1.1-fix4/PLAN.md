# Implementation Plan — `v1.1-fix4`

**Active Phase:** Phase 1 — Decision Engine Pruning & Config Defaults (tiếp nối Phase 2: EOD Force-Flat Execution)
**Target Deliverable:** `ModelDecisionEngine` hỗ trợ Greedy Diversity Pruning, đồng bộ mặc định `complexity_penalty = 0.25` & `split.horizon_h = 52`, và `HysteresisBuffer` hỗ trợ `eod_flat_time` (mặc định đóng lệnh cuối phiên `"14:25"` trong `config.toml`).
**Prerequisites:** Đã tham chiếu [SCOPE.md](SCOPE.md), [STRUCTURE.md](STRUCTURE.md), [ARCHITECTURE.md](ARCHITECTURE.md), và [TRADE-OFF.md](TRADE-OFF.md).

---

## Execution Order Overview

- [x] Task 1: Viết Unit Tests thất bại (RED) cho Greedy Diversity Pruning & mặc định `complexity_penalty = 0.25`
- [x] Task 2: Mở rộng `DecisionReport` và hiện thực `_prune_correlated_candidates()` + cập nhật `ModelDecisionEngine.evaluate()` (GREEN)
- [x] Task 3: Đồng bộ `models.complexity_penalty = 0.25` và `split.horizon_h = 52` (GREEN)
- [x] Task 4: Viết Unit Tests thất bại (RED) cho `BacktestConfig.eod_flat_time` & `HysteresisBuffer` EOD Force-Flat
- [x] Task 5: Hiện thực `eod_flat_time` trong `config.py`, `buffer.py`, `runner.py`, `diagnostics.py`, `config.toml`, `generate_config.py` & `docs/CONFIGURATION.md` (GREEN)
- [x] Task 6: Kiểm chứng tích hợp, Zero Leakage và kiểm thử thực nghiệm trên `nov27v2`
- [x] Task 7: Cập nhật hiển thị `pruned_models` & `eod_flat_time` trong `extract_insights.py` & chạy full test suite

---

## Detailed Task Breakdown

### [x] Task 1: Viết Unit Tests thất bại (RED) cho Greedy Diversity Pruning & mặc định `complexity_penalty = 0.25`
- **Files to Touch:**
  - Modify: `tests/unit/test_decision_engine.py`
  - Modify: `tests/unit/test_models_config.py`
- **Action Steps:**
  1. Thêm test `test_decision_engine_prunes_weaker_correlated_model_and_selects_2model_ensemble`: mô phỏng đúng kịch bản `nov27v2` — 3 mô hình `xgboost` (mạnh nhất), `catboost` (thứ 2, đa dạng với `xgboost`), `lightgbm` (thứ 3, `corr(xgb, lgb) > 0.90`). Xác nhận `decision == DecisionType.ENSEMBLE`, `selected_models == ["xgboost", "catboost"]`, `pruned_models == ["lightgbm"]`, và `pairwise_correlations` vẫn chứa đủ cả 3 cặp.
  2. Thêm test `test_decision_engine_prunes_but_still_falls_back_on_low_marginal_gain`: 3 mô hình trong đó 1 cặp trùng lặp được prune thành 2 mô hình đa dạng, nhưng cặp 2 mô hình vẫn không đạt `marginal_gain_threshold` → xác nhận fallback về `SINGLE_MODEL`, `selected_models == [best_single]`, `pruned_models == [pruned_name]`, và `"Marginal gain"` có trong `rationale`.
  3. Thêm test `test_decision_engine_all_three_correlated_falls_back_to_single`: cả 3 mô hình đều tương quan `>= 0.88` với nhau → prune cả 2 mô hình yếu hơn, còn lại 1 → xác nhận fallback về `SINGLE_MODEL`, `pruned_models` chứa 2 mô hình yếu hơn, và `"Diversity too low"` có trong `rationale`.
  4. Thêm test `test_decision_engine_pruning_keeps_higher_ranked_model_when_first_and_second_correlate`: khi mô hình #1 và #2 trùng lặp (`corr >= 0.88`), còn #3 đa dạng → xác nhận loại #2 (giữ #1 và #3).
  5. Thêm test `test_models_config_default_complexity_penalty` trong `tests/unit/test_models_config.py` xác nhận `ModelsConfig().complexity_penalty == 0.25`.
  6. Chạy pytest xác nhận các test mới FAIL (RED) trước khi viết code triển khai.
- **Verification Command:**
  ```bash
  uv run pytest tests/unit/test_decision_engine.py tests/unit/test_models_config.py
  ```
- **Commit Message:** `test(models): add failing TDD tests for greedy diversity pruning and complexity_penalty default`

---

### [x] Task 2: Mở rộng `DecisionReport` và hiện thực Greedy Diversity Pruning (GREEN)
- **Files to Touch:**
  - Modify: `src/quantautoml/models/decision_engine.py`
- **Action Steps:**
  1. Thêm `pruned_models: list[str] = Field(default_factory=list)` vào `DecisionReport` (Pydantic v2, tương thích ngược hoàn toàn).
  2. Viết helper nội bộ thuần túy `_prune_correlated_candidates(candidate_models, pairwise_corrs, threshold) -> tuple[list[str], list[str]]`:
     - Lặp khi `len(active) >= 2`: tìm các cặp `(m1, m2)` trong `active` có `corr >= threshold`.
     - Nếu không còn cặp vi phạm → dừng.
     - Chọn cặp có `corr` lớn nhất (tie-break tất định theo chỉ số mô hình đứng sau), loại mô hình đứng sau trong `active` (yếu hơn theo `(ic_sharpe, mean_ic)`), thêm vào `pruned`.
  3. Cập nhật `ModelDecisionEngine.evaluate()`:
     - Tính `pairwise_corrs` đầy đủ cho `candidate_models` (Top `K <= 3`).
     - Gọi `_prune_correlated_candidates()`.
     - Nếu `len(active_models) < 2`: fallback `SINGLE_MODEL` với `diversity_score = 1.0 - max_corr`, `pruned_models = pruned`, giữ nguyên thông báo `"Diversity too low"` trong `rationale`.
     - Nếu `len(active_models) >= 2`: tính `diversity_score` trên `active_models`, tính lại `ens_pred` (per-fold rank-normalized equal-weight) **chỉ trên `active_models`**, kiểm tra lại `marginal_gain` và `wf_consistency`.
     - Cập nhật `rationale` ghi rõ danh sách `pruned_models` nếu có cắt tỉa xảy ra.
  4. Chạy pytest xác nhận 100% unit tests PASS (GREEN), bao gồm toàn bộ test cũ không sửa đổi.
- **Verification Command:**
  ```bash
  uv run pytest tests/unit/test_decision_engine.py
  ```
- **Commit Message:** `feat(models): add greedy diversity pruning before single-model fallback in decision engine`

---

### [x] Task 3: Đồng bộ `models.complexity_penalty = 0.25` và `split.horizon_h = 52` (GREEN)
- **Files to Touch:**
  - Modify: `src/quantautoml/common/config.py`
  - Modify: `scripts/generate_config.py`
  - Modify: `config.toml`
  - Modify: `docs/CONFIGURATION.md`
- **Action Steps:**
  1. Đổi `complexity_penalty: float = Field(default=0.25, ge=0.0)` trong `ModelsConfig` (`src/quantautoml/common/config.py`).
  2. Đổi `"complexity_penalty = 0.25"` và mặc định `--horizon-h` sang `52` trong `scripts/generate_config.py`; cập nhật `horizon_h = 52` và `complexity_penalty = 0.25` trong `config.toml`.
  3. Cập nhật bảng tham số & công thức ví dụ trong `docs/CONFIGURATION.md` từ `0.05` → `0.25`.
  4. Chạy pytest xác nhận `test_models_config.py` và `test_tuner.py` PASS 100%.
- **Verification Command:**
  ```bash
  uv run pytest tests/unit/test_models_config.py tests/unit/test_tuner.py
  ```
- **Commit Message:** `feat(config): set default complexity_penalty=0.25 and split.horizon_h=52`

---

### [x] Task 4: Viết Unit Tests thất bại (RED) cho `eod_flat_time` trong `BacktestConfig` & `HysteresisBuffer`
- **Files to Touch:**
  - Modify: `tests/unit/test_buffer.py`
- **Action Steps:**
  1. Thêm test `test_hysteresis_eod_flat_time_closes_position_at_and_after_cutoff`: tạo chuỗi `timestamps` 5 phút trong ngày (`14:10, 14:15, 14:20, 14:25, 14:30, 14:45` rồi sang ngày mới `09:00, 09:05`) với tín hiệu Long mạnh xuyên suốt → xác nhận `eod_flat_time="14:25"` giữ `+1` tới `14:20`, ép về `0` ở `14:25..14:45`, và cho phép mở lại `+1` ở `09:00` sáng hôm sau.
  2. Thêm test `test_hysteresis_eod_flat_time_overrides_min_hold_bars`: mở lệnh ở `14:20` với `min_hold_bars=5` và `eod_flat_time="14:25"` → xác nhận `14:25` vẫn ép về `0` (không bị `min_hold_bars` giữ lệnh qua đêm).
  3. Thêm test `test_hysteresis_eod_flat_time_validation_and_none_noop`: kiểm tra định dạng sai (`"25:00"`, `"14:60"`, `"1425"`) ném `ValueError` / `ValidationError`, và `eod_flat_time=None` (hoặc `timestamps=None`) giữ nguyên hành vi cũ.
  4. Chạy pytest xác nhận các test mới FAIL (RED).
- **Verification Command:**
  ```bash
  uv run pytest tests/unit/test_buffer.py
  ```
- **Commit Message:** `test(backtest): add failing TDD tests for eod_flat_time force-flat in HysteresisBuffer`

---

### [x] Task 5: Hiện thực `eod_flat_time` trong `config.py`, `buffer.py`, `runner.py`, `diagnostics.py` & cấu hình (GREEN)
- **Files to Touch:**
  - Modify: `src/quantautoml/common/config.py`
  - Modify: `src/quantautoml/backtest/buffer.py`
  - Modify: `src/quantautoml/backtest/runner.py`
  - Modify: `src/quantautoml/backtest/diagnostics.py`
  - Modify: `scripts/generate_config.py`
  - Modify: `config.toml`
  - Modify: `docs/CONFIGURATION.md`
- **Action Steps:**
  1. Thêm `eod_flat_time: str | None = None` cùng `@field_validator("eod_flat_time")` kiểm tra định dạng `"HH:MM"` (`00:00..23:59`) vào `BacktestConfig`.
  2. Cập nhật `HysteresisBuffer.__init__()` nhận `eod_flat_time: str | None = None`; cập nhật `positions()` và `positions_from_percentile()` nhận `timestamps: NDArray[np.datetime64] | None = None` và ép `state = 0.0`, `held = 0` khi `minute_of_day >= eod_minutes`.
  3. Truyền `eod_flat_time=cfg.eod_flat_time` và `timestamps=oos.timestamps` trong `OOSBacktestRunner.run()` (`runner.py`), và `timestamps=seg.timestamps` trong `evaluate_bundle_segments()` (`diagnostics.py`).
  4. Thêm `eod_flat_time = "14:25"` vào `[backtest]` trong `config.toml`, `scripts/generate_config.py`, và mô tả trong `docs/CONFIGURATION.md`.
  5. Chạy pytest xác nhận PASS 100%.
- **Verification Command:**
  ```bash
  uv run pytest tests/unit/test_buffer.py tests/unit/test_diagnostics.py tests/integration/test_friction_backtest.py
  ```
- **Commit Message:** `feat(backtest): add eod_flat_time force-flat support in HysteresisBuffer and backtest runners`

---

### [x] Task 6: Kiểm chứng tích hợp, Zero Leakage và kiểm thử trên dữ liệu `nov27v2`
- **Files to Touch:**
  - Verify only (không sửa): `tests/integration/test_zero_leakage_models.py`, `tests/unit/test_pipeline.py`
- **Action Steps:**
  1. Chạy các integration tests liên quan đến Phase 03, Phase 06 và Pipeline để xác nhận không có regression.
  2. Chạy kiểm thử nhanh (read-only, không ghi đè thư mục run) đánh giá lại `runs/tb5_label_nov27v2/03_models/01_tournament_report.json` qua `ModelDecisionEngine` mới để quan sát chính xác `pruned_models`, `marginal_gain`, và `wf_consistency` của cặp `xgboost + catboost`.
- **Verification Command:**
  ```bash
  uv run pytest tests/unit/test_decision_engine.py tests/unit/test_models_config.py tests/unit/test_buffer.py tests/unit/test_pipeline.py tests/integration/test_zero_leakage_models.py tests/integration/test_friction_backtest.py
  ```
- **Commit Message:** *(verification step — no code changes)*

---

### [x] Task 7: Cập nhật hiển thị `pruned_models` & `eod_flat_time` trong `extract_insights.py` & Full Verification
- **Files to Touch:**
  - Modify: `.agents/skills/get-insights/scripts/extract_insights.py`
- **Action Steps:**
  1. Đọc phần render Section 2 (Configuration) và Section 5 (Decision Engine) trong `.agents/skills/get-insights/scripts/extract_insights.py`.
  2. Hiển thị `eod_flat_time` trong Section 2 khi cấu hình khác `None`, và hiển thị `Mô hình bị cắt tỉa (Pruned)` trong Section 5 khi `decision.get("pruned_models")` khác rỗng (tương thích ngược 100% với các run cũ).
  3. Chạy toàn bộ test suite `uv run pytest` để xác nhận 0 regression.
  4. Chạy `graphify update .` để cập nhật knowledge graph sau khi sửa code nguồn.
- **Verification Command:**
  ```bash
  uv run pytest && graphify update .
  ```
- **Commit Message:** `chore(insights): display pruned_models and eod_flat_time in insight reports`

---

## Final Verification Checklist

- [x] Tất cả unit tests và integration tests pass 100% (`uv run pytest`).
- [x] `DecisionReport` (`pruned_models=[]`) và `BacktestConfig` (`eod_flat_time=None`) tương thích ngược hoàn toàn.
- [x] `config.toml` & `scripts/generate_config.py` đồng bộ `split.horizon_h = 52`, `models.complexity_penalty = 0.25`, `backtest.eod_flat_time = "14:25"`.
- [x] Tuân thủ tuyệt đối RULE-01, RULE-02, RULE-05, RULE-09.
- [x] Đã chạy `graphify update .` sau khi chỉnh sửa mã nguồn.
- [x] Cập nhật toàn bộ checkbox `[x]` trong `docs/plan/v1.1-fix4/PLAN.md` và trạng thái `Done` trong `PHASES.md`.
