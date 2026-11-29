# Project / Feature Scope — `v1.1-fix4`

**Feature/Topic:** Greedy Diversity Pruning (`ModelDecisionEngine`), nâng mặc định `complexity_penalty = 0.25`, đặt `split.horizon_h = 52`, và bổ sung ép đóng lệnh cuối phiên (`backtest.eod_flat_time`)
**Date:** 2026-11-27
**Status:** Completed

---

## 1. Objectives & Goals

- **Bài toán cần giải quyết:**
  1. **Ensemble bị chặn bởi 1 cặp trùng lặp:** Trong `runs/tb5_label_nov27v2`, `xgboost_vs_catboost = 0.771` (< `0.88`, đa dạng), nhưng vì `xgboost_vs_lightgbm = 0.933` (≥ `0.88`) nên `ModelDecisionEngine.evaluate()` (all-or-nothing) loại cả bộ 3 về `single_model = ['xgboost']` và làm loãng `marginal_gain` xuống `+0.0134 < +0.0150`.
  2. **Overfitting ở Optuna Tuning:** `complexity_penalty = 0.15` (mặc định cũ `0.05` trong `config.py`) còn quá nhẹ, để Optuna chọn `max_depth = 7`, `reg_lambda = 0.034` dẫn tới IC rớt từ `cal_a` (`+0.145`) xuống `cal_b/val` (`+0.041–0.047`).
  3. **Purging/Embargo & Overnight Gaps trên dữ liệu intraday 5p:** Nhãn `tb5_label` không có vertical barrier cố định mà đóng trong ngày (tối đa ~51 nến/phiên 09:00–14:45), trong khi `split.horizon_h = 21` chỉ mới bằng ~nửa phiên và backtest hiện tại đang ôm lệnh qua `608` khoảng nhảy qua đêm (`Overnight Gaps`).
- **Mục tiêu đo lường được:**
  1. Giữ nguyên `enabled_models = ["lightgbm", "xgboost", "catboost"]`; tự động cắt tỉa mô hình yếu hơn trong cặp vi phạm `corr >= diversity_threshold` rồi đánh giá lại 3 cổng RULE-05 trước khi fallback về `SINGLE_MODEL`.
  2. Đồng bộ mặc định `models.complexity_penalty = 0.25` xuyên suốt `config.py`, `scripts/generate_config.py`, `config.toml`, và `docs/CONFIGURATION.md`.
  3. Đặt `split.horizon_h = 52` trong `config.toml` (và mặc định của `scripts/generate_config.py`) để khóa sạch 100% khả năng rò rỉ nhãn trong cùng phiên giao dịch (RULE-01).
  4. Bổ sung `backtest.eod_flat_time: str | None` (định dạng `"HH:MM"`, mặc định `None` trong `BacktestConfig` để tương thích ngược, cấu hình `"14:25"` trong `config.toml`) giúp `HysteresisBuffer` tự động ép `position = 0` và reset `held = 0` từ thời điểm cuối phiên trở đi — đồng bộ tự động cả Tier 1, Tier 2 (`tempusonebt`), và `quantautoml diagnose`.

## 2. In-Scope (Must Have)

- [ ] Nâng cấp `ModelDecisionEngine.evaluate()` trong `src/quantautoml/models/decision_engine.py` với bước **Greedy Diversity Pruning** + mở rộng `DecisionReport.pruned_models: list[str] = Field(default_factory=list)`.
- [ ] Đồng bộ mặc định `models.complexity_penalty = 0.25` tại `src/quantautoml/common/config.py`, `scripts/generate_config.py`, `config.toml`, và `docs/CONFIGURATION.md`.
- [ ] Đặt `split.horizon_h = 52` trong `config.toml` và giá trị mặc định `--horizon-h` trong `scripts/generate_config.py`.
- [ ] Thêm trường `eod_flat_time: str | None = None` (kèm validator `"HH:MM"` hợp lệ `00:00..23:59`) vào `BacktestConfig` (`src/quantautoml/common/config.py`), và cấu hình `eod_flat_time = "14:25"` trong `config.toml` / `scripts/generate_config.py`.
- [ ] Nâng cấp `HysteresisBuffer` (`src/quantautoml/backtest/buffer.py`) nhận `eod_flat_time` và `timestamps` tùy chọn, ép `state = 0.0` & `held = 0` (ghi đè cả `min_hold_bars`) cho mọi nến có giờ `>= eod_flat_time`.
- [ ] Truyền `eod_flat_time=cfg.eod_flat_time` và `timestamps` tại cả 2 điểm gọi: `OOSBacktestRunner` (`runner.py`) và `evaluate_bundle_segments` (`diagnostics.py`).
- [ ] Viết đầy đủ unit tests TDD cho `decision_engine.py`, `config.py`, và `buffer.py` (kể cả tương tác `eod_flat_time` + `min_hold_bars` + `NaN` + `timestamps=None`).
- [ ] Cập nhật `extract_insights.py` hiển thị `pruned_models` trong Section 5 và `eod_flat_time` trong Section 2 khi có.

## 3. Out-of-Scope (Non-Goals)

- **Không** thay đổi thuật toán Tournament (`tournament.py`), công thức tính `complexity_score` của Optuna Tuner (`tuner.py`), hay SLSQP Ensemble (`ensemble/slsqp.py`).
- **Không** thay đổi các ngưỡng khác trong `ModelsConfig` (`diversity_threshold = 0.88`, `marginal_gain_threshold = 0.015`, `wf_consistency_threshold = 0.60`).
- **Không** thay đổi tỷ lệ chia `static_5way` (`60/10/10/10/10`) của `AdaptiveTimeSeriesSplitter` hay triển khai Walk-Forward Refit (thuộc hạng mục riêng).
- **Không** tự động tối ưu trọng số (SLSQP) trong bước Decision Engine — vẫn giữ nguyên nguyên tắc đánh giá bằng Equal-Weights Rank-Normalized Ensemble trên OOF Walk-Forward folds để tránh overfit bước chọn pool (RULE-05).
- **Không** can thiệp vào `HysteresisBuffer`, `BacktestConfig`, hay `AdaptiveTimeSeriesSplitter` (thuộc các hạng mục tối ưu tách biệt).

## 4. Constraints & Assumptions

- **Constraints:**
  - **RULE-01 (Zero Look-Ahead Leakage):** Toàn bộ tính toán tương quan, marginal gain và WF consistency chỉ dùng OOF predictions từ các Walk-Forward folds trong `Train`.
  - **RULE-02 (Rank Metric Consistency):** Thứ hạng mô hình, tương quan cặp, và marginal gain đều dựa trên Spearman Rank IC & IC Sharpe.
  - **RULE-05 (Earn Its Place):** Tập con sau khi prune (ví dụ 2 mô hình `xgboost + catboost`) **bắt buộc** vẫn phải vượt qua cả 3 cổng (Diversity, Marginal Gain ≥ `marginal_gain_threshold`, WF Consistency ≥ `wf_consistency_threshold`) mới được chọn làm `ENSEMBLE`.
  - **Strict Typing & Zero Regression:** Python 3.12+ type hints đầy đủ, Pydantic v2 `ConfigDict(frozen=True)`, 100% test suite hiện có phải PASS không cần sửa assertion cũ.
- **Assumptions:**
  - Số ứng viên tối đa đưa vào `ModelDecisionEngine` là $K \le 3$ (`best_models[:3]`), nên vòng lặp greedy pruning chạy trong $O(K^2)$ (tối đa 2 bước cắt tỉa), chi phí tính toán không đáng kể ($< 1\text{ ms}$).
  - Các bài toán chỉ có 2 mô hình ban đầu bị trùng lặp vẫn phải trả về `SINGLE_MODEL` với `"Diversity too low"` trong `rationale`.
