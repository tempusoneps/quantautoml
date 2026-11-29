# System Phases & Decomposition — `v1.1-fix4`

**System:** Quant AutoML Pipeline — `ModelDecisionEngine` Greedy Diversity Pruning
**Strategy:** Chia thành 2 phase gọn, độc lập, kiểm thử được ngay theo quy trình TDD: lõi thuật toán + hợp đồng dữ liệu ở Phase 1, và kiểm chứng tích hợp / hiển thị báo cáo ở Phase 2.

---

## Roadmap Overview

```mermaid
flowchart LR
    P1["Phase 1: Decision Engine Pruning & Config Defaults"] --> P2["Phase 2: EOD Force-Flat Execution (eod_flat_time)"]
    P2 --> P3["Phase 3: Insights Display, Integration & Real-Run Verification"]
```

---

## Phase Breakdown

### Phase 1: Decision Engine Pruning & Config Defaults *(Active)*
- **Objective:** Nâng cấp `ModelDecisionEngine.evaluate()` để tự động cắt tỉa mô hình yếu hơn trong cặp trùng lặp (`corr >= diversity_threshold`), đồng bộ `models.complexity_penalty = 0.25` và `split.horizon_h = 52`.
- **Key Deliverables:**
  - Mở rộng `DecisionReport` với `pruned_models: list[str] = Field(default_factory=list)` và hiện thực `_prune_correlated_candidates()`.
  - Đồng bộ `models.complexity_penalty = 0.25` và `split.horizon_h = 52` trong `config.py`, `scripts/generate_config.py`, `config.toml`, và `docs/CONFIGURATION.md`.
  - Unit tests TDD trong `tests/unit/test_decision_engine.py` và `tests/unit/test_models_config.py`.
- **Independent Testability:** `uv run pytest tests/unit/test_decision_engine.py tests/unit/test_models_config.py` PASS 100%.
- **Status:** `Done`

### Phase 2: EOD Force-Flat Execution (`backtest.eod_flat_time`)
- **Objective:** Cho phép cấu hình thời điểm đóng toàn bộ vị thế cuối phiên (vd `"14:25"`) trong `HysteresisBuffer` để triệt tiêu overnight gaps đồng bộ ở cả Tier 1, Tier 2 (`tempusonebt`) và `quantautoml diagnose`.
- **Prerequisites:** Phase 1 hoàn thành.
- **Key Deliverables:**
  - Trường `BacktestConfig.eod_flat_time: str | None = None` kèm validator `"HH:MM"`; đặt `eod_flat_time = "14:25"` trong `config.toml` và `scripts/generate_config.py`.
  - Cập nhật `HysteresisBuffer` (`buffer.py`) nhận `eod_flat_time` & `timestamps`, ép `state = 0.0` và `held = 0` khi giờ của nến `>= eod_flat_time` (ghi đè `min_hold_bars`).
  - Nối `eod_flat_time` và `timestamps` vào `OOSBacktestRunner` (`runner.py`) và `evaluate_bundle_segments` (`diagnostics.py`).
  - Unit tests TDD trong `tests/unit/test_buffer.py` và `tests/unit/test_backtest_config.py` (hoặc test config tương ứng).
- **Independent Testability:** `uv run pytest tests/unit/test_buffer.py tests/unit/test_diagnostics.py tests/integration/test_friction_backtest.py` PASS 100%.
- **Status:** `Done`

### Phase 3: Insights Display, Integration & Real-Run Verification
- **Objective:** Hiển thị minh bạch `pruned_models` và `eod_flat_time` trong báo cáo `get-insights`, xác nhận toàn bộ test suite xanh 100% và kiểm chứng replay trên `runs/tb5_label_nov27v2`.
- **Prerequisites:** Phase 1 & Phase 2 hoàn thành.
- **Key Deliverables:**
  - Cập nhật `.agents/skills/get-insights/scripts/extract_insights.py` hiển thị `pruned_models` (Section 5) và `eod_flat_time` (Section 2).
  - Chạy toàn bộ `uv run pytest` + `graphify update .` + replay kiểm chứng trên dữ liệu `nov27v2`.
- **Independent Testability:** `uv run pytest` PASS 100% và `graphify update .` thành công.
- **Status:** `Done`
