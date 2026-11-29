# Directory & File Structure — `v1.1-fix4`

Tài liệu này xác định chính xác các file chịu tác động và ranh giới trách nhiệm cho `v1.1-fix4`. Không tạo thêm module mới để tránh phân mảnh không cần thiết (YAGNI).

## Directory Tree (Files Touched)

```
quantautoml/
├── config.toml                                 # [Modify] horizon_h = 52, complexity_penalty = 0.25, eod_flat_time = "14:25"
├── src/
│   └── quantautoml/
│       ├── common/
│       │   └── config.py                       # [Modify] ModelsConfig.complexity_penalty = 0.25, BacktestConfig.eod_flat_time
│       ├── models/
│       │   └── decision_engine.py              # [Modify] Greedy diversity pruning + DecisionReport.pruned_models
│       └── backtest/
│           ├── buffer.py                       # [Modify] Hỗ trợ eod_flat_time + timestamps ép đóng lệnh cuối phiên
│           ├── runner.py                       # [Modify] Truyền eod_flat_time & oos.timestamps vào HysteresisBuffer
│           └── diagnostics.py                  # [Modify] Truyền eod_flat_time & seg.timestamps vào HysteresisBuffer
├── scripts/
│   └── generate_config.py                      # [Modify] Đồng bộ horizon_h = 52, complexity_penalty = 0.25, eod_flat_time = "14:25"
├── tests/
│   ├── unit/
│   │   ├── test_decision_engine.py             # [Modify] Unit tests TDD cho Greedy Diversity Pruning
│   │   ├── test_models_config.py               # [Modify] Test default complexity_penalty == 0.25
│   │   └── test_buffer.py                      # [Modify] Unit tests TDD cho eod_flat_time (kể cả min_hold_bars & validation)
│   └── integration/
│       ├── test_zero_leakage_models.py         # [Verify] Không regression & schema 02_decision_report.json
│       └── test_friction_backtest.py           # [Verify] Không regression cho Tier 1/Tier 2 backtest
├── .agents/
│   └── skills/
│       └── get-insights/
│           └── scripts/
│               └── extract_insights.py         # [Modify] Hiển thị pruned_models (Section 5) & eod_flat_time (Section 2)
└── docs/
    ├── CONFIGURATION.md                        # [Modify] Cập nhật complexity_penalty = 0.25, horizon_h, eod_flat_time
    └── plan/
        └── v1.1-fix4/                          # [Create] Bộ tài liệu quy hoạch cho v1.1-fix4
            ├── SCOPE.md
            ├── PHASES.md
            ├── STRUCTURE.md
            ├── ARCHITECTURE.md
            ├── TRADE-OFF.md
            └── PLAN.md
```

## Component & File Responsibilities

| File / Module | Responsibility | Key Interfaces / Exports | Dependencies |
| :--- | :--- | :--- | :--- |
| `src/quantautoml/common/config.py` | Khai báo `ModelsConfig` (`complexity_penalty = 0.25`) và `BacktestConfig` (`eod_flat_time: str \| None = None` với validator `"HH:MM"`). | `ModelsConfig`, `BacktestConfig` | `pydantic` |
| `scripts/generate_config.py` & `config.toml` | Sinh và lưu cấu hình chuẩn (`horizon_h = 52`, `complexity_penalty = 0.25`, `eod_flat_time = "14:25"`). | `generate_config()` | Thư viện chuẩn Python |
| `src/quantautoml/models/decision_engine.py` | Xếp hạng ứng viên từ `TournamentResult`, cắt tỉa tham lam các mô hình trùng lặp (`corr >= diversity_threshold`), đánh giá 3 cổng RULE-05 và trả về `DecisionReport`. | `DecisionType`, `DecisionReport`, `ModelDecisionEngine.evaluate()`, `_prune_correlated_candidates()` | `numpy`, `pydantic`, `scipy.stats`, `common.config`, `metrics.ic`, `models.tournament` |
| `src/quantautoml/backtest/buffer.py` | Chuyển `scores` → `positions {-1, 0, +1}` bằng EMA, rolling percentile, hysteresis bands, `min_hold_bars`, và ép `state = 0` khi `timestamp >= eod_flat_time`. | `HysteresisBuffer` | `numpy` |
| `src/quantautoml/backtest/runner.py` & `diagnostics.py` | Truyền `cfg.eod_flat_time` và `timestamps` của segment vào `HysteresisBuffer` để Tier 1, Tier 2 và `diagnose` dùng chung một chuỗi `positions`. | `OOSBacktestRunner.run()`, `evaluate_bundle_segments()` | `backtest.buffer`, `common.config` |
| `tests/unit/test_decision_engine.py`, `test_models_config.py`, `test_buffer.py` | Bộ kiểm thử TDD cho pruning, config defaults và EOD force-flat. | Pytest test functions | `pytest`, `numpy` |
| `.agents/skills/get-insights/scripts/extract_insights.py` | Trích xuất báo cáo Markdown hiển thị thêm `pruned_models` (Section 5) và `eod_flat_time` (Section 2). | `_render_models_section()`, `_render_config_section()` | Thư viện chuẩn Python |

## Design Rules & Boundaries

1. **Single Responsibility:** Logic cắt tỉa chỉ nằm trong `decision_engine.py`; không rò rỉ sang `tournament.py`, `tuner.py` hay `pipeline.py`.
2. **Zero Reverse Dependency:** `decision_engine.py` chỉ đọc `TournamentResult` và `ModelsConfig`, tuyệt đối không import `ensemble/`, `packaging/`, hay `backtest/`.
3. **Backward-Compatible Schema:** `DecisionReport.pruned_models` có giá trị mặc định `Field(default_factory=list)` để các file `02_decision_report.json` cũ vẫn parse hợp lệ và các caller cũ không bị vỡ.
