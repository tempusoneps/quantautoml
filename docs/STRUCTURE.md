# Repository & Codebase Structure: Quant AutoML Pipeline

Tài liệu này cung cấp bản đồ cấu trúc tổng thể của repository `quantautoml`, phân chia các tầng kiến trúc (Architectural Layers), trách nhiệm từng module (Single Responsibility) và quy tắc phụ thuộc (Dependency Rules).

---

## 1. Cây Thư Mục Tổng Thể (Repository Layout)

```
quantautoml/
├── .gitignore
├── pyproject.toml                    # Cấu hình dự án, dependencies, build tool (Hatchling/Flit/UV)
├── README.md                         # Giới thiệu dự án, hướng dẫn cài đặt và sử dụng nhanh
├── docs/                             # Tài liệu kỹ thuật dự án
│   ├── STRUCTURE.md                  # Tài liệu này: Bản đồ cấu trúc thư mục & kiến trúc
│   ├── CONFIGURATION.md              # Cấu hình pipeline và tham số
│   ├── FEATURES.md                   # Danh mục và đặc tả các bộ lọc tính năng
│   ├── .ai/                          # Quy chuẩn dành cho AI Coding Agents
│   │   ├── AI_AGENT_GUIDELINE.md     # Hướng dẫn vai trò, tư duy và workflow của Agent
│   │   ├── GIT_CONVENTIONS.md        # Chuẩn commit, branching và vệ sinh git
│   │   └── RULES.md                  # Các quy tắc bất biến (Hard Gates) của dự án
│   ├── specs/                        # Đặc tả kỹ thuật bám sát mã nguồn theo 7 phase (01 -> 07)
│   ├── superpowers/                  # Thiết kế & kế hoạch triển khai theo từng đợt nâng cấp
│   ├── diagrams/                     # Sơ đồ kiến trúc (architecture.svg, predict-to-order.svg)
│   └── research/                     # Tài liệu nghiên cứu định lượng nội bộ
├── src/                              # Mã nguồn chính của thư viện
│   └── quantautoml/
│       ├── __init__.py               # Package root
│       ├── __main__.py               # Entry-point `python -m quantautoml`
│       ├── cli.py                    # CLI (`run`, `diagnose`, `execution`)
│       ├── pipeline.py               # run_pipeline(): điều phối 7 stage + PipelineResult + alias tên cũ
│       ├── artifacts.py              # Ghi artifact dùng chung (dump_json, save_segment, phase_record...)
│       ├── stages/                   # Một hàm công khai run_<pha>_stage cho mỗi pha (+ RunContext, helper ứng viên)
│       │   ├── context.py            # RunContext(cfg, out)
│       │   ├── candidates.py         # fit_oof_candidates, candidate_scores/probs, model_classes
│       │   ├── data.py               # Pha 01
│       │   ├── features.py           # Pha 02
│       │   ├── models.py             # Pha 03
│       │   ├── ensemble.py           # Pha 04 (prepare_calibration_inputs + run_ensemble_stage)
│       │   ├── packaging.py          # Pha 05
│       │   ├── execution.py          # Pha 06a (tùy chọn)
│       │   └── backtest.py           # Pha 07
│       ├── common/                   # Kiểu dữ liệu, cấu hình và ngoại lệ dùng chung
│       │   ├── __init__.py
│       │   ├── config.py             # Pydantic PipelineConfig (Data, Features, Models, Ensemble, Packaging, Execution, Backtest)
│       │   ├── exceptions.py         # Custom exceptions (DataLeakageError, PrecisionValidationError)
│       │   └── types.py              # Enums (TaskType, SplitMode), Pydantic Schemas, Dataclasses
│       ├── data/                     # Tầng nạp, đồng bộ và phân chia chuỗi thời gian
│       │   ├── __init__.py
│       │   ├── ingestion.py          # Đọc parquet/csv, đồng bộ UTC, bool/text->ordinal, ±Inf->NaN, float32
│       │   ├── task_inference.py     # Suy luận bài toán Binary/Multiclass/Unsupervised từ nhãn Y
│       │   └── splitter.py           # Adaptive Temporal Splitter (5-way static_ratios vs OOF) kèm Purging & Embargo
│       ├── metrics/                  # Tầng tính toán chỉ số định lượng & thống kê
│       │   ├── __init__.py
│       │   ├── ic.py                 # Rank IC (Spearman), ICIR, IC Sharpe, Rolling IC, Downside IC
│       │   ├── fdr.py                # Kiểm soát tỷ lệ phát hiện sai Benjamini-Hochberg (FDR)
│       │   ├── calibration.py        # Đánh giá sai số hiệu chuẩn xác suất (ECE - Expected Calibration Error)
│       │   └── classification.py     # OOS classification metrics (Accuracy, Macro/Weighted F1, AUC, ECE, class_multipliers)
│       ├── features/                 # Tầng phễu lọc đặc trưng hai nhánh v1.9 chống rò rỉ (F0 -> F6)
│       │   ├── __init__.py           # Public exports cho phễu hai nhánh
│       │   ├── funnel.py             # FeatureFunnel điều phối 14 report (F0 -> num F1..F4 | cat F1..F4 -> F5 -> F6) + validate min_features
│       │   ├── base/                 # Hợp đồng nền tảng, rời rạc hóa công bằng & F0 router
│       │   │   ├── __init__.py
│       │   │   ├── filter.py         # BaseFeatureFilter & FitContext (fit trên Train, transform trên all)
│       │   │   ├── _binning.py       # quantile_bin_codes_with_missing, categorical_bin_codes, Miller-Madow MI & SU
│       │   │   └── router.py         # F0: TypeRouter tách numeric vs categorical trên Train
│       │   ├── numeric/              # Nhánh đặc trưng số liên tục (F1_num -> F4_num)
│       │   │   ├── __init__.py
│       │   │   ├── triage.py         # F1_num: exclude_patterns, num_max_nan_ratio, optional winsorize Clip
│       │   │   ├── quality.py        # F2_num: degenerate variance & stationarity (unit-root AND + opt-in gates)
│       │   │   ├── icir.py           # F3_num: Rolling Rank IC, |ICIR|, BH-FDR & monotonic decay
│       │   │   └── redundancy.py     # F4_num: Spearman -> Fast AVL dCor -> IC-Behavior Cluster (top ceil 50%)
│       │   ├── categorical/          # Nhánh đặc trưng phân loại rời rạc (F1_cat, skip F2/F3, F4_cat_dedup)
│       │   │   ├── __init__.py
│       │   │   ├── triage.py         # F1_cat: exclude_patterns, cat_max_nan_ratio, remap Train -> 0..K-1 (unseen -> NaN)
│       │   │   └── dedup.py          # F4_cat_dedup: khử trùng lặp tham lam bằng SU (rank Miller-Madow MI)
│       │   └── merged/               # Hợp nhất hai nhánh & chọn chốt (F5 -> F6)
│       │       ├── __init__.py
│       │       ├── merge_synergy.py  # F5: CrossBranchSUFilter (num x cat) & RegimeSynergyFilter (chi2 0.99, top-k/branch)
│       │       └── jmi.py            # F6: JMIFeatureSelector (Miller-Madow JMI <= max_features)
│       ├── models/                   # Tầng đấu loại mô hình & tối ưu siêu tham số
│       │   ├── __init__.py
│       │   ├── candidates.py         # Modern GBDT Trio wrappers (LightGBM, CatBoost, XGBoost) hỗ trợ sample_weight
│       │   ├── factorized.py         # FactorizedGBDCandidate (multi-head Direction + Regime, binary K_z=2 guard)
│       │   ├── validation.py         # Purged Walk-Forward CV & fold sub-window IC Sharpe scoring
│       │   ├── tournament.py         # 30-trials budget tournament trên Walk-Forward CV
│       │   ├── decision_engine.py    # Quyết định Single vs Ensemble (Diversity, Greedy Pruning, Marginal Gain, WF)
│       │   └── tuner.py              # Full Optuna TPE Multivariate + HyperbandPruner
│       ├── ensemble/                 # Tầng tối ưu hóa trọng số lồi & hiệu chuẩn xác suất
│       │   ├── __init__.py
│       │   ├── slsqp.py              # Tối ưu lồi SLSQP trên Cal-A/Cal-B (Rank-Transformed Pearson C^2 objective)
│       │   ├── bootstrap.py          # Block Bootstrap SLSQP (N=200), Median weight, Shrinkage 1/K & OOB Hurdle
│       │   └── calibration.py        # Temperature Scaling (kèm ECE guard) & Prior-Power class decoder
│       ├── packaging/                # Tầng đóng gói phân phối chuẩn ONNX Model Bundle
│       │   ├── __init__.py
│       │   ├── bundle.py             # Xuất gói Model Bundle (.onnx đơn/đa đầu, meta, schema, predictor.py)
│       │   ├── preprocessor.py       # Dựng preprocessor.onnx v1.9 (Opset 17: IsInf -> Gather -> Clip -> CatRemap)
│       │   ├── converters.py         # Chuyển LightGBM/XGBoost/CatBoost sang ONNX (I/O thống nhất)
│       │   ├── predictor_loader.py   # Nạp predictor.py của bundle (dùng bởi exporter, execution & backtest)
│       │   ├── schema.py             # Sinh và kiểm tra features_schema.json (Data Contract)
│       │   ├── validator.py          # Kiểm tra sai số số học float32 (|y_py - y_onnx| < 10^-4)
│       │   └── templates/
│       │       └── predictor_template.py # Mã nguồn predictor.py siêu nhẹ thuần numpy/onnxruntime
│       ├── execution/                # Tầng chuyển dự báo thành lệnh giao dịch độc lập (Step 06: Predict-to-Order)
│       │   ├── __init__.py
│       │   ├── contracts.py          # ExecutionContext, OrderPlan, PolicyArtifact, ExecutionMetricsSummary
│       │   ├── edge.py               # ExpectedReturnEdge (moment bậc 1 & 2, diffusion session scaling)
│       │   ├── policies.py           # Các chính sách vị thế (Deadzone, NeutralCross, RiskAdjustedEVPolicy...)
│       │   ├── risk.py               # Quản trị rủi ro vị thế (vol targeting, EOD flat, leverage/caps)
│       │   ├── turnover.py           # Rebalance deadband & cost-aware turnover governor
│       │   ├── stages/               # Kiến trúc stage lắp ghép nhân quả (BaseExecutionStage + Registry)
│       │   │   ├── __init__.py       # Export hợp đồng stage, built-in stages, MetaLabelGateStage và registry
│       │   │   ├── base.py           # BarInput, ExecutionState (signals), StageFitContext, StageSpec, BaseExecutionStage
│       │   │   ├── builtin.py        # 7 stage chuẩn (EdgeEV, EdgeCenter, Policy, VolTarget, EntropyGate, SessionFlat, NoTradeBand)
│       │   │   ├── meta_label.py     # Module 1: MetaLabelGateStage (L2-Logistic thuần numpy)
│       │   │   ├── tree_kelly.py     # Module 2: BoostedTreeKellyStage (Shallow Boosted Trees + Fractional Kelly thuần numpy)
│       │   │   └── registry.py       # EXECUTION_STAGE_REGISTRY, register_execution_stage(), build_stage_from_spec()
│       │   ├── pipeline.py           # ExecutionPipeline & StreamingExecutionPipeline (fit chống leakage, Batch == Streaming)
│       │   ├── engine.py             # ComposedOrderEngine (ủy quyền cho ExecutionPipeline) & StreamingOrderEngine
│       │   ├── evolutionary.py       # Module 3: NSGA2PolicyOptimizer (tiến hóa đa mục tiêu Pareto thuần numpy trên Cal)
│       │   ├── selector.py           # PolicySelector (1-of-3 module: meta_label | boosted_tree_kelly | nsga2 + Val hurdle)
│       │   ├── exporter.py           # Xuất order_engine.py độc lập thuần numpy & build_engine_from_artifact()
│       │   ├── runner.py             # ExecutionRunner nạp pre-refit OOS cal cache chống refit leakage
│       │   └── templates/
│       │       └── order_engine_template.py # Mã nguồn order_engine.py độc lập thuần numpy
│       └── backtest/                 # Tầng nghiệm thu chiến lược mù độc lập trên tập OOS (Step 07)
│           ├── __init__.py
│           ├── friction.py           # Mô hình hóa ma trận chi phí (Taker Fee + Slippage) & Turnover
│           ├── buffer.py             # Dải đệm trễ Hysteresis Buffer Bands (Causal EMA + min_hold_bars + EOD flat)
│           ├── evaluator.py          # Tính toán Net Sharpe, Daily Sharpe, DSR, MDD, OOS IC và Downside IC
│           ├── runner.py             # Kịch bản chạy backtest Tier 1 & điều phối Tier 2 trên tập OOS
│           ├── strategy.py           # Chiến lược khớp lệnh thực tế Open[t+1] tích hợp tempusonebt
│           ├── realworld_runner.py   # Tier 2 Real-World Backtest Runner (HTML, returns_curve.png, trades.csv)
│           ├── diagnostics.py        # Chẩn đoán read-only đa segment/regime (close vs next_open)
│           ├── monte_carlo.py        # Kiểm định Monte Carlo OOS (Block Bootstrap, Execution Perturbation, Permutation Null Test)
│           └── walkforward.py        # Nghiệm thu đa cửa sổ Walk-Forward OOS có Purging & Embargo
├── tests/                            # Bộ kiểm thử tự động (Pytest)
│   ├── conftest.py                   # Pytest fixtures tạo dữ liệu tài chính giả lập
│   ├── unit/                         # Unit tests cho từng module riêng lẻ
│   └── integration/                  # Integration tests (Zero Leakage, End-to-End, Friction Backtest)
├── datasets/                         # Thư mục chứa dữ liệu mẫu local (được .gitignore bảo vệ)
└── config.toml                       # File cấu hình mặc định chuẩn cho toàn bộ pipeline
```

---

## 2. Các Tầng Kiến Trúc & Luồng Dữ Liệu (Layer Architecture)

Hệ thống được thiết kế theo mô hình luồng đơn hướng (Unidirectional Data Flow), đi qua 7 tầng chính:

```mermaid
flowchart TD
    L1["1. Data Ingestion & Adaptive Splitting Layer\n(src/quantautoml/data/)"] --> L2["2. Feature Engineering & Filtering Layer\n(src/quantautoml/features/)"]
    L2 --> L3["3. Model Tournament & Optuna Tuning Layer\n(src/quantautoml/models/)"]
    L3 --> L4["4. Convex Ensemble & Calibration Layer\n(src/quantautoml/ensemble/)"]
    L4 --> L5["5. ONNX Bundle Packaging Layer\n(src/quantautoml/packaging/)"]
    L5 --> L6["6. Predict-to-Order Execution Layer\n(src/quantautoml/execution/)"]
    L6 --> L7["7. Friction-Aware OOS Backtesting Layer\n(src/quantautoml/backtest/)"]

    L0["Common Foundation & Types Layer\n(src/quantautoml/common/, src/quantautoml/metrics/)"] -.->|Shared across layers| L1
    L0 -.->|Shared across layers| L2
    L0 -.->|Shared across layers| L3
    L0 -.->|Shared across layers| L4
    L0 -.->|Shared across layers| L5
    L0 -.->|Shared across layers| L6
    L0 -.->|Shared across layers| L7
```

---

## 3. Ma Trận Phân Định Trách Nhiệm Module (Responsibility Matrix)

| Module / Package | Trách Nhiệm Duy Nhất (Single Responsibility) | Các Ký Hiệu Xuất Bản (Exported Symbols) | Phụ Thuộc Hợp Lệ (Allowed Dependencies) |
| :--- | :--- | :--- | :--- |
| `common` | Định nghĩa các kiểu dữ liệu lõi, schemas, enums và custom exceptions. | `TaskType`, `SplitMode`, `SplitResult`, `QuantAutoMLError`, `DataLeakageError` | Thư viện chuẩn, `pydantic` |
| `metrics` | Cung cấp các hàm toán học đo lường hiệu năng định lượng, kiểm định giả thuyết, đo sai số calibration và chỉ số phân lớp OOS. | `calc_rank_ic()`, `calc_ic_sharpe()`, `apply_fdr_correction()`, `calc_ece()`, `calc_classification_metrics()` | `numpy`, `scipy.stats`, `scikit-learn` |
| `data` | Đọc dữ liệu, đồng bộ hóa chuỗi thời gian, suy luận bài toán và chia dữ liệu chống rò rỉ. | `DataIngestion`, `infer_task_type()`, `AdaptiveTimeSeriesSplitter` | `polars`, `pandas`, `numpy`, `common` |
| `features` | Triển khai phễu lọc đặc trưng hai nhánh v1.9 (`F0 -> num F1..F4 \| cat F1..F4 -> F5 -> F6`), chỉ `fit()` trên Train và `transform()` trên các tập còn lại. | `BaseFeatureFilter`, `TypeRouter`, `FeatureFunnel`, `Numeric*Filter`, `Categorical*Filter`, `CrossBranchSUFilter`, `RegimeSynergyFilter`, `JMIFeatureSelector` | `numpy`, `scipy`, `dcor`, `common`, `metrics` |
| `models` | Quản lý pool mô hình GBDT Trio (và `FactorizedGBDCandidate`), tổ chức đấu loại 30 trials và tối ưu siêu tham số bằng Optuna. | `GBDTTrioPool`, `FactorizedGBDCandidate`, `ModelTournament`, `EnsembleDecisionEngine`, `DeepOptunaTuner` | `lightgbm`, `catboost`, `xgboost`, `optuna`, `common`, `metrics` |
| `ensemble` | Tối ưu hóa trọng số lồi SLSQP khả vi $C^2$, hiệu chuẩn xác suất Temperature Scaling (kèm ECE guard) và prior-power class decoding. | `SmoothSLSQPOptimizer`, `BootstrapShrinkageEnsemble`, `TemperatureCalibrator` | `scipy.optimize`, `numpy`, `common`, `metrics` |
| `packaging` | Xuất toàn bộ mô hình (đơn/đa đầu factorized) và tiền xử lý thành ONNX Model Bundle độc lập, kiểm tra sai số số học $< 10^{-4}$. | `ONNXBundleExporter`, `validate_numerical_precision()`, `FeatureSchemaContract` | `onnx`, `onnxruntime`, `common` |
| `execution` | Chuyển xác suất dự báo thành kế hoạch tỷ trọng vị thế (Predict-to-Order) qua `ExecutionPipeline` dạng stage lắp ghép nhân quả, chọn policy trên Cal/Val chống refit leakage và xuất `order_engine.py` độc lập. | `ExecutionPipeline`, `StreamingExecutionPipeline`, `BaseExecutionStage`, `EXECUTION_STAGE_REGISTRY`, `register_execution_stage()`, `ComposedOrderEngine`, `ExpectedReturnEdge`, `PolicySelector`, `export_order_engine()` | `numpy`, `common`, `packaging` |
| `backtest` | Mô phỏng danh mục thực tế có tính phí giao dịch, trượt giá và dải đệm trễ (Tier 1 & Tier 2 `tempusonebt`) để nghiệm thu độc lập trên OOS. | `FrictionCostModel`, `HysteresisBuffer`, `evaluate_oos_performance()`, `OOSBacktestRunner`, `RealWorldBacktestRunner` | `numpy`, `pandas`, `tempusonebt`, `common`, `metrics`, `packaging` |

---

## 4. Quy Tắc Ranh Giới & Phụ Thuộc (Boundaries & Coupling Rules)

1. **Ranh giới phụ thuộc một chiều (No Cyclic Dependencies):**
   - Tầng `common` và `metrics` là nền móng, không được phép import bất kỳ module nào thuộc các tầng bên trên (`data`, `features`, `models`, `ensemble`, `packaging`, `execution`, `backtest`).
   - Các package tầng không được import `quantautoml.stages` hay `quantautoml.pipeline`; chỉ `pipeline.py` và `stages/` được phép ghép các tầng lại (xem `docs/EXTENDING.md`).
   - Tầng `packaging`, `execution` và `backtest` là các tầng cuối, chỉ sử dụng artifacts và interface của các tầng trước.
2. **Quy tắc cô lập Engine suy luận & khớp lệnh (Inference & Execution Decoupling):**
   - File template `src/quantautoml/packaging/templates/predictor_template.py` (xuất thành `predictor.py`) chỉ phụ thuộc vào `numpy` và `onnxruntime`; file `src/quantautoml/execution/templates/order_engine_template.py` (xuất thành `order_engine.py`) chỉ phụ thuộc thuần `numpy`. Cả hai **hoàn toàn độc lập** với thư viện `quantautoml` để có thể triển khai trực tiếp trên production service.
3. **Quy tắc bất biến rò rỉ dữ liệu:**
   - Mọi phương thức `fit()` trong `src/quantautoml/features/` và `src/quantautoml/models/` chỉ được nhận dữ liệu của tập `Train`. Bất kỳ hành vi truyền dữ liệu của `Val`, `Cal`, hoặc `OOS` vào `fit()` đều là lỗi kiến trúc nghiêm trọng.
