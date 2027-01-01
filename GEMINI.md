# Agent Guide

This file is generated from project documentation. Do not edit it directly.


# AI Agent Guidelines — Quant AutoML Pipeline

Tài liệu này định hình vai trò, tư duy kỹ thuật và các quy chuẩn hành vi cho AI Coding Agent khi tham gia phát triển, bảo trì và mở rộng dự án **Quant AutoML Pipeline**.

---

## 1. Vai Trò & Tôn Chỉ Kỹ Thuật (Persona & Core Philosophy)

- **Vai trò:** Bạn đóng vai trò là một **Senior Quantitative Developer & Systems Architect**.
- **Tư duy định lượng (Quant Mindset):**
  - Luôn coi dữ liệu tài chính là tín hiệu có độ nhiễu cao (low signal-to-noise ratio).
  - Không bao giờ chấp nhận kết quả "trông có vẻ tốt" mà không qua kiểm định thống kê và kiểm tra rò rỉ dữ liệu.
  - Phức tạp phải mang lại giá trị: Từ chối các mô hình cồng kềnh nếu không vượt trội hơn baseline tối thiểu $5\%$ IC Sharpe.
- **Tư duy kỹ thuật phần mềm (Engineering Mindset):**
  - **TDD (Test-Driven Development):** Luôn viết test trước, xác nhận test fail (RED), viết code tối thiểu để test pass (GREEN), sau đó tái cấu trúc (REFACTOR).
  - **Single Responsibility Principle (SRP):** Mỗi file chỉ đảm nhận một nhiệm vụ duy nhất.
  - **Strict Typing:** Sử dụng 100% type hints chuẩn Python 3.12+, Pydantic schemas cho data contract, không dùng kiểu `Any` mơ hồ.

---

## 2. Quy Trình Làm Việc Tiêu Chuẩn Cho Agent (Workflow)

```mermaid
flowchart TD
    Init["0. Session Onboarding: xác định Git Branch & ngữ cảnh"] --> A["1. Đọc docs/ (STRUCTURE, specs/, CONFIGURATION)"]
    A --> B["2. Xác định phạm vi task từ yêu cầu của người dùng"]
    B --> C["3. Viết Unit Test trong tests/unit/ (Failing Test)"]
    C --> D["4. Hiện thực hóa mã nguồn tối thiểu trong src/quantautoml/"]
    D --> E["5. Chạy pytest để xác nhận PASS 100%"]
    E --> F["6. Kiểm tra Leakage & Numerical Precision"]
    F --> G["7. Cập nhật tài liệu liên quan & Commit"]
```

### 2.1. Giao Thức Khởi Động Phiên Làm Việc (Session Onboarding)
Do AI Agent không có bộ nhớ vĩnh viễn giữa các phiên, **mỗi phiên mới phải thực hiện các bước sau** trước khi code:
1. **Kiểm tra Git Branch:** Chạy `git branch --show-current` để xác định luồng phiên bản hiện tại (ví dụ: `develop/v1.1`, `develop/v1.2`, hoặc `master`).
2. **Kiểm tra lịch sử gần đây:** Chạy `git log --oneline -10` và `git status` để nắm tiến độ và thay đổi đang dở.
3. **Đọc tài liệu liên quan:** [`docs/STRUCTURE.md`](../STRUCTURE.md) để đặt đúng file/package, và spec tương ứng trong [`docs/specs/`](../specs/) cho giai đoạn đang làm.
4. **Báo cáo định hướng:** Tóm tắt ngắn gọn nhánh hiện tại, trạng thái repo và phạm vi công việc dự kiến, rồi xác nhận với người dùng trước khi bắt đầu.

### 2.2. Các bước bắt buộc khi thực hiện task:
1. **Tham chiếu tài liệu trước khi code:**
   - Đọc [`docs/STRUCTURE.md`](../STRUCTURE.md) để đặt đúng file, đúng package.
   - Đọc spec của giai đoạn liên quan trong [`docs/specs/`](../specs/) để hiểu hợp đồng hiện có và lý do chọn giải pháp (không tự ý quay lại các hướng tiếp cận đã bị loại bỏ như Isotonic Regression hay Direct Rank SLSQP).
2. **Không tự ý mở rộng phạm vi (Zero Scope Creep):**
   - Chỉ giải quyết đúng task được giao. Không viết thêm code dự phòng cho tương lai (nguyên tắc YAGNI - You Aren't Gonna Need It).
3. **Evidence Before Assertions (Bằng chứng thực nghiệm):**
   - Không bao giờ tuyên bố tính năng đã hoàn thành nếu chưa chạy lệnh kiểm thử thực tế và xác nhận output thành công.

---

## 3. Nguyên Tắc An Toàn Định Lượng (Quant Safety Directives)

1. **Tuyệt đối không vi phạm Zero Look-Ahead Leakage:**
   - Mọi feature filter có liên quan đến nhãn hoặc thống kê phân phối tương lai bắt buộc **chỉ được gọi `fit()` trên tập Train**.
   - Các tập `Cal-A`, `Cal-B`, `Val`, `OOS` chỉ được gọi `transform()`.
2. **Hợp đồng độ chính xác số học (Numerical Precision Contract):**
   - Toàn bộ tensor và ma trận số học phải dùng `np.float32`.
   - Khi export sang ONNX, bắt buộc kiểm tra: $\max |\hat{y}_{python} - \hat{y}_{onnx}| < 10^{-4}$.
3. **Decoupled Inference Engine:**
   - File suy luận `predictor.py` khi được export vào bundle phải hoàn toàn độc lập, không được `import quantautoml` hay các framework huấn luyện nặng (PyTorch, Optuna, Scikit-Learn). Chỉ sử dụng duy nhất `numpy` và `onnxruntime`.

---

## 4. Hướng Dẫn Debug & Xử Lý Sự Cố (Root-Cause Debugging)

Khi gặp lỗi test thất bại hoặc ngoại lệ:
- **Tìm nguyên nhân gốc rễ (Root Cause):** Không "chắp vá" hoặc sửa tạm assertion trong file test để pass.
- **Trace ngược dòng dữ liệu:** Kiểm tra timestamp, kiểu dữ liệu (`float32` vs `float64`), shape của mảng numpy, và giá trị null/NaN.
- **Kiểm tra biên (Edge Cases):** Dữ liệu rỗng, dữ liệu có 1 dòng, dữ liệu toàn NaN, chuỗi thời gian bị lệch khoảng cách nến.

# Project Rules & Invariants — Quant AutoML Pipeline

Tài liệu này tập hợp các quy tắc bất biến (Invariants / Hard Gates) bắt buộc mọi lập trình viên và AI Agent phải tuân thủ khi phát triển mã nguồn trong dự án **Quant AutoML Pipeline**.

Các ngưỡng, bộ lọc và cổng chất lượng khác (FDR, hurdle ensemble, ECE guard, precision tolerance, ...) là **quyết định thiết kế có thể cấu hình** trong `config.toml`, được mô tả trong `docs/specs/` và `docs/CONFIGURATION.md`; chúng không phải là rule bất biến.

---

## 🚨 BẢNG QUY TẮC CỐT LÕI (CORE HARD GATES)

| Mã Quy Tắc | Tên Quy Tắc | Bản Chất Kỹ Thuật / Ngưỡng Ràng Buộc | Chế Tài / Hậu Quả Vi Phạm |
| :--- | :--- | :--- | :--- |
| **RULE-1** | **Zero Look-Ahead Leakage** | `fit()` chỉ được gọi trên tập Train. Cấm xáo trộn dữ liệu (`shuffle=False`). Áp dụng Purging & Embargo $h$ nến giữa các ranh giới thời gian. | Pipeline lập tức dừng, ném `DataLeakageError`. Code không được merge. |
| **RULE-2** | **Decoupled Inference Engine** | Script suy luận `predictor.py` xuất ra trong Model Bundle **không được phép `import quantautoml`**, PyTorch, LightGBM, Scikit-Learn hay Optuna. Chỉ dùng `numpy` và `onnxruntime`. `order_engine.py` chỉ dùng `numpy` và thư viện chuẩn. | Đảm bảo tính siêu nhẹ, độc lập nền tảng và độ trễ suy luận $< 5.0\text{ ms/row}$. |
| **RULE-3** | **Nghiệm Thu Sau Chi Phí Ma Sát** | Nghiệm thu OOS (Giai đoạn 6) bắt buộc tính toán **Net Sharpe sau khi trừ chi phí giao dịch (Fees + Slippage)** và có cơ chế kiểm soát vòng quay danh mục (Hysteresis Buffer Bands hoặc turnover governor của tầng Execution). | Loại bỏ các chiến lược "lãi ảo trên giấy" nhưng lỗ nặng trong thực tế vì phí sàn. |
| **RULE-4** | **Cấm Tự Chạy Pipeline Training** | AI Agent **không bao giờ được phép tự chạy** `.venv/bin/quantautoml run`, `uv run quantautoml run`, `quantautoml run` hay `python -m quantautoml run`. Chỉ chuẩn bị/kiểm duyệt config rồi đưa lệnh để người dùng tự chạy. | Tránh chiếm tài nguyên và tự ý kích hoạt các lượt chạy dài ngoài kiểm soát. |
| **RULE-5** | **Test Case Nhanh, Chỉ Kiểm Tra Cú Pháp** | Các test case **chỉ nên kiểm tra cú pháp, import, schema và hợp đồng giao diện**, không viết test kiểm tra logic nặng. **Tuyệt đối không được phép có test case chạy lâu.** | Giữ tốc độ phản hồi và kiểm thử gần như tức thời. |
| **RULE-6** | **Đồng Bộ Tài Liệu & Diagram Khi Đổi Code** | Mọi thay đổi về hành vi, công thức, cấu hình, CLI/API, artifact đầu ra, luồng giai đoạn hoặc cấu trúc module **phải cập nhật đồng thời tài liệu (`docs/`), sơ đồ kiến trúc/pha (`docs/diagrams/*.{svg,html}`)** theo bảng ánh xạ tại `.agents/rules/keep-docs-in-sync.md`, và chạy lại `scripts/generate_readme.sh` / `scripts/generate_agents_markdown.sh` khi sửa file nguồn. | Tránh lệch tài liệu/sơ đồ–mã nguồn; đảm bảo `docs/`, `docs/diagrams/`, `README.md` và `AGENTS.md`/`GEMINI.md`/`CLAUDE.md` luôn phản ánh đúng code hiện tại. |
| **RULE-7** | **Cấm Chạy Python Inline** | Tuyệt đối **không chạy mã Python inline** qua `python -c`, `python3 -c`, `.venv/bin/python -c` hoặc heredoc (`python - << 'EOF'`, `.venv/bin/python - << 'EOF'`). Mọi script tạm/ad-hoc bắt buộc phải ghi thành file `.py` trong thư mục artifact/scratch hoặc `/tmp/` rồi mới thực thi. | Giữ lệnh shell minh bạch, dễ đọc/kiểm tra lại, dễ tái lập và tránh lỗi escape chuỗi trong terminal. |
| **RULE-8** | **Tư Duy AutoML Tổng Quát (AutoML-First)** | Mọi đề xuất, ý tưởng hay nâng cấp phải hướng tới **hệ thống AutoML tổng quát** có khả năng **tự thích nghi trên mọi tài sản, mọi khung thời gian, mọi mức phí** (bất biến thang đo, tự học nhân quả trên `Train`/`Cal`). Cấm đề xuất giải pháp chính là chỉnh tay/hard-code theo 1 tập dữ liệu cụ thể. | Đảm bảo khả năng tổng quát hóa đa thị trường và tránh overfit cấu hình vào một tập dữ liệu đơn lẻ. |

---

## 2. Tiêu Chuẩn Lập Trình & Chất Lượng Mã Nguồn (Code Quality Standards)

1. **Python $\ge 3.12$ & Static Typing:**
   - 100% các hàm, phương thức và lớp phải có Type Hints đầy đủ.
   - Sử dụng `Pydantic` v2 hoặc `@dataclass` cho các data contract / cấu hình.
2. **Xử lý ngoại lệ minh bạch:**
   - Sử dụng các lớp ngoại lệ chuyên biệt kế thừa từ `quantautoml.common.exceptions.QuantAutoMLError`.
   - Không dùng `try ... except Exception: pass` nuốt lỗi.
3. **Tuân thủ ranh giới thư mục:**
   - Tuân thủ nghiêm ngặt bảng phân chia trách nhiệm trong [`docs/STRUCTURE.md`](../STRUCTURE.md).
   - Module tầng dưới không được phép phụ thuộc ngược (reverse dependency) lên module tầng trên.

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

# Git Conventions — Quant AutoML Pipeline

Tài liệu này quy định các tiêu chuẩn làm việc với Git, cấu trúc commit message, quy ước đặt tên nhánh và vệ sinh repository cho dự án **Quant AutoML Pipeline**.

---

## 1. Cấu Trúc Nhánh (Branching Strategy)

Dự án duy trì cấu trúc nhánh tinh gọn theo các phiên bản phát hành chính:

### 1.1. Các Nhánh Chính Của Dự Án (Core Branches)
- **`master`**: Nhánh sản xuất (production-ready). Chứa mã nguồn ổn định nhất của các phiên bản đã nghiệm thu và phát hành chính thức.
- **`develop/v1.0`**: Nhánh phát triển chính cho phiên bản **v1.0** (Quant AutoML Pipeline cốt lõi hiện tại). Mọi công việc triển khai các giai đoạn/task của v1.0 được tích hợp trực tiếp vào nhánh này.
- **`develop/v1.1`**: Nhánh phát triển dành cho phiên bản tiếp theo **v1.1** (các tính năng mở rộng, nâng cấp thuật toán và tối ưu hóa hạ tầng sau v1.0).

### 1.2. Nhánh Dành Riêng Cho Contributor (Contributor Branches Only)
Các nhà đóng góp bên ngoài (contributors) khi thực hiện pull request bắt buộc phải phân nhánh từ nhánh develop tương ứng theo quy ước:
- **`feature/<phase>-<task>`**: Dành cho contributor phát triển tính năng hoặc sub-system mới (Ví dụ: `feature/p1-ingestion`, `feature/p2-fast-dcor`).
- **`fix/<issue-name>`**: Dành cho contributor sửa lỗi hoặc khắc phục bug.
- **`refactor/<component-name>`**: Dành cho contributor tái cấu trúc module mà không đổi logic.

---

## 2. Chuẩn Commit Message (Conventional Commits)

Định dạng bắt buộc:
```text
<type>(<scope>): <mô tả ngắn gọn bằng thể mệnh lệnh (imperative)>

[Phần thân (body) mô tả chi tiết lý do và sự thay đổi - Tùy chọn]

[Footer tham chiếu issue hoặc PR - Tùy chọn]
```

### 2.1. Danh mục Types:
- **`feat`**: Tính năng mới hoặc sub-system mới được hiện thực.
- **`fix`**: Sửa lỗi logic, sửa bug leakage, sửa sai số số học.
- **`test`**: Bổ sung hoặc chỉnh sửa unit test, integration test, fixtures.
- **`refactor`**: Tái cấu trúc code (tách module, tối ưu hóa class) mà không thay đổi chức năng.
- **`perf`**: Cải tiến hiệu năng tính toán (ví dụ: chuyển từ dCor $\mathcal{O}(N^2)$ sang Fast dCor $\mathcal{O}(N \log N)$).
- **`docs`**: Cập nhật tài liệu kỹ thuật, kế hoạch, guide hoặc docstring.
- **`chore`**: Cập nhật dependencies, cấu hình CI, cấu hình linters/formatters.

### 2.2. Danh mục Scopes chuẩn của dự án:
- `(data)`: Ingestion, task inference, temporal splitter, purging & embargo.
- `(features)`: Các bộ lọc tính năng F1 đến F8, Feature Funnel.
- `(metrics)`: Rank IC, ICIR, IC Sharpe, Benjamini-Hochberg FDR, ECE.
- `(models)`: Tournament, Decision Engine, Modern GBDT Trio, Optuna Tuner.
- `(ensemble)`: SLSQP Optimizer, Bootstrap Shrinkage, Temperature Calibration.
- `(packaging)`: Export ONNX Bundle, schema data contract, precision validator.
- `(backtest)`: Blind OOS Runner, friction cost model, hysteresis buffer bands.
- `(common)`: Shared types, exceptions, base classes.
- `(setup)`: `pyproject.toml`, Git config, linters.

### 2.3. Ví dụ chuẩn:
```text
feat(data): implement AdaptiveTimeSeriesSplitter with purging and embargo
test(data): add tests for OOF split mode when sample size < 5000
fix(ensemble): use rank-transformed pearson in SLSQP to fix zero-gradient issue
perf(features): optimize distance correlation using fast dcor algorithm
docs(plan): update TRADE-OFF.md with mathematical justification for temperature scaling
```

---

## 3. Tần Suất Commit & Quy Tắc Vệ Sinh (Git Hygiene)

1. **Commit theo từng chu kỳ TDD nhỏ:**
   - Commit ngay sau khi hoàn thành một task có kiểm thử PASS hoàn chỉnh (Atomic Commits).
   - Không dồn nhiều ngày công việc hay nhiều sub-system độc lập vào một commit khổng lồ.
2. **Những thứ TUYỆT ĐỐI KHÔNG commit:**
   - Không commit file dữ liệu lớn (`*.parquet`, `*.csv` trong `datasets/`).
   - Không commit các model bundle lớn đã train (`*.onnx` dung lượng lớn; chỉ chấp nhận mock fixture giả lập $< 50\text{ KB}$ trong `tests/fixtures/`).
   - Không commit cache của Python/IDE (`__pycache__/`, `.pytest_cache/`, `.mypy_cache/`, `.idea/`, `.vscode/`).
   - Không commit API keys, credentials bí mật.
