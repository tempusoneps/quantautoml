# System Architecture & Technical Specifications: Quant AutoML Pipeline

**System:** Quant AutoML Pipeline  
**Version:** `v1.0.0-PROD-SPEC`  
**Status:** Approved & Implemented (Phases 1–5 + Modular Predict-to-Order Execution + Dual-Tier Realistic Backtest)  
**Standalone Diagrams:**
- 🌐 **Interactive HTML Diagram (Editorial Design):** [`docs/diagrams/architecture.html`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/diagrams/architecture.html)
- 📐 **Vector SVG Diagram:** [`docs/diagrams/architecture.svg`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/diagrams/architecture.svg)

---

## 1. System Overview & Core Philosophy

Quant AutoML Pipeline là hệ thống tự động hóa xây dựng mô hình dự báo alpha phục vụ giao dịch định lượng (Quantitative Trading). Kiến trúc hệ thống tuân thủ 4 nguyên tắc cốt lõi:

1. **Zero Look-ahead Leakage:** Cô lập tuyệt đối dữ liệu tương lai trước khi thực hiện bất kỳ phép tính toán nào. `fit()` chỉ được gọi trên tập Train.
2. **Metric Consistency & Mathematical Soundness:** Nhất quán tối ưu hóa theo Rank IC (Spearman), chọn tổ hợp không tham số (`Equal Weights 1/K` vs `Best Single` kèm cổng Hurdle) và bảo toàn 100% thứ hạng (Rank Invariance) trong hiệu chuẩn xác suất Temperature Scaling.
3. **Earn Its Place & Anti-Overfitting:** Tích hợp kiểm soát đa giả thuyết FDR (Benjamini-Hochberg $\le 0.05$), phạt độ phức tạp mô hình, và áp dụng quy tắc Hurdle Rule $+5\%$ IC Sharpe cho mô hình Ensemble.
4. **Decoupled Low-Latency Inference:** Đóng gói độc lập sang chuẩn ONNX Model Bundle. File suy luận `predictor.py` không phụ thuộc vào framework huấn luyện nặng, đạt độ trễ suy luận $< 5.0\text{ ms/row}$.

---

## 2. End-to-End Pipeline Architecture Diagram

```mermaid
flowchart TD
    subgraph DataStage["Giai đoạn 1: Data Ingestion & Adaptive Temporal Split"]
        RawData["Raw Parquet / CSV\n(features & labels)"] --> Ingest["Ingestion & Timestamp Sync\n(UTC ISO-8601, float32, No Shuffle)"]
        Ingest --> SplitCheck{"Adaptive Check:\nN >= 10,000?"}
        SplitCheck -->|"Yes (N >= 10k)"| StaticSplit["Static 5-Way Split (Purging & Embargo)\nTrain 60% | Cal-A 10% | Cal-B 10% | Val 10% | OOS 10%"]
        SplitCheck -->|"No (N < 5k)"| OOFSplit["OOF-Assisted Split (Purging & Embargo)\nTrain 80% (OOF for Cal-A/B) | Val 10% | OOS 10%"]
    end

    subgraph FeatureStage["Giai đoạn 2: Leakage-Free Feature Funnel"]
        StaticSplit -->|"Train only: fit()\nAll: transform()"| Funnel["7-Stage Feature Funnel\nF1 (NaN/Inf) -> F2 (Variance) -> F3+7 (IC Stability & FDR) ->\nF4 (Fast dCor) -> F5 (Cluster) -> F6 (Regime) -> F8 (JMI)"]
        OOFSplit -->|"Train only: fit()\nAll: transform()"| Funnel
    end

    subgraph ModelStage["Giai đoạn 3: Direct Deep Optuna Tuning"]
        Funnel -->|"Train (5-fold WF)"| FullOptuna["Deep Optuna Tuning\n(TPE Multivariate, full-fold evaluation)\nFactorized Regime x Direction"]
    end

    subgraph OptimizationStage["Giai đoạn 4: Nonparametric Ensemble & Calibration"]
        FullOptuna -->|"Cal-A (or OOF)"| EnsSel["SimpleEnsembleSelector\nEqual Weights (1/K) vs Best Single\n(Hurdle +5% IC Sharpe)"]
        EnsSel -->|"Cal-B (or OOF)"| Calib["Temperature Scaling (T > 0)\n100% Rank Invariant, ECE guard"]
    end

    subgraph PackagingStage["Giai đoạn 5–7: ONNX Packaging, Modular Execution & Dual-Tier Acceptance"]
        Calib --> Bundle["ONNX Model Bundle Packaging\n(preprocessor.onnx, model_*.onnx, meta, schema, predictor.py)"]
        Bundle --> PrecisionCheck{"Numerical Precision\n|y_py - y_onnx| < 1e-4?"}
        PrecisionCheck -->|"Pass"| ExecStage["Giai đoạn 6: Predict-to-Order Execution (tùy chọn)\nExecutionPipeline (stages/: EdgeEV -> EdgeCenter -> Policy -> Risk -> NoTradeBand)\nPolicySelector (Cal/Val) -> 02_policy_artifact.json + order_engine.py (RULE-2)"]
        PrecisionCheck -->|"Fail"| ErrorStop["Raise PrecisionValidationError"]
        ExecStage --> Tier1Test["Giai đoạn 7 — Tier 1: Fast Vectorized OOS Acceptance (NumPy)\n+ Friction Matrix (Fee + Slippage)\n+ Hysteresis Buffer / OrderPlan positions_override\n+ Downside IC & Latency (< 5ms) Gate"]
        Tier1Test -->|"accepted = True"| Tier2Test["Tier 2: Realistic Execution Simulation (tempusonebt)\n+ Next-Bar Open Fill (trade_on_close=False)\n+ Interactive HTML Chart + trades.csv"]
        Tier1Test -->|"accepted = False"| Report["Production Artifacts & Acceptance Report (backtest_report.json)"]
        Tier2Test --> Report
    end
```

---

## 3. Data Flow & Temporal Isolation Architecture

```mermaid
flowchart LR
    subgraph RawFeed["Raw Data Stream"]
        RF["Features & Targets (.parquet)"]
    end

    subgraph TemporalSplit["Adaptive Splitter (RULE-1)"]
        direction TB
        SP["Purging & Embargo (h bars)"]
        TR["Train (60%)"]
        CA["Cal-A (10%)"]
        CB["Cal-B (10%)"]
        VL["Val (10%)"]
        OS["OOS (10%)"]
        SP --> TR
        SP --> CA
        SP --> CB
        SP --> VL
        SP --> OS
    end

    subgraph ProcessingPipelines["Downstream Consumer Stages"]
        FF["Feature Funnel (fit on Train)"]
        GB["GBDT Trio & Optuna (Train/WF)"]
        OP["SimpleEnsembleSelector (Cal-A)"]
        CL["Temperature Calibrator (Cal-B)"]
        VD["Precision Validator (Val)"]
        BT["Friction Backtest (Blind OOS)"]
    end

    RF --> SP
    TR --> FF --> GB
    CA --> OP
    CB --> CL
    VL --> VD
    OS --> BT
```

---

## 4. Mathematical Formulations & Optimization Engines

### 4.1. Nonparametric Ensemble Hurdle Selection
Trên lát cắt `Cal-A` (trước `Cal-B`), `SimpleEnsembleSelector` đánh giá rolling IC Sharpe của từng mô hình đơn lẻ và tổ hợp trọng số đều $w_{\text{eq}} = [1/K, \dots, 1/K]$:
$$\text{hurdle} = \frac{\text{IC Sharpe}(w_{\text{eq}}) - \max_k \text{IC Sharpe}(m_k)}{|\max_k \text{IC Sharpe}(m_k)|}$$
Chỉ chấp nhận `Equal Weights (1/K)` khi $\text{hurdle} \ge \text{hurdle\_ratio}$ (mặc định $+5\%$); ngược lại fallback về `Best Single` (one-hot) để tránh overfit trọng số.

### 4.2. Temperature Scaling & 100% Rank Invariance Contract
Hiệu chuẩn xác suất thực hiện trên tập `Cal-A` qua tham số nhiệt độ duy nhất $T > 0$:
$$\hat{P}_i = \sigma\left(\frac{z_i}{T}\right) = \frac{1}{1 + e^{-z_i / T}}$$
Do $g(z) = z/T$ và hàm sigmoid $\sigma(u)$ đồng biến nghiêm ngặt trên $\mathbb{R}$:
$$\forall a, b: \quad z_a > z_b \iff \sigma\left(\frac{z_a}{T}\right) > \sigma\left(\frac{z_b}{T}\right)$$
$\implies$ **Rank IC trước và sau khi hiệu chuẩn xác suất là đồng nhất $100\%$:**
$$\text{Rank IC}(\hat{P}, Y) \equiv \text{Rank IC}(z, Y)$$

### 4.3. Multi-Horizon Term Structure & FDR Control
Với $M$ features ứng viên, p-values kiểm định giả thuyết được sắp xếp tăng dần: $p_{(1)} \le p_{(2)} \le \dots \le p_{(M)}$.  
Ngưỡng phát hiện sai Benjamini-Hochberg tại mức ý nghĩa $\alpha = 0.05$:
$$k = \max \left\{ i : p_{(i)} \le \frac{i}{M} \alpha \right\}$$
Ràng buộc đơn điệu cấu trúc kỳ hạn (Term Structure Monotonicity):
$$\text{ICIR}(h=1) \ge \text{ICIR}(h=5) \ge \text{ICIR}(h=10) \ge \text{ICIR}(h=21) - \epsilon_{tolerance}$$

### 4.4. Friction Cost Matrix & Hysteresis Buffer (RULE-3)
Lợi nhuận ròng của danh mục sau ma sát thị trường:
$$R_{net, t} = R_{gross, t} - \text{Turnover}_t \times (\text{Fee}_{bps} + \text{Slippage}_{bps})$$
Trong đó $\text{Turnover}_t = \frac{1}{2} \sum_j |w_{j, t} - w_{j, t^-}|$.  
**Dải đệm trễ (Hysteresis Buffer):** Vị thế trong Top 20% chỉ bị loại nếu thứ hạng tụt xuống dưới phân vị $30\%$, giúp giảm $40-60\%$ phí giao dịch và trượt giá thực tế.

---

## 5. Technology Stack & Component Topology

| Layer / Component | Technology | Trách nhiệm kiến trúc |
| :--- | :--- | :--- |
| **Runtime & Language** | Python $\ge 3.12$ | Tối ưu hiệu năng CPU, type hints tĩnh 100%. |
| **Data Ingestion** | `polars`, `numpy` (`np.float32`) | Đọc parquet siêu tốc, đồng bộ UTC ISO-8601 không tạo bản sao. |
| **Feature Analytics** | `scipy.stats`, `scikit-learn` | Fast Distance Correlation, Benjamini-Hochberg FDR, Clustering. |
| **GBDT Trio Pool** | `lightgbm`, `catboost`, `xgboost` | Huấn luyện tabular quant, kích thước model nhỏ, tối ưu Rank IC. |
| **Hyperparameter Tuning** | `optuna` (TPE Multivariate) | Tối ưu hóa Bayesian đa biến đánh giá đủ mọi fold Walk-Forward (`NopPruner`). |
| **Ensemble & Calibration** | `SimpleEnsembleSelector`, `scipy.optimize` | Chọn `Equal Weights (1/K)` vs `Best Single` (Hurdle $+5\%$) trên `Cal-A` và Temperature Scaling trên `Cal-B`. |
| **Inference Packaging** | `onnx`, `onnxruntime` | Xuất Model Bundle siêu nhẹ, độc lập nền tảng, độ trễ $< 5.0\text{ ms}$. |
| **Execution Pipeline** | `numpy`, `pydantic` (`execution/pipeline.py`, `execution/stages/`) | Lắp ghép chuỗi `BaseExecutionStage` nhân quả (`ExecutionPipeline`, `EXECUTION_STAGE_REGISTRY`), chọn policy trên Cal/Val và xuất `order_engine.py` thuần stdlib + `numpy` (`RULE-2`). |
| **Testing & CI Gates** | `pytest`, `pytest-cov` | Kiểm thử TDD, bảo đảm không rò rỉ dữ liệu và sai số số học $< 10^{-4}$. |

---

## 6. Visual Diagrams Gallery

Để xem bản vẽ kiến trúc trực quan có thể tương tác hoặc chèn vào slide báo cáo:
- Mở [`docs/diagrams/architecture.html`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/diagrams/architecture.html) trên trình duyệt.
- Sử dụng file vector [`docs/diagrams/architecture.svg`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/diagrams/architecture.svg) cho tài liệu in ấn hoặc vector editor.
