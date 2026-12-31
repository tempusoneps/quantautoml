# Đặc tả Kỹ thuật: Tầng Backtest OOS & Nghiệm thu Thực tế (Phase 07)

Tài liệu này mô tả đặc tả kỹ thuật chi tiết, bám sát 100% mã nguồn hiện tại cho package `src/quantautoml/backtest/` và `src/quantautoml/metrics/classification.py`, bao gồm **Tier 1 Friction-Aware Blind OOS Backtesting**, **Tier 2 RealWorld Backtest (`tempusonebt`)**, **Cross-Regime Diagnostics**, và **Multi-Window Walk-Forward OOS**.

> Đối với tầng chuyển đổi dự báo thành vị thế độc lập (`src/quantautoml/execution/`), xem tài liệu tách riêng tại [`06-execution.md`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/specs/06-execution.md).

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

Tầng Backtest là cổng nghiệm thu cuối cùng của pipeline (`07_backtest`), chỉ đọc frozen model bundle từ `05_packaging/bundle/` và tập dữ liệu mù `split.oos` mà tuyệt đối không huấn luyện hay tinh chỉnh lại bất kỳ tham số nào (`RULE-1`). Tầng này gồm 4 thành phần chính:

1. **Tier 1 — Friction-Aware Blind OOS Backtest (`runner.py`, `buffer.py`, `friction.py`, `evaluator.py`, `metrics/classification.py`)**:
   - Xác minh tính tách biệt chỉ số của tập OOS (`RULE-1`), kiểm tra hợp đồng schema đầu vào (`features_schema.json`), nạp `predictor.py` độc lập để tính điểm số `scores`, đo độ trễ suy luận đơn dòng (`latency_ms`), và tính `ClassificationMetrics` (khi predictor hỗ trợ `predict_proba`).
   - Sinh vị thế qua `HysteresisBuffer` — hoặc nhận trực tiếp mảng `positions_override` từ tầng Execution Policy (xem [`06-execution.md`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/specs/06-execution.md)) khi `[execution]` được bật.
   - Căn chỉnh lợi nhuận theo chế độ `close` hoặc `next_open`, trừ chi phí ma sát qua `FrictionCostModel` (`RULE-3`), và đánh giá 6 cổng nghiệm thu cứng (`OOSMetrics.gates`).
2. **Tier 2 — RealWorld Backtest (`realworld_runner.py`, `strategy.py`)**:
   - **Chỉ kích hoạt** khi Tier 1 đã được chấp nhận (`metrics.accepted == True`), `realworld.enabled == True` và tập OOS có đủ 5 cột OHLCV.
   - Replay nguyên vẹn mảng vị thế (từ `HysteresisBuffer` hoặc từ `06_execution` qua `positions_override`) vào engine khớp lệnh sự kiện `tempusonebt` (`BacktestingPyStrategy`), xuất báo cáo HTML, nhật ký lệnh CSV và biểu đồ PnL tích lũy.
3. **Cross-Regime Diagnostics (`diagnostics.py`)**:
   - Công cụ chỉ đọc (read-only), đánh giá frozen bundle trên nhiều phân đoạn thời gian (`cal_a`, `cal_b`, `val`, `oos`) dưới cả hai giả định khớp lệnh `close` và `next_open`.
4. **Multi-Window Walk-Forward OOS (`walkforward.py`)**:
   - Bộ điều phối đánh giá đa cửa sổ OOS mở rộng tuần tự (`WalkForwardOOSRunner`) với khoảng Purging bắt buộc đúng bằng `horizon_h` nến giữa tập huấn luyện và tập OOS.

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    Bundle["05_packaging/bundle/\n(predictor.py, features_schema.json, ensemble_meta.json)"]
    OOS["01_data/segments/oos.npz\n& other_segments"]
    ExecOut["06_execution/03_oos_order_plan.npz\n(tùy chọn — xem 06-execution.md)"]

    subgraph Tier1["Tier 1: Friction-Aware Blind OOS Backtest"]
        R1["OOSBacktestRunner.run()\nKiểm tra RULE-1 disjoint & Schema"]
        R2["predictor.predict(oos.X)\nĐo latency_ms & ClassificationMetrics"]
        R3{"Có positions_override\ntừ 06_execution?"}
        R4["HysteresisBuffer.positions()\n(EMA -> Rolling Percentile -> State Machine)"]
        R5["evaluate_segment_execution()\nAlign close/next_open + FrictionCostModel"]
        R6["evaluate_oos_performance()\n6 Acceptance Gates -> 01_backtest_report.json"]
        R1 --> R2 --> R3
        R3 -->|"Không"| R4 --> R5
        R3 -->|"Có (target_weights)"| R5
        R5 --> R6
    end

    subgraph Tier2["Tier 2: RealWorld Backtest (tempusonebt)"]
        RWGate{"metrics.accepted\nAND realworld.enabled\nAND đủ OHLCV?"}
        RWRun["RealWorldBacktestRunner.run()\nBacktestingPyStrategy replay positions"]
        RWOut["02_realworld_report.json\nbacktest_report.html, trades.csv, returns_curve.png"]
        RWGate -->|"Đúng"| RWRun --> RWOut
    end

    subgraph Aux["Đánh giá Bổ trợ (Độc lập)"]
        Diag["diagnose_run_dir()\ncal_a/cal_b/val/oos (close & next_open)\n-> 03_regime_diagnostics.json"]
        WF["WalkForwardOOSRunner.run()\nExpanding Windows + Purging horizon_h\n-> WalkForwardOOSReport"]
    end

    Bundle --> R1
    OOS --> R1
    ExecOut -.->|"positions_override"| R3
    R6 --> RWGate
    Bundle -.-> Diag
    OOS -.-> Diag
```

---

## 3. Cấu hình (Configuration Contract)

Các cấu hình được định nghĩa trong `src/quantautoml/common/config.py` dưới dạng Pydantic v2 models (`frozen=True, extra="forbid"`).

### 3.1. Bảng cấu hình `[backtest]` (`BacktestConfig`)

| Tham số | Kiểu dữ liệu | Mặc định | Ràng buộc / Validation | Ý nghĩa |
| :--- | :--- | :--- | :--- | :--- |
| `price_col` | `str` | `"Close"` | Tồn tại trong `feature_names`, hữu hạn và `> 0` | Cột giá đóng cửa dùng để tính lợi nhuận thị trường (chế độ `close`). |
| `open_col` | `str` | `"Open"` | Bắt buộc tồn tại và `> 0` khi `execution_price="next_open"` | Cột giá mở cửa dùng cho chế độ khớp lệnh `next_open`. |
| `execution_price` | `Literal["close", "next_open"]` | `"close"` | `"close"` hoặc `"next_open"` | Giả định giá khớp lệnh khi căn chỉnh lợi nhuận thị trường. |
| `fee_bps` | `float` | `4.0` | `>= 0.0` | Phí giao dịch (taker fee) tính bằng basis points (bps). |
| `slippage_bps` | `float` | `1.0` | `>= 0.0` | Chi phí trượt giá (slippage) tính bằng basis points (bps). |
| `top_pct` | `float` | `0.20` | `0.0 < top_pct < 0.5` | Ngưỡng phân vị vào lệnh Long (`>= 1 - top_pct`) và Short (`<= top_pct`). |
| `exit_pct` | `float` | `0.30` | `0.0 < exit_pct < 0.5`, `exit_pct >= top_pct` | Ngưỡng phân vị thoát lệnh Long (`< 1 - exit_pct`) và Short (`> exit_pct`). |
| `signal_ema_span` | `int` | `1` | `>= 1` | Chu kỳ làm mượt EMA nhân quả trên chuỗi `scores` trước khi xếp hạng phân vị (`1` = không làm mượt). |
| `min_hold_bars` | `int` | `0` | `>= 0` | Số nến nắm giữ tối thiểu bắt buộc trước khi kiểm tra điều kiện thoát vị thế theo `exit_pct`. |
| `eod_flat_time` | `str \| None` | `None` | Định dạng `"HH:MM"` (`00:00`..`23:59`) hoặc `None` | Mốc giờ trong ngày (UTC) để ép vị thế về phẳng (`0.0`). |
| `rank_window` | `int` | `2000` | `>= 20` | Độ dài cửa sổ trượt nhân quả để tính phân vị điểm số trong `HysteresisBuffer`. |
| `ic_window` | `int` | `500` | `>= 20` | Độ dài cửa sổ trượt tính `calc_rolling_ic` (cho ICIR) và mặt nạ `stress` (cho Downside IC). |
| `min_rank_ic` | `float` | `0.035` | — | Ngưỡng cổng nghiệm thu `rank_ic > min_rank_ic`. |
| `min_icir` | `float` | `0.40` | — | Ngưỡng cổng nghiệm thu `icir > min_icir`. |
| `min_net_sharpe` | `float` | `1.20` | — | Ngưỡng cổng nghiệm thu `net_sharpe > min_net_sharpe`. |
| `max_mdd` | `float` | `0.18` | `> 0.0` | Ngưỡng cổng nghiệm thu `max_drawdown < max_mdd`. |
| `downside_quantile` | `float` | `0.20` | `0.0 < downside_quantile < 0.5` | Tỷ lệ phân vị thấp nhất của lợi nhuận thị trường trượt để xác định các nến stress. |
| `min_downside_ic` | `float` | `0.0` | — | Ngưỡng cổng nghiệm thu `downside_ic >= min_downside_ic` (kèm `downside_defined == True`). |
| `mc_enabled` | `bool` | `True` | — | Bật/tắt bộ kiểm định độ bền Monte Carlo sau OOS (`04_monte_carlo_report.json`). |
| `mc_n_simulations` | `int` | `2000` | `50 <= n <= 50000` | Số vòng mô phỏng cho Circular Block Bootstrap (Execution Perturbation giới hạn tối đa `500`, Permutation giới hạn tối đa `1000`). |
| `mc_block_size` | `int \| None` | `None` | `>= 1` hoặc `None` | Độ dài khối block bootstrap; `None` tự động chọn theo quy tắc Politis–White $N^{1/3}$. |
| `mc_slippage_jitter_cv` | `float` | `0.5` | `0.0 <= cv <= 5.0` | Hệ số biến thiên (CV) của nhiễu trượt giá LogNormal (mean = 1) nhân theo biến động tương đối $\|r_{\text{mkt}}\|/\text{median}(\|r_{\text{mkt}}\|)$. |
| `mc_drop_trade_prob` | `float` | `0.05` | `0.0 <= p < 0.5` | Xác suất bỏ lỡ ngẫu nhiên mỗi chuỗi giao dịch liên tục (episode) trong Execution Perturbation. |
| `mc_delay_bar_prob` | `float` | `0.05` | `0.0 <= p < 0.5` | Xác suất trễ khớp lệnh 1 nến cho mỗi chuỗi giao dịch trong Execution Perturbation. |
| `mc_random_state` | `int` | `42` | — | Hạt giống ngẫu nhiên đảm bảo kết quả Monte Carlo tái lập 100%. |

### 3.2. Bảng cấu hình `[realworld]` (`RealWorldConfig`)

| Tham số | Kiểu dữ liệu | Mặc định | Ràng buộc / Validation | Ý nghĩa |
| :--- | :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `False` | — | Bật/tắt Tier 2 RealWorld backtest (`tempusonebt`). |
| `cash` | `float` | `1_000_000.0` | `> 0.0` | Vốn khởi tạo ban đầu. |
| `commission` | `float` | `0.0005` | `>= 0.0` | Tỷ lệ hoa hồng mỗi chiều giao dịch (5 bps = `0.0005`). |
| `margin` | `float` | `1.0` | `> 0.0` | Tỷ lệ ký quỹ yêu cầu (`1.0` = không đòn bẩy). |
| `size` | `str \| int \| float` | `"auto"` | `"auto"`, `"start_cash"` / `"_start_cash"`, số nguyên `>= 1`, hoặc tỷ lệ trong `(0, 1)`; cấm `bool` | Chế độ định cỡ lệnh trong `BacktestingPyStrategy`. |
| `trade_on_close` | `bool` | `False` | — | `False`: lệnh đặt ở nến $t$ khớp tại `Open[t+1]`; `True`: khớp tại `Close[t]`. |
| `out_html` | `str \| None` | `None` | — | Đường dẫn xuất biểu đồ HTML tương tác (mặc định `07_backtest/backtest_report.html`). |
| `out_trades_csv` | `str \| None` | `None` | — | Đường dẫn xuất nhật ký lệnh CSV (mặc định `07_backtest/trades.csv`). |
| `out_returns_curve` | `str \| None` | `None` | — | Đường dẫn xuất biểu đồ PNG PnL tích lũy (mặc định `07_backtest/returns_curve.png`). |
| `ohlcv_open_col` | `str` | `"Open"` | — | Tên cột Open trong ma trận feature. |
| `ohlcv_high_col` | `str` | `"High"` | — | Tên cột High trong ma trận feature. |
| `ohlcv_low_col` | `str` | `"Low"` | — | Tên cột Low trong ma trận feature. |
| `ohlcv_close_col` | `str` | `"Close"` | — | Tên cột Close trong ma trận feature. |
| `ohlcv_volume_col` | `str` | `"Volume"` | — | Tên cột Volume trong ma trận feature. |

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.1. `HysteresisBuffer` (`src/quantautoml/backtest/buffer.py`)

Chuyển đổi chuỗi điểm số liên tục `scores` (`float32`) thành vị thế rời rạc $w_t \in \{-1.0, 0.0, +1.0\}$ hoàn toàn nhân quả qua 3 bước:

1. **Làm mượt tín hiệu (`smooth_scores`)**:
   - Nếu `signal_ema_span == 1` hoặc mảng rỗng: trả về nguyên bản `scores`.
   - Nếu `signal_ema_span > 1`: tính EMA nhân quả trong `float64` với $\alpha = \frac{2}{\text{signal\_ema\_span} + 1}$, bỏ qua giá trị non-finite (không cập nhật trạng thái EMA, giữ `NaN` tại vị trí đó), sau đó ép kiểu về `float32`.
2. **Xếp hạng phân vị cửa sổ trượt nhân quả (`rolling_percentile`)**:
   - Dùng `sliding_window_view` với kích thước $w = \text{rank\_window}$, xử lý theo khối `_CHUNK = 1024`.
   - Tại nến $t \ge w - 1$, xét cửa sổ `scores[t - w + 1 : t + 1]` có $n_{\text{fin}}$ phần tử hữu hạn. Khi `scores[t]` hữu hạn và $n_{\text{fin}} \ge 2$, tính mid-rank percentile:
     $$\text{pct}_t = \frac{\#\{x_i < x_t\} + 0.5 \cdot (\#\{x_i = x_t\} - 1)}{n_{\text{fin}} - 1} \in [0, 1]$$
   - Các nến warm-up ($t < w - 1$) hoặc không đủ $n_{\text{fin}} \ge 2$ có $\text{pct}_t = \text{NaN}$.
3. **Máy trạng thái trễ (`positions_from_percentile`)**:
   - Ngưỡng: `enter_long = 1.0 - top_pct`, `hold_long = 1.0 - exit_pct`, `enter_short = top_pct`, `hold_short = exit_pct`.
   - Khi có `eod_flat_time` và `timestamps`: tính `minute_of_day = ts.astype("datetime64[m]").astype(int64) % 1440` và `is_eod = (minute_of_day >= _eod_minutes)`.
   - Tại mỗi nến $t$ với trạng thái `state` và bộ đếm số nến đang giữ `held`:
     1. Nếu `isnan(pct[t])` hoặc `is_eod[t]`: ép `state = 0.0`, `held = 0`.
     2. Ngược lại, nếu `state != 0.0` và `held < min_hold_bars`: giữ nguyên `state`, tăng `held += 1`.
     3. Ngược lại:
        - Kiểm tra thoát: nếu `state == +1.0` và `pct[t] < hold_long`, hoặc `state == -1.0` và `pct[t] > hold_short` $\Rightarrow$ `state = 0.0, held = 0`.
        - Nếu `state == 0.0`: kiểm tra vào lệnh (`pct[t] >= enter_long` $\Rightarrow$ `state = +1.0, held = 1`; `pct[t] <= enter_short` $\Rightarrow$ `state = -1.0, held = 1`).
        - Nếu vẫn đang giữ vị thế: tăng `held += 1`.

### 4.2. `FrictionCostModel` (`src/quantautoml/backtest/friction.py`)

Hiện thực hóa `RULE-3` (đồng bộ 1-1 với phí một chiều `realworld.commission` của Tier 2):
- Vị thế trước nến 0 mặc định bằng phẳng ($w_{-1} = 0.0$), nên mở vị thế ngay ở nến 0 vẫn bị tính phí.
- Vòng quay danh mục (one-way turnover):
  $$\text{Turnover}_t = 0.5 \cdot |w_t - w_{t-1}|$$
- Vì `fee_bps` và `slippage_bps` là chi phí **một chiều (per-side)** (vào `0 -> +1` trả $1\times$, đóng `+1 -> 0` trả $1\times$, cả vòng trả $2\times$), lợi nhuận ròng được tính theo khối lượng giao dịch thực tế $|w_t - w_{t-1}| = 2 \cdot \text{Turnover}_t$:
  $$R_{\text{net}, t} = R_{\text{gross}, t} - 2 \cdot \text{Turnover}_t \cdot \frac{\text{fee\_bps} + \text{slippage\_bps}}{10^4} = R_{\text{gross}, t} - |w_t - w_{t-1}| \cdot \frac{\text{fee\_bps} + \text{slippage\_bps}}{10^4}$$

### 4.3. `OOSBacktestRunner`, `evaluate_oos_performance` & `ClassificationMetrics`

1. **Kiểm tra & Suy luận (`runner.py`)**:
   - Xác minh `np.intersect1d(oos.index, seg.index).size == 0` với mọi `seg` trong `other_segments` (vi phạm ném `DataLeakageError`).
   - Yêu cầu `oos.y is not None`, `len(oos.X) >= cfg.rank_window + 2`, các cột giá hữu hạn và `> 0`, và kiểm tra `FeatureSchemaContract.check_input(oos.X, names=feature_names)`.
   - Nạp độc lập `bundle_dir/predictor.py`, tính `scores = predictor.predict(oos.X)` và đo độ trễ đơn dòng `_latency_ms` (1 warm-up + trung vị `latency_repeats` lần chạy, mặc định 200).
   - Nếu predictor có `predict_proba`: tính `ClassificationMetrics` qua `calc_classification_metrics()` (`src/quantautoml/metrics/classification.py`, đọc danh sách `classes` từ `ensemble_meta.json`), gồm: `accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`, `log_loss` (clip xác suất vào $[10^{-7}, 1.0]$), `roc_auc` (Mann-Whitney U cho nhị phân; macro one-vs-rest cho đa lớp), `ece` (`calc_ece`), `per_class` (`ClassMetrics`) và `confusion_matrix`.
   - Nếu `positions_override` được truyền vào (ví dụ `target_weights` từ Phase `06_execution` — xem [`06-execution.md`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/specs/06-execution.md)), kiểm tra độ dài khớp `n` rồi sử dụng trực tiếp; ngược lại chạy `HysteresisBuffer.positions(scores, timestamps=oos.timestamps)`.
2. **Căn chỉnh lợi nhuận thực thi (`evaluate_segment_execution`)**:
   - `"close"`: $r_{\text{mkt}, t} = \frac{\text{Close}_{t+1}}{\text{Close}_t} - 1$, `pos = positions[:-1]`, `eval = [:-1]`.
   - `"next_open"`: $r_{\text{mkt}, t} = \frac{\text{Open}_{t+2}}{\text{Open}_{t+1}} - 1$, `pos = positions[:-2]`, `eval = [:-2]`.
   - $R_{\text{gross}, t} = \text{pos}_t \cdot r_{\text{mkt}, t}$.
   - Hệ số năm hóa từ timestamp: $\text{periods\_per\_year} = \frac{N - 1}{(t_{N-1} - t_0)_{\text{sec}} / (365.25 \times 86400)}$.
   - Số khoảng trống phiên (`n_overnight_gaps`): số bước $\Delta t > 3.0 \cdot \text{median}(\Delta t)$ (`_GAP_FACTOR = 3.0`).
3. **Chỉ số & 6 Cổng nghiệm thu (`evaluator.py`)**:
   - `rank_ic`: `calc_rank_ic(scores, y)[0]`; `icir`: `calc_icir(calc_rolling_ic(scores, y, cfg.ic_window))`.
   - `downside_ic`: Mặt nạ `stress` gồm các nến có tổng lợi nhuận thị trường trượt trên `cfg.ic_window` nằm trong phân vị $\le \text{downside\_quantile}$. Chỉ hợp lệ (`downside_defined = True`) khi `n_stress >= 30` (`_MIN_STRESS_BARS`), `ptp(scores[stress]) > 0` và `ptp(y[stress]) > 0`; ngược lại `downside_ic = 0.0` và cổng thất bại.
   - `gross_sharpe` & `net_sharpe`: $\frac{\bar{r}}{s_r}\sqrt{\text{periods\_per\_year}}$ (`ddof=1`, `0.0` nếu $N < 2$ hoặc $s_r \le 10^{-15}$).
   - `daily_net_sharpe`: Gộp lợi nhuận ròng theo ngày lịch UTC $r_{\text{day}} = \prod (1 + R_{\text{net}, t}) - 1$, tính Sharpe với `252.0` ngày/năm (yêu cầu $\ge 2$ ngày).
   - `deflated_sharpe_ratio`: Xác suất $P(SR^* > 0) = \Phi(z)$ điều chỉnh theo skewness $\gamma_3$ và kurtosis $\gamma_4$ (trên chuỗi ngày nếu $\ge 5$ ngày, ngược lại trên chuỗi nến):
     $$z = \frac{SR \sqrt{n - 1}}{\sqrt{\max\!\left(1 - \gamma_3 SR + \frac{\gamma_4 - 1}{4} SR^2,\; 10^{-12}\right)}}$$
   - `max_drawdown`: $\max_t \left(1 - \frac{E_t}{\max_{s \le t} E_s}\right)$ với $E = [1.0, \prod(1 + R_{\text{net}})]$, clip vào $[0, 1]$.
   - **6 Cổng nghiệm thu (`gates`)**:
     - `"rank_ic"`: `rank_ic > cfg.min_rank_ic`
     - `"icir"`: `icir > cfg.min_icir`
     - `"net_sharpe"`: `net_sharpe > cfg.min_net_sharpe`
     - `"mdd"`: `max_drawdown < cfg.max_mdd`
     - `"latency"`: `latency_ms is not None and latency_ms < latency_budget_ms`
     - `"downside_ic"`: `downside_defined and downside_ic >= cfg.min_downside_ic`
   - `accepted = (len(failed_gates) == 0)`.

### 4.4. Cross-Regime Diagnostics (`src/quantautoml/backtest/diagnostics.py`)

- `evaluate_bundle_segments()` và `diagnose_run_dir()` đánh giá frozen bundle (không fit, không sửa file bundle) trên các phân đoạn mặc định `("cal_a", "cal_b", "val", "oos")` trong `01_data/segments/`.
- Với mỗi phân đoạn đủ điều kiện (`y is not None` và `n >= cfg.rank_window + 2`), tính `scores` và `positions` bằng `HysteresisBuffer`, sau đó gọi `evaluate_segment_execution` cho **cả hai chế độ** `close` và `next_open`.
- `quant_gates` loại bỏ cổng `"latency"` (`quant_accepted = all(quant_gates.values())`).

### 4.5. Tier 2 `RealWorldBacktestRunner` & `BacktestingPyStrategy` (`realworld_runner.py`, `strategy.py`)

- Trong `OOSBacktestRunner.run()`, Tier 2 chỉ chạy khi `ohlcv_df is not None and metrics.accepted and tier2_enabled`.
- `_prepare()` kiểm tra `ohlcv_df` có `DatetimeIndex`, `positions` khớp độ dài và hữu hạn trong $[-1.0, +1.0]$, đủ 5 cột OHLCV và không có `NaN` ở Open/High/Low/Close, rồi gắn cột `_position`.
- Nạp lười `tempusonebt.Backtest(..., finalize_trades=True)` và chạy `BacktestingPyStrategy`:
  - `next()` chuyển `raw_target = _pos[-1]` sang hướng `target_dir ∈ {-1, 0, +1}` (ngưỡng `1e-9`). Nếu khác hướng hiện tại: gọi `self.position.close()` rồi phát `self.buy(**kwargs)` hoặc `self.sell(**kwargs)`.
  - `_order_kwargs()` nhân cỡ lệnh với `weight_scale = clip(|raw_target|, 1e-6, 1.0)` (hỗ trợ cả vị thế liên tục từ `06_execution` và vị thế rời rạc từ `HysteresisBuffer`):
    - `"auto"`: toàn bộ equity tích lũy nếu `scale >= 0.999999`, ngược lại `{"size": scale}`.
    - `"start_cash"` / `"_start_cash"`: ngân sách $\min(\text{initial\_cash}, \text{equity}) \cdot \text{scale} \cdot (1 - \text{commission\_rate})$, chia `Close[-1]` thành số nguyên đơn vị $\ge 1$.
    - Số `>= 1.0`: số hợp đồng cố định `max(1, round(num * scale))`.
    - Số trong `(0, 1)`: tỷ lệ equity hiện tại `num * scale`.
- Khi `n_trades == 0`, trả về `RealWorldMetrics` với các chỉ số tỷ lệ bằng `0.0` và `equity_final = equity_peak = Equity Final [$]`; các giá trị `NaN` từ `tempusonebt` được chuẩn hóa thành `0.0` qua `_num()`.
- Xuất tùy chọn: HTML (`bt.plot`), CSV lệnh (`trades.to_csv`) và PNG PnL tích lũy 300 DPI (`_save_returns_curve`, Matplotlib Agg headless).

### 4.6. Multi-Window Walk-Forward OOS (`src/quantautoml/backtest/walkforward.py`)

- `generate_walkforward_windows()` tạo `n_windows` ($\ge 2$) cửa sổ mở rộng tuần tự:
  - `init_end = int(n_rows * min_train_ratio)`, `rem = n_rows - init_end`.
  - Với $k \in \{0, \dots, n_{\text{windows}} - 1\}$:
    $$\text{oos\_start}_k = \text{init\_end} + \left\lfloor\frac{k \cdot \text{rem}}{n_{\text{windows}}}\right\rfloor, \quad \text{train\_end}_k = \text{oos\_start}_k - \text{horizon\_h}$$
  - Bắt buộc `oos_start - train_end == horizon_h` (Purging chính xác $h$ nến).
- `WalkForwardOOSRunner.run()`:
  - Kiểm tra timestamp toàn dataset tăng nghiêm ngặt (`np.diff(ts) > 0`) và `ts[train_end - 1] < ts[oos_start]` trên từng cửa sổ; vi phạm ném `DataLeakageError`.
  - Cắt `prefix_ds` (`[:train_end]`) và `oos_seg` (`[oos_start:oos_end]`), gọi callback `window_evaluator(spec, prefix_ds, oos_seg)` (trong `run_walkforward_pipeline()`, sử dụng `AdaptiveTimeSeriesSplitter.split_prefix(prefix_ds, oos_seg, horizon_h)` để phân bổ đủ `100%` `prefix_ds` cho `Train/(Cal-A/Cal-B)/Val` mà không lãng phí lát cắt `oos` thừa, bảo đảm khoảng cách `Val → OOS` chính xác bằng `horizon_h` nến), và tổng hợp thành `WalkForwardOOSReport` (`acceptance_rate`, `mean_rank_ic`, `std_rank_ic`, `mean_icir`, `mean_net_sharpe`, `min_net_sharpe`, `worst_mdd`, `positive_sharpe_ratio`).

### 4.7. Post-OOS Monte Carlo Robustness Suite (`src/quantautoml/backtest/monte_carlo.py`)

Chạy tự động (chỉ đọc trên chuỗi OOS đã căn chỉnh, thuần NumPy vector hóa, không chạm `predictor.py`/`order_engine.py`) khi `backtest.mc_enabled = True`, gồm 3 bài kiểm định bổ trợ:

1. **Circular Block Bootstrap (`run_block_bootstrap`)**:
   - Tái lấy mẫu theo khối vòng trên chuỗi lợi nhuận ngày OOS (hoặc chuỗi nến nếu $< 10$ ngày) để giữ nguyên tự tương quan và cụm biến động. Kích thước khối tự động `round(N^(1/3))` khi `mc_block_size = None`.
   - Xuất phân phối `sharpe_p05/p50/p95`, `mdd_p50/p95/p99`, `return_p05/p50/p95`, `prob_loss`, `prob_positive_sharpe`, và `prob_mdd_exceeds_gate`.
2. **Volatility-Adaptive Execution Perturbation (`run_execution_perturbation`)**:
   - Mô phỏng nhiễu khớp lệnh bất biến thang đo (`RULE-8`): trượt giá ngẫu nhiên LogNormal tỷ lệ theo biến động tức thời $\text{clip}(|r_t|/\text{median}(|r|), 0.25, 4.0)$, xác suất bỏ lỡ chuỗi lệnh (`mc_drop_trade_prob`) và trễ khớp 1 nến (`mc_delay_bar_prob`).
   - Xuất `net_sharpe_p05/p50/p95`, `mdd_p50/p95`, `survival_rate_sharpe_gate` (`%` vượt `min_net_sharpe`) và `survival_rate_positive`.
3. **Circular Block-Shift Permutation Null Test (`run_permutation_test`)**:
   - Dịch vòng ngẫu nhiên vị thế so với lợi nhuận thị trường (với vùng đệm `guard = max(20, 5% * N)`) bảo toàn nguyên phân bố nắm giữ và vòng quay, tính `p_value` thực nghiệm Phipson–Smyth và `z_score` so với phân phối null.

---

## 5. Data Contracts & Artifacts

### 5.1. Data Contracts (Pydantic Models & Dataclasses)

| Schema / Class | Module | Các trường chính |
| :--- | :--- | :--- |
| `OOSMetrics` | `backtest/evaluator.py` | `rank_ic`, `icir`, `gross_sharpe`, `net_sharpe`, `daily_net_sharpe`, `deflated_sharpe_ratio`, `max_drawdown`, `downside_ic`, `n_stress_bars`, `mean_turnover`, `n_bars`, `latency_ms`, `gates`, `accepted`, `failed_gates`, `classification_metrics`. |
| `ClassificationMetrics` / `ClassMetrics` | `metrics/classification.py` | `accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`, `log_loss`, `roc_auc`, `ece`, `classes`, `per_class` (`label`, `precision`, `recall`, `f1`, `support`), `confusion_matrix`. |
| `RealWorldMetrics` | `backtest/realworld_runner.py` | `n_trades`, `win_rate`, `profit_factor`, `avg_holding_bars`, `max_trade_loss_pct`, `equity_final`, `equity_peak`, `return_pct`, `buy_hold_return_pct`, `sharpe_ratio_bt`, `sortino_ratio`, `calmar_ratio`, `max_drawdown_pct`. |
| `ExecutionDiagnostic` / `SegmentDiagnostic` | `backtest/diagnostics.py` | Trạng thái (`ok`/`skipped`), toàn bộ chỉ số hiệu năng, `periods_per_year`, `n_overnight_gaps`, `quant_gates`, `quant_accepted` cho cả `close` và `next_open`. |
| `WalkForwardWindowSpec` / `WalkForwardWindowResult` / `WalkForwardOOSReport` | `backtest/walkforward.py` | Ranh giới cửa sổ (`window_id`, `train_end`, `oos_start`, `oos_end`), kết quả từng cửa sổ và thống kê tổng hợp. |
| `MonteCarloReport` / `BlockBootstrapResult` / `ExecutionPerturbationResult` / `PermutationTestResult` | `backtest/monte_carlo.py` | Phân phối Sharpe/MDD block bootstrap, tỷ lệ sống sót dưới nhiễu khớp lệnh thích nghi biến động, và `p_value`/`z_score` kiểm định hoán vị dịch vòng. |

### 5.2. Artifacts dưới `runs/<run>/` (ghi bởi `pipeline.py` & các runner)

| Đường dẫn Artifact | Nguồn sinh | Nội dung chính |
| :--- | :--- | :--- |
| `07_backtest/01_backtest_report.json` | `pipeline.py` / `OOSBacktestRunner` | Toàn bộ `OOSMetrics` kèm `periods_per_year`, `n_overnight_gaps`, `distribution_shift` (tóm tắt drift OOS không spam warning console) và snapshot `config`. |
| `07_backtest/02_realworld_report.json` | `pipeline.py` | JSON hóa `RealWorldMetrics` (chỉ tạo khi Tier 2 chạy thành công). |
| `07_backtest/backtest_report.html` | `RealWorldBacktestRunner` | Biểu đồ tương tác `tempusonebt` (mặc định khi `realworld.out_html` là `None`). |
| `07_backtest/trades.csv` | `RealWorldBacktestRunner` | Bảng chi tiết từng lệnh từ `stats["_trades"]`. |
| `07_backtest/returns_curve.png` | `RealWorldBacktestRunner` | Biểu đồ PnL tích lũy theo lệnh (PNG 300 DPI). |
| `07_backtest/03_regime_diagnostics.json` | `diagnose_run_dir()` (độc lập) | Chẩn đoán đa phân đoạn (`cal_a`, `cal_b`, `val`, `oos`) ở 2 chế độ `close` & `next_open`. |
| `07_backtest/04_monte_carlo_report.json` | `OOSBacktestRunner` / `stages/backtest.py` | Báo cáo Monte Carlo OOS (Block Bootstrap, Execution Perturbation, Permutation Null Test) khi `backtest.mc_enabled = True`. |
| `<out_path>.json` | `WalkForwardOOSRunner.run()` | JSON hóa `WalkForwardOOSReport` khi truyền `out_path`. |

---

## 6. Invariants, Hard Gates & Exceptions

### 6.1. Các Quy tắc Bất biến (Hard Gates)

| Quy tắc | Cách thực thi trong mã nguồn |
| :--- | :--- |
| **RULE-1 (Zero Look-Ahead Leakage)** | - `OOSBacktestRunner`: kiểm tra `np.intersect1d(oos.index, seg.index).size == 0` với mọi phân đoạn khác; không fit bất kỳ tham số nào.<br>- `HysteresisBuffer`: EMA và rolling percentile hoàn toàn nhân quả ($\le t$).<br>- `WalkForwardOOSRunner`: bắt buộc timestamp tăng nghiêm ngặt và purging đúng bằng `horizon_h` nến. |
| **Rank Metric Consistency** | Nghiệm thu bắt buộc dựa trên `rank_ic` (Spearman), `icir` (rolling IC) và `downside_ic` trên các nến stress. |
| **RULE-2 (Decoupled Inference Engine)** | `OOSBacktestRunner` nạp `predictor.py` độc lập từ bundle và bắt buộc đạt cổng độ trễ `latency_ms < latency_budget_ms` (mặc định `5.0 ms`). |
| **RULE-3 (Friction-Aware Acceptance)** | `FrictionCostModel` trừ chi phí 1 chiều trên cả 2 đầu vào/ra `|w_t - w_{t-1}| * (fee_bps + slippage_bps) / 1e4` (`= 2 * Turnover * one_way_cost`, đồng bộ Tier 2); kiểm soát vòng quay qua `HysteresisBuffer` (hoặc vị thế từ `06_execution`); Tier 2 chỉ chạy sau khi Tier 1 vượt qua toàn bộ 6 cổng. |

### 6.2. Các Ngoại lệ chuyên biệt (`src/quantautoml/common/exceptions.py`)

| Ngoại lệ | Điều kiện phát sinh |
| :--- | :--- |
| `DataLeakageError` | Giao chỉ số giữa `oos` và phân đoạn khác (`OOSBacktestRunner`); timestamp không tăng nghiêm ngặt hoặc vi phạm khoảng purging `horizon_h` (`WalkForwardOOSRunner`). |
| `BacktestError` | OOS thiếu nhãn `y`; độ dài `< rank_window + 2`; thiếu cột giá hoặc giá non-finite/`<= 0`; `positions_override` sai độ dài; `timestamps` không tăng; `ohlcv_df` thiếu `DatetimeIndex`/cột OHLCV/chứa NaN ở OHLC hoặc `positions` ngoài `[-1, 1]`; thiếu bundle/task metadata trong `diagnose_run_dir`. |
| `SchemaMismatchError` | Ma trận `oos.X` sai thứ tự/tên/số lượng cột so với `features_schema.json`. |
| `InvalidDataError` | Tham số `generate_walkforward_windows` không hợp lệ (`n_windows < 2`, `horizon_h < 1`, `min_train_ratio` ngoài `(0, 1)`, không đủ số dòng). |
| `ImportError` | Chạy Tier 2 (`RealWorldBacktestRunner` / `BacktestingPyStrategy`) khi chưa cài optional dependency `tempusonebt`. |

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### 7.1. Mã nguồn (Source Files)

| File | Vai trò chính |
| :--- | :--- |
| `src/quantautoml/common/config.py` | `BacktestConfig`, `RealWorldConfig`, `PipelineConfig`, `load_config()`. |
| `src/quantautoml/common/exceptions.py` | `BacktestError`, `DataLeakageError`, `InvalidDataError`, `SchemaMismatchError`. |
| `src/quantautoml/pipeline.py` | Điều phối Phase `07_backtest` (Tier 1 & Tier 2), nối `positions_override` từ Phase `06_execution`. |
| `src/quantautoml/metrics/classification.py` | `ClassMetrics`, `ClassificationMetrics`, `calc_classification_metrics()`. |
| `src/quantautoml/backtest/buffer.py` | `HysteresisBuffer` (EMA smoothing, rolling percentile, state machine với `min_hold_bars` & `eod_flat_time`). |
| `src/quantautoml/backtest/friction.py` | `FrictionCostModel` (`turnover()`, `net_returns()`). |
| `src/quantautoml/backtest/evaluator.py` | `OOSMetrics`, `evaluate_oos_performance()` (6 Acceptance Gates, Daily Sharpe, DSR, MDD, Downside IC). |
| `src/quantautoml/backtest/runner.py` | `OOSBacktestRunner`, `evaluate_segment_execution()`, đo độ trễ, kích hoạt Tier 2. |
| `src/quantautoml/backtest/diagnostics.py` | `ExecutionDiagnostic`, `SegmentDiagnostic`, `evaluate_bundle_segments()`, `diagnose_run_dir()`. |
| `src/quantautoml/backtest/monte_carlo.py` | `MonteCarloReport`, `run_block_bootstrap()`, `run_execution_perturbation()`, `run_permutation_test()`, `run_oos_monte_carlo()`. |
| `src/quantautoml/backtest/strategy.py` | `BacktestingPyStrategy` (adapter `tempusonebt` replay vị thế). |
| `src/quantautoml/backtest/realworld_runner.py` | `RealWorldMetrics`, `RealWorldBacktestRunner` (Tier 2 execution & HTML/CSV/PNG exports). |
| `src/quantautoml/backtest/walkforward.py` | `WalkForwardWindowSpec`, `WalkForwardWindowResult`, `WalkForwardOOSReport`, `generate_walkforward_windows()`, `WalkForwardOOSRunner`. |

### 7.2. Bộ kiểm thử (Test Suite)

| Loại | File kiểm thử | Phạm vi kiểm chứng |
| :--- | :--- | :--- |
| Unit | `tests/unit/test_backtest_config.py` | Xác thực `BacktestConfig` (`top_pct`/`exit_pct`, `eod_flat_time`, v.v.). |
| Unit | `tests/unit/test_buffer.py` | `HysteresisBuffer` (EMA, rolling percentile, state machine, `min_hold_bars`, `eod_flat_time`). |
| Unit | `tests/unit/test_friction.py` | `FrictionCostModel` (`turnover`, `net_returns`, edge cases). |
| Unit | `tests/unit/test_evaluator.py` | `evaluate_oos_performance()`, 6 gates, Downside IC, Daily Sharpe, DSR, MDD. |
| Unit | `tests/unit/test_metrics_classification.py` | `calc_classification_metrics()` cho nhị phân & đa lớp, ROC-AUC, ECE, confusion matrix. |
| Unit | `tests/unit/test_runner.py` | `OOSBacktestRunner`, căn chỉnh `close`/`next_open`, `RULE-1`, `positions_override`, latency. |
| Unit | `tests/unit/test_backtest_diagnostics.py` | `evaluate_bundle_segments()`, `diagnose_run_dir()`, `03_regime_diagnostics.json`. |
| Unit | `tests/unit/test_realworld_config.py` | Xác thực `RealWorldConfig` và tham số `size`. |
| Unit | `tests/unit/test_backtest_strategy.py` | `BacktestingPyStrategy` và các chế độ định cỡ lệnh. |
| Unit | `tests/unit/test_realworld_runner.py` | `RealWorldBacktestRunner`, chuẩn hóa OHLCV, `RealWorldMetrics`, xuất HTML/CSV/PNG. |
| Unit | `tests/unit/test_runner_tier2_integration.py` | Điều kiện kích hoạt Tier 2 từ `OOSBacktestRunner`. |
| Unit | `tests/unit/test_walkforward_oos.py` | `generate_walkforward_windows()`, `WalkForwardOOSRunner`, purging `horizon_h`. |
| Unit | `tests/unit/test_monte_carlo.py` | Schema `BacktestConfig.mc_*`, hợp đồng `MonteCarloReport`, tính tất định và edge cases. |
| Integration | `tests/integration/test_friction_backtest.py` | Tích hợp end-to-end Tier 1 Friction-Aware Backtest trên bundle thực. |
| Integration | `tests/integration/test_realworld_backtest.py` | Tích hợp end-to-end Tier 2 RealWorld Backtest qua `tempusonebt`. |

---

## 8. Bổ sung v1.1 (Prior-Power Classification Decoding)

- **Giải mã phân lớp OOS (`metrics/classification.py`, `backtest/runner.py`):** `calc_classification_metrics()` hỗ trợ tham số tùy chọn `class_multipliers` (đọc từ `ensemble_meta.json` của bundle) để đánh giá `accuracy`, `balanced_accuracy`, `macro_f1`, `per_class` và `confusion_matrix` nhất quán với `Predictor.predict_class()` trong production.
