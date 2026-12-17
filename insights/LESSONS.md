# Sổ Tay Bài Học Thực Nghiệm (Quant Research Playbook)

> **Nguồn chân lý có cấu trúc:** [`insights/registry.jsonl`](./registry.jsonl) | **Giới hạn bảo trì:** Giữ tệp này ngắn gọn (`< 150` dòng), chỉ ghi kết luận có bằng chứng định lượng từ các lần chạy thực tế.
> **Quy tắc bất biến:** Không đề xuất thêm/xóa/thay đổi `eod_flat_time`, `signal_ema_span`, `min_hold_bars`.

---

## 1. Đã Chứng Minh Hiệu Quả (Proven Wins)

- **[L-01] Cân bằng lại quota feature sang nhóm định hướng & siết đa cộng tuyến nhẹ (`dec14_01 → dec15_01`):**
  - *Thay đổi:* `dcor_threshold: 0.92 → 0.85`, `cluster_distance: 0.18 → 0.30`, `max_features: 30 → 35`, `regime_max_features: 20 → 10`, `regime_f3_top_k: None → 60`.
  - *Kết quả:* `OOS Rank IC` tăng `0.0716 → 0.1171` (`+63.6%`), `OOS ICIR` tăng `0.2869 → 0.8322` (`+190%`, từ FAIL → PASS), `Tier 1 Net Sharpe` tăng `0.703 → 1.445`, `Exec next_open Val/OOS Net Sharpe` tăng `0.191/1.032 → 1.005/1.174`.
  - *Đánh đổi cần nhớ:* Cắt `regime_max_features` xuống `10` làm tụt `OOS ROC-AUC` (`0.703 → 0.642`), `Macro-F1` (`0.283 → 0.225`) và kéo `Recall` của hai lớp biên `0`/`4` về `0%` (xem L-04 & H-02).

- **[L-02] Vùng xác suất cực trị (Top 10–30% `|score|`) có độ chính xác chiều vượt trội (`dec15_01`):**
  - *Bằng chứng OOS:* Binary directional accuracy trên toàn mẫu khác trung tính chỉ `54.9%`, nhưng nhảy lên `63.3%–64.2%` ở Top 20–30% `|score|` và `65.3%` ở Top 10%.
  - *Hàm ý:* Tối ưu hóa chọn lọc điểm vào ở tầng Execution (`enter_pct_grid`, `cost_multiplier_grid`, `min_confidence`) mang lại tỷ lệ tín hiệu/phí tốt hơn đánh dày toàn mẫu.

- **[L-03] Lịch sử dài từ `2018-08` + `f2b_stationarity` + `horizon_h = 52` là nền tảng ổn định OOS (`nov24_02 → nov29_02`, `dec08_02`, `dec11_02`):**
  - *Bằng chứng:* Bổ sung `f2b_stationarity` loại `prev_day_close` kéo OOS Rank IC từ `0.0200` (`nov24_01`) lên `0.0579` (`nov24_02`). Giữ toàn bộ lịch sử từ `2018-08` với `horizon_h = 52` giúp `nov29_02` mở khóa ensemble `xgboost+catboost` (`Tier 1 Net Sharpe = 2.28`, `Tier 2 Sharpe = 1.26`, `MDD = 3.18%`) và `dec08_02` đạt `Exec next_open Sharpe = 2.19`, `OOS ICIR = 1.036`.

- **[L-04] Giảm vòng quay bằng `gbdt_mix` + `continuous_vol_target` cải thiện vượt trội hiệu quả sau phí Tier 2 (`dec11_02`):**
  - *Bằng chứng:* Trên cửa sổ OOS `2025-12-19`, `dec11_02` (`gbdt_mix` 53 features + `xgboost` + `continuous_vol_target`) hạ `Mean Turnover` xuống `0.38%/nến` (hao hụt ma sát chỉ `0.33` Sharpe), đạt `Exec next_open Sharpe = 1.97` và dẫn đầu toàn bộ lịch sử về Tier 2 (`Sharpe = 1.47`, `Sortino = 3.11`, `PF = 1.61`), dù cần lưu ý lệch `95.4%` lệnh Short (`62/65`).

- **[L-05] Loại `neutral_cross` + ONNX `Clip` winsorization + chặt `ECE guard` (`min_temperature = 0.85`, `refit = false`, `60/10/10/10/10`) cải thiện vượt trội CV stability, OOS ECE & Execution (`dec15_01` A/B & `dec16_01`):**
  - *Bằng chứng 1 (Execution A/B trên đúng bundle `dec15_01`):* Bỏ `neutral_cross` (từng sụp `Val → OOS` ở 6/7 runs và lỗ chiều Long ở 3/3 runs), chỉ giữ `["cost_aware_deadzone", "risk_adjusted_ev", "continuous_vol_target"]` kéo `Exec next_open OOS Net Sharpe` từ `1.174 → 1.800` (`+53.3%`), giảm `MDD` từ `4.80% → 1.33%`, giảm `Mean Turnover` từ `1.89% → 0.85%`.
  - *Bằng chứng 2 (`dec16_01` vs `dec15_01`):* Train-fitted ONNX `Clip` `[0.5%, 99.5%]` + `max_block_std_ratio = 3.5` + `max_nan_ratio = 0.45` nâng Walk-Forward CV IC Sharpe của cả 3 họ lên kỷ lục (`catboost: 0.439 → 0.687`, `lightgbm: 0.405 → 0.649`, `xgboost: 0.414 → 0.603`, `0` fold âm); đồng thời `OOS ECE` hạ từ `0.0550 → 0.0300` và `Recall` lớp biên `4` nhảy từ `0% → 17.5%` (`prior_power_beta = 0.85` trên `Cal-A + Cal-B`).

- **[L-06] Kiến trúc `dual_gbdt` + Optuna Regime `-LogLoss` đột phá kỷ lục OOS Classification (`dec17_02` vs `dec16_01`/`dec16_02`):**
  - *Bằng chứng trên cùng cửa sổ `→ 2026-06-26`:* Tách riêng nhánh Regime (bỏ F3, tối ưu `-LogLoss` trên `q_obs`) giữ được `time_int` (`16.8%` Reg) và `apz` (`13.4%` Reg), đưa **`OOS ROC-AUC` lên `0.7081` (#1 lịch sử)**, **`OOS LogLoss` xuống `1.3176` (#1 lịch sử)**, **`OOS Accuracy` nhảy `+7.2` điểm % (`34.74% → 41.95%`)**, `OOS Rank IC` tăng `0.0812 → 0.1079`, `OOS ECE = 0.0261`.
  - *Bài học đi kèm (tại sao Net Sharpe sụp còn `0.33`):* Để `dual_direction_use_f3 = false` mà không chặn feature lịch/thanh khoản drift đã đẩy **~40% splits đầu Direction** vào `prev_day_volume` (`9.5%`, `DRIFT`), `day_of_month` (`9.2%`, `FLIP`), `kyles_lambda`, `std_macro`, `amihud*`, `opening_gap_pct` → overfit `Train CV IC Sharpe = 1.06 → Cal-A 0.17 → OOS Net Sharpe 0.33`. Bắt buộc bật `dual_direction_use_f3 = true` và `exclude_patterns` nhóm lịch (`day_of_month`, `day_of_week`, `month`) + thanh khoản drift thô!

- **[L-07] `dual_gbdt` + `dual_direction_use_f3 = true` + chặn biến lịch/drift + bỏ `risk_adjusted_ev` + `session_scaling = false` phá vỡ đánh đổi Accuracy vs Net Sharpe (`dec17_03 → dec17_04`):**
  - *Thay đổi:* Từ `dec17_03` sang `dec17_04`: bỏ `risk_adjusted_ev`, tắt `execution.session_scaling = false`, nới `rebalance_delta_grid = [0.40, 0.55, 0.70]`, loại `prev_day_close_vs_ema20_pct` & `mac_v5`.
  - *Kết quả:* Đạt **✅ 6/6 Hard Gates chuẩn `next_open`** (`lightgbm` gọn `Reg depth=3 | Dir depth=4`), kéo `Exec next_open OOS Net Sharpe` từ **`-1.90 → +1.59`** (`+13.02%`, `MDD = 5.08%`, `DSR = 0.9262`), đồng thời giữ đỉnh **`OOS Accuracy = 42.92%`**, **`Balanced Acc = 29.23%`**, **`LogLoss = 1.3177`**, **`OOS ECE = 0.0253`** (`1/38` drift, `31/38` giữ dấu IC) và đưa **Tier 2 (`size = auto`) lên `+6.84%`, `Sharpe = 0.79`, `Sortino = 1.75`, `Calmar = 1.56`, `PF = 1.15`, max loss `-1.46%`**.
  - *Điểm cần tối ưu tiếp:* Cắt vòng quay (`287` lệnh, phí `1,029` > lãi `684`) bằng `cost_multiplier_grid = [3.0, 4.0, 5.0]` + `edge_center_window = 500` để chữa lỗ chiều Long (`-370.83`), và chặn tiếp họ `prev_day_ema20*` (lập tức thế chỗ `18.9%` Dir splits).

---

## 2. Ngõ Cụt & Vết Xe Đổ (Dead Ends — Không Lặp Lại Nếu Không Có Giả Thuyết Mới)

- **[D-01] Chấm Tier 1 bằng `execution_price = "close"` gây ảo giác Sharpe (`dec15_01`):**
  - *Bằng chứng:* Cùng mô hình và cùng `201` lệnh OOS, Tier 1 (`close`) báo `Net Sharpe = 1.445` (PASS gate `> 1.20`), nhưng tầng Execution (`next_open`) chỉ đạt `1.174` (mất `~0.27` Sharpe do trễ `Close[t] → Open[t+1]`).
  - *Hành động tránh lặp:* Luôn lấy `Exec next_open Net Sharpe` (hoặc đặt `backtest.execution_price = "next_open"`) làm thước đo nghiệm thu chính, không ra quyết định tối ưu chỉ dựa trên Tier 1 `close`.

- **[D-02] Dồn quá lớn quota cho Regime features làm nghẹt tín hiệu định hướng (`dec14_01`):**
  - *Bằng chứng:* `regime_max_features = 20` trên `max_features = 30` (chỉ còn `10` slot định hướng) + `dcor_threshold = 0.92` khiến `ICIR = 0.2869` và `Net Sharpe = 0.703` trượt thẳng 2 Hard Gates.

- **[D-03] Dùng feature volume/flow thô không chuẩn hóa rolling & outlier chưa winsorize (`dec15_01`, `dec16_02`, `dec17_01`):**
  - *Bằng chứng:* `taker_by_ratio_per_trade` chiếm `13.7%` splits của `model_0_regime.onnx` (`dec15_01`) / `9.6%` đầu Reg (`dec16_02`) nhưng drift nặng (`Z_shift = -0.59`, `SD_ratio = 0.32`); `wad` (`max = 5e7`), `zlmacd` (`max = 2e8`), `vwap_bbw_efficiency` (`SD_ratio = 0.07`), `chla_fancy` (`13.2%` outlier, `0%` splits) làm méo chuẩn hóa Train. Cùng 100% config `funnel_stat` (`afe55e361012`, không winsorize + `cal_b` 5% + `refit=true`), `dec16_02` (`→ 2026-06-26`) đạt 6/6 gates (`Exec next_open = 1.88`, `OOS ECE = 0.0209`) nhưng `dec17_01` (`→ 2026-10-15`) sụp trượt 4/6 gates (`OOS Rank IC = 0.0336`, `OOS ECE = 0.0826`) — chứng tỏ cấu hình không chặn drift/outlier rất mong manh khi trượt cửa sổ thời gian.

- **[D-04] `complexity_penalty = 0.15` + `refit_on_train_cal = true` gây underfit lớp đuôi & trôi ECE (`dec15_01`):**
  - *Bằng chứng:* Optuna cắt tỉa `32/50` trials và ép `catboost` xuống `n_estimators = 50, depth = 4, l2_leaf_reg = 12.05` → `q_reg(z=2)` tối đa chỉ `0.365` (`Recall` lớp `0`/`4` = `0%`). Đồng thời `T = 0.7085` fit trước refit không còn khớp sau refit (`Cal-B ECE = 0.0156` → `OOS ECE = 0.0550`).

- **[D-05] Đánh giá Tier 2 với `realworld.size = 1` cố định làm méo so sánh Buy & Hold (`dec12_01`, `dec15_01`):**
  - *Bằng chứng:* `size = 1` trên `cash = 10,000` giữ đòn bẩy thực rất nhỏ (`dec15_01`: lãi `+0.73%` vs B&H `+8.15%`, phí gấp `2.7×` lãi ròng; `dec12_01`: dù `Exec next_open = 1.97`, Tier 2 chỉ lãi `+1.91%`, `Sharpe = 0.86`, phí gấp `1.74×` lãi ròng).

- **[D-06] Cắt bỏ dữ liệu trước `2020-01-01` (`date_from = 2020-01-01`) làm sụp đổ tổng quát hóa OOS (`nov24_01`, `nov27_03`, `nov27_04`, `nov29_01`):**
  - *Bằng chứng:* Cả 4/4 lần chạy cắt lịch sử từ `2020-01-01` đều trượt 3–4 Hard Gates (`OOS Rank IC = 0.020–0.048`, `ICIR = 0.17–0.27`, `Net Sharpe = -1.69 → 1.01`). Luôn giữ lịch sử đầy đủ từ `2018-08`.

- **[D-07] Chia `static_ratios = [75, 5, 5, 5, 10]` làm thu nhỏ `cal_a`/`cal_b`/`val` (~4,900 dòng) gây overfit Execution & vỡ Calibration (`nov29_04`, `nov29_05`):**
  - *Bằng chứng:* `nov29_04` gãy SLSQP (`hurdle -57.23%`) và sụp `Exec Val → OOS Sharpe` từ `4.17 → 0.25`; `nov29_05` trượt `Net Sharpe` (`1.19`) và `OOS ECE` xấu lên `0.0796`. Giữ tỷ lệ `65/10/5/10/10` hoặc rộng hơn cho `cal`/`val`.

- **[D-08] Tăng dung lượng cây quá sâu / thêm đặc trưng nhiễu `prev_30m_*` đẩy vòng quay vọt lên `4.67%/nến` (`dec08_01`, `dec15_02`):**
  - *Bằng chứng:* `dec08_01` (`catboost depth=7`) có `Gross Sharpe = 2.87` nhưng ma sát xóa `1.70` Sharpe (trượt `Net Sharpe = 1.16`) và `OOS ECE = 0.0883`. `dec15_02` nới `dcor = 0.92` + `261k` raw NaN làm sập CV IC Sharpe còn `0.2885`.

- **[D-09] `neutral_cross` overfit `Val` có hệ thống & `cost_multiplier >= 3.0` làm nghẹt lệnh khi `n_estimators × lr` quá nhỏ (`dec16_01`):**
  - *Bằng chứng:* `neutral_cross` sụp `Val → OOS` ở 6/7 runs (`4.17 → 0.25`, `3.66 → 0.20`) và là nguyên nhân gây lỗ chiều Long ở `nov29_03`, `dec15_01`, `dec15_02`. Ngược lại ở `dec16_01`, `catboost` (`n_estimators=50, lr=0.0101`) tạo xác suất hiệu chuẩn rất mịn (`OOS ECE=0.030`) nhưng biên độ `edge_bps` thấp nên `cost_multiplier_grid = [3.0, 4.5, 6.0]` làm `cost_aware_deadzone` chỉ còn `9` lệnh OOS (`active_ratio = 1.5%`, `Net Sharpe = 0.41`). Luôn bao gồm mức `1.0–2.0` trong `cost_multiplier_grid` (hoặc đặt sàn `n_estimators >= 80` / dùng `edge_center_window`).

- **[D-10] Xung đột cấu trúc `time_int` (Regime Head) × `ExpectedReturnEdge` session-scaling × `risk_adjusted_ev` (`dec17_03`):**
  - *Bằng chứng:* `dec17_03` (`dual_gbdt` + `dual_direction_use_f3 = true` + loại 17 cột lịch/drift) đạt chất lượng mô hình & phân loại tốt nhất lịch sử trên cửa sổ `→ 2026-06-26` (**`0/34` drift**, **`30/34` giữ dấu IC**, **`OOS Accuracy = 42.83%`**, **`OOS LogLoss = 1.3118` #1 lịch sử**, **`OOS ICIR = 0.7645`**, **`IC(r21_oo) = +0.0701`**), nhưng **`risk_adjusted_ev` lại sụp `Val +1.39 → OOS -1.90` (`Gross -1.07`)**! Nguyên nhân đo được theo từng giờ: `time_int` (`19.5%` Reg splits) + `session_scaling` phóng đại `|edge|` đầu phiên sáng (`09:00–10:55`, nơi `IC(r5_oo) = -0.0666`) khiến policy dồn `62.5%` thời gian vào lệnh ở giờ sáng (lỗ `-6.26%` gross) và **bóp nghẹt hoàn toàn giờ `14:00` (`active = 0.8%`)** nơi `IC(r5_oo) = +0.1220`! Trên cùng model `dec17_03`, `continuous_vol_target` (`reb=0.5`) đạt **`OOS Gross Sharpe = +1.50 → +2.18`** (`Net +0.30`).
  - *Hành động tránh lặp:* Bỏ `risk_adjusted_ev` (hoặc không dùng `z_enter/z_exit` quá sát làm `avg_hold ~ 12` nến khi alpha tập trung ở `h = 21`); tránh **double-penalization cuối phiên** (`time_int` trong model + `session_scaling` trong Execution); loại `prev_day_close_vs_ema20_pct` (`18.9%` Dir splits, `OOS IC = -0.0150`) khỏi đầu Direction.

---

## 3. Giả Thuyết Đang Mở (Open Hypotheses Backlog)

Xếp theo thứ tự ưu tiên (mỗi lần chạy chỉ thay đổi **1 nhóm biến độc lập** và kiểm tra trùng bằng `--check-config`):

1. **[H-01 | Ưu tiên cao — Config-only] Đồng bộ `next_open` + nới dung lượng mô hình + kiểm chứng refit:**
   - *Biến đổi từ `dec15_01`:* `backtest.execution_price = "next_open"`, `models.complexity_penalty = 0.06`, `models.refit_on_train_cal = false`.
   - *Kỳ vọng:* Gỡ underfit ở hai lớp biên (`Macro-F1 > 0.28`), giữ `OOS ECE < 0.035`, và nâng `Exec next_open Net Sharpe > 1.30`.
2. **[H-02 | Ưu tiên cao — Feature quota & redundancy] Tìm điểm cân bằng giữa `dec14_01` và `dec15_01`:**
   - *Biến đổi:* `features.dcor_threshold = 0.75`, `features.max_temporal_drift = 1.0`, `features.regime_max_features = 14`, `features.max_features = 25–30`.
   - *Kỳ vọng:* Loại ~10 oscillator tương quan `0.80–0.86` và cứu lại `Recall` hai lớp biên mà vẫn giữ `OOS Rank IC > 0.11`.
3. **[H-03 | Ưu tiên trung — Execution & Friction Drag] Siết chọn lọc lệnh vượt phí `5 bps`:**
   - *Biến đổi:* `execution.enter_pct_grid = [0.08, 0.10, 0.12]`, `execution.cost_multiplier_grid = [3.0, 4.5, 6.0]`, `execution.min_confidence > 0`, thử `realworld.size = "auto"`.
   - *Kỳ vọng:* Giảm friction drag (`gross - net Sharpe < 0.50`), nâng Tier 2 `Profit Factor > 1.20` và khắc phục lỗ chiều Long.
4. **[H-04 | Ưu tiên trung — Data/Label] Sửa feature drift & đối chứng nhãn 3 lớp vs 5 lớp (`tb5_label`):**
   - *Biến đổi:* Rolling-rank/z-score cho `taker_by_ratio_per_trade`, `prev_30m_volume`, `chla_fancy`; winsorize `wad`, `zlmacd`, `vwap_bbw_efficiency`; chạy A/B nhãn 3 lớp (`-1/0/+1`) để tận dụng `Regime IC(Neutral vs Move) = 0.2254`.

---

## 4. Nhắc Nhở Kiểm Soát Đa Kiểm Định (OOS Snooping Guard)

- Tổng số runs đã ghi nhận trong `insights/registry.jsonl`: **`30`** (`dec17_04` vừa bổ sung), phân bổ theo cửa sổ OOS:
  - `2025-12-19 -> 2026-10-15`: **`12` runs** (`nov29_02` → `dec15_02`, `dec17_01`) — đã tiệm cận ngưỡng cảnh báo `15–20` runs!
  - `2025-09-15 -> 2026-06-26`: **`7` runs** (`dec14_01`, `dec15_01`, `dec16_01`, `dec16_02`, `dec17_02`, `dec17_03`, `dec17_04`).
  - `2025-12-18 -> 2026-10-15`: **`4` runs** (`nov24_05` → `nov27_02`).
  - `2026-02-06/09 -> 2026-10-15`: **`4` runs** (`nov24_01`, `nov27_03`, `nov27_04`, `nov29_01`).
  - `2025-08-14 -> 2026-10-15`: **`3` runs** (`nov24_02` → `nov24_04`).
- Khi bất kỳ cửa sổ OOS nào vượt `15–20` runs, cần xác thực lại bằng Walk-Forward OOS đa cửa sổ (`backtest/walkforward.py`) hoặc một khung thời gian OOS mới chưa từng chạm tới.
