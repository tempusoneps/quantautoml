# Danh Mục Báo Cáo & Artifacts Đầu Ra (`OUTPUTS`)

Khi chạy lệnh `uv run quantautoml run --config config.toml --out runs/default`, pipeline sẽ tạo ra các báo cáo JSON, tập dữ liệu phân đoạn `.npz` và gói mô hình `bundle/` trong thư mục đích. Dưới đây là ý nghĩa và cách đọc từng file:

---

## 1. Cấu Trúc Thư Mục Kết Quả (`runs/default/`)

```
runs/default/
├── 00_run_manifest.json                     # Danh mục trạng thái & artifacts của toàn bộ 7 giai đoạn
├── config.toml                              # Bản sao cấu hình chính xác đã dùng cho lần chạy
├── 01_data/
│   ├── 01_ingestion_report.json             # Báo cáo nạp dữ liệu, đồng bộ UTC, ép kiểu float32 & suy diễn fwd_ret_*
│   ├── 02_task.json                         # Loại bài toán (binary/multiclass/unsupervised), danh sách lớp & tên cột thô
│   ├── 03_split_report.json                 # Báo cáo chia tập dữ liệu (Static 5-way hoặc OOF) & số dòng Purging/Embargo
│   └── segments/
│       ├── train.npz                        # Dữ liệu phân đoạn Train (X, y, timestamps, index)
│       ├── cal_a.npz                        # Dữ liệu phân đoạn Cal-A (SLSQP Ensemble Optimization)
│       ├── cal_b.npz                        # Dữ liệu phân đoạn Cal-B (Temperature Calibration)
│       ├── val.npz                          # Dữ liệu phân đoạn Validation (kiểm tra sai số số học ONNX < 1e-4)
│       └── oos.npz                          # Dữ liệu phân đoạn Out-of-Sample (chỉ đọc bởi OOSBacktestRunner)
├── 02_features/
│   ├── 01_funnel_report.json                # Nhật ký chi tiết 14 bước phễu hai nhánh (f0_router -> f6_jmi): số cột vào/ra & lý do loại
│   └── 02_selected_features.json            # Danh sách selected_features, numeric_features & categorical_features
├── 03_models/
│   ├── 01_tournament_report.json            # Kết quả đấu loại 30 trials x N mô hình (bỏ qua nếu enabled_models chỉ có 1 mô hình)
│   ├── 02_decision_report.json              # Quyết định chọn Single Best Model hay Ensemble (Diversity, Marginal Gain, WF)
│   └── 03_tuning_report.json                # Kết quả tối ưu siêu tham số chuyên sâu bằng Optuna TPE + Hyperband
├── 04_ensemble/
│   ├── 01_ensemble_report.json              # Trọng số tối ưu SLSQP (Block Bootstrap + Shrinkage 1/K + OOB Hurdle 5%, ic_window_used)
│   ├── 02_calibration_report.json           # Tham số nhiệt độ T > 0, ECE guard, prior-power class multipliers & Rank Invariance
│   └── 03_cal_oos_predictions.npz           # Cache xác suất pre-refit trên Cal-A/Cal-B (chống refit leakage cho bước 06_execution)
├── 05_packaging/
│   └── bundle/                              # Gói mô hình ONNX độc lập sẵn sàng triển khai Production
│       ├── bundle_manifest.json             # Danh mục file trong bundle & sai số max_abs_diff thực tế trên tập Val
│       ├── ensemble_meta.json               # Trọng số mô hình, tham số nhiệt độ T, class_multipliers, ngưỡng drift_z_threshold
│       ├── features_schema.json             # Hợp đồng dữ liệu (input_features, model_features, train_mean, train_std)
│       ├── preprocessor.onnx                # Đồ thị ONNX tiền xử lý v1.9 (Opset 17: IsInf -> Gather -> Clip -> CatRemap)
│       ├── model_0.onnx                     # Mô hình GBDT ONNX (hoặc model_0_dir.onnx + model_0_regime.onnx khi bật factorized)
│       └── predictor.py                     # Engine suy luận độc lập thuần numpy + onnxruntime (predict, predict_proba, predict_class)
├── 06_execution/
│   ├── 01_policy_tournament.json            # Kết quả đấu loại policy Predict-to-Order trên Cal-A/Cal-B và đánh giá ổn định trên Val
│   ├── 02_policy_artifact.json              # Policy tốt nhất sau hurdle cùng tham số biên & risk/turnover config
│   ├── 03_oos_order_plan.npz                # Kế hoạch tỷ trọng vị thế OOS (target_weights, timestamps, index)
│   ├── 04_oos_execution_report.json         # Báo cáo hiệu năng execution trên Val & OOS (Gross/Net Sharpe, cost_drag, turnover, distribution_shift)
│   └── order_engine.py                      # Engine chuyển xác suất thành lệnh độc lập thuần numpy (RULE-2)
└── 07_backtest/
    ├── 01_backtest_report.json              # Báo cáo nghiệm thu mù OOS (Rank IC, ICIR, Gross/Net/Daily Sharpe, DSR, MDD, Gates, Classification, distribution_shift)
    ├── 02_realworld_report.json             # (Tùy chọn Tier 2) Báo cáo mô phỏng khớp lệnh Open[t+1] qua tempusonebt
    ├── 03_regime_diagnostics.json           # (Sinh bởi `quantautoml diagnose`) Chẩn đoán read-only đa segment (close vs next_open)
    ├── 04_monte_carlo_report.json           # (Tùy chọn `mc_enabled`) Kiểm định Monte Carlo OOS (Block Bootstrap, Perturbation, Permutation)
    ├── backtest_report.html                 # (Tùy chọn Tier 2) Biểu đồ nến HTML tương tác
    ├── returns_curve.png                    # (Tùy chọn Tier 2) Biểu đồ đường cong PnL lũy kế theo từng lệnh
    └── trades.csv                           # (Tùy chọn Tier 2) Nhật ký giao dịch chi tiết
```

---

## 2. File Nào Lưu Các Đặc Trưng Cuối Cùng Được Chọn?

Có **3 file** giúp bạn tra cứu và kiểm toán các đặc trưng (features) được chọn:

1. **`02_selected_features.json` (Tra cứu nhanh danh sách cuối cùng):**
   Lưu 3 mảng: `"selected_features"` (theo thứ tự đầu ra `transform()`), `"numeric_features"`, và `"categorical_features"` sau tầng chốt cuối `f6_jmi`.
   ```json
   {
     "selected_features": [
       "rvi",
       "close_vs_session_range",
       "vortex_diff",
       "kdjdk"
     ],
     "numeric_features": ["rvi", "close_vs_session_range", "vortex_diff"],
     "categorical_features": ["kdjdk"]
   }
   ```
2. **`bundle/features_schema.json` (Hợp đồng đầu vào & thống kê chuẩn hóa):**
   Lưu cả `input_features` (toàn bộ cột thô đầu vào), `model_features` (các cột sau `preprocessor.onnx`), cùng vector `train_mean` và `train_std` được tính thuần túy trên tập `Train` để kiểm tra cảnh báo trôi phân phối (`DistributionShiftWarning` khi $|z| > 3.0$).
3. **`01_funnel_report.json` (Giải thích vì sao từng đặc trưng được giữ hoặc bị loại):**
   Ghi lại đủ 14 bước theo thứ tự cố định (`f0_router` $\to$ `f1_num` $\to$ `f2_num` $\to$ `f3_num` $\to$ `f4_num_spearman` $\to$ `f4_num_dcor` $\to$ `f4_num_cluster` $\to$ `f1_cat` $\to$ `f2_cat` $\to$ `f3_cat` $\to$ `f4_cat_dedup` $\to$ `f5_cross_su` $\to$ `f5_regime_synergy` $\to$ `f6_jmi`). Với mỗi cột bị loại trong trường `"dropped"`, file ghi rõ lý do định lượng (ví dụ: `non-stationary: lag1_autocorr=0.99994 > 0.995 and temporal_drift=2.270 > 1.5`, `icir |0.154| <= icir_min 0.3`, `dcor=0.9850 > 0.85 with kept 'vortex_diff'`, hoặc `cluster 0: not in top 1/2 (...)`).

---

## 3. Cách Đọc Báo Cáo Nghiệm Thu `backtest_report.json`

File `backtest_report.json` tổng hợp toàn bộ chỉ số kiểm định mù trên tập `OOS` và kết quả kiểm tra **6 Hard Gates**:

| Trường trong `backtest_report.json` | Ý nghĩa định lượng | Điều kiện PASS Gate |
| :--- | :--- | :--- |
| `rank_ic` | Hệ số tương quan hạng Spearman giữa điểm dự báo và nhãn trên toàn tập OOS. | `> min_rank_ic` (`0.035`) |
| `icir` | Tỷ số $\text{Mean}(\text{Rolling IC}) / \text{Std}(\text{Rolling IC})$ với cửa sổ `ic_window` nến. | `> min_icir` (`0.40`) |
| `gross_sharpe` | Sharpe thường niên hóa trước khi trừ phí giao dịch và trượt giá. | *(Tham khảo đối chiếu)* |
| `net_sharpe` | Sharpe thường niên hóa **sau khi trừ phí sàn (`fee_bps`) + trượt giá (`slippage_bps`)**. | `> min_net_sharpe` (`1.20`) |
| `max_drawdown` | Mức sụt giảm vốn tối đa từ đỉnh (MDD) trên đường cong vốn ròng (`cumprod(1 + R_net)`). | `< max_mdd` (`0.18` tức 18%) |
| `downside_ic` | Rank IC tính riêng trên các cây nến thị trường sụt giảm mạnh nhất (`downside_quantile` 20% thấp nhất). | `>= min_downside_ic` (`0.0`) |
| `mean_turnover` | Vòng quay danh mục trung bình trên mỗi cây nến: $\frac{1}{2}|\text{pos}_t - \text{pos}_{t-1}|$. | *(Đo tần suất đảo lệnh)* |
| `latency_ms` | Độ trễ suy luận trung vị (median) cho 1 dòng dữ liệu qua `predictor.py`. | `< latency_budget_ms` (`5.0` ms) |
| `periods_per_year` | Số cây nến trung bình mỗi năm (suy tự động từ timestamps thực tế của tập OOS). | *(Dùng để thường niên hóa Sharpe)* |
| `n_overnight_gaps` | Số khoảng nghỉ qua đêm / cuối tuần (bước nhảy thời gian $> 3\times$ bước nến trung vị). | *(Kiểm tra tính liên tục chuỗi)* |
| `accepted` | `true` nếu và chỉ nếu **tất cả 6 gates** trong `"gates"` đều đạt `true`. | `failed_gates == []` |
