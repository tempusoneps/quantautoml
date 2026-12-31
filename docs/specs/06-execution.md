# Đặc tả Kỹ thuật: Tầng Predict-to-Order Execution Engine (Phase 06)

Tài liệu này mô tả đặc tả kỹ thuật chi tiết, bám sát 100% mã nguồn hiện tại cho package `src/quantautoml/execution/` (Phase `06_execution` trong `pipeline.py` và runner độc lập `run_execution_on_run_dir`).

> Đối với tầng nghiệm thu OOS (Tier 1 & Tier 2 Backtest tiêu thụ `target_weights` từ tầng này), xem [`07-backtest.md`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/docs/specs/07-backtest.md).

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

Tầng **Predict-to-Order Execution (`src/quantautoml/execution/`)** chịu trách nhiệm chuyển đổi xác suất đã hiệu chuẩn (`proba [N, C]`) và điểm xếp hạng liên tục (`scores [N]`) từ frozen ONNX bundle thành kế hoạch vị thế mục tiêu (`target_weights [N] ∈ [-1.0, +1.0]`) có nhận thức chi phí ma sát và rủi ro biến động:

1. **Độc lập hoàn toàn với huấn luyện mô hình**: Có thể chạy tự động trong `run_pipeline()` (Phase `06_execution`, khi `cfg.execution.enabled == True`) hoặc chạy độc lập trên bất kỳ thư mục run nào đã hoàn thành bằng `run_execution_on_run_dir()`.
2. **Kiến trúc Stage Pipeline dạng module (`ExecutionPipeline` & `BaseExecutionStage`) với Batch == Streaming Parity**: Chuỗi stage nhân quả lắp ghép được (đối xứng với `FeatureFunnel`), gồm 7 built-in stage (`EdgeEVStage`, `EdgeCenterStage`, `PolicyStage`, `VolatilityTargetStage`, `EntropyGateStage`, `SessionFlatStage`, `NoTradeBandStage`) đăng ký trong `EXECUTION_STAGE_REGISTRY` và hỗ trợ preset `"standard"` / `"pure_proba"`. `ComposedOrderEngine` ủy quyền `generate_batch()` trực tiếp cho `self.pipeline: ExecutionPipeline`, đảm bảo kết quả batch, streaming và `order_engine.py` trùng khớp trong ngưỡng `< 1e-12`.
3. **Chống rò rỉ OOS (`RULE-1`) & Kiểm soát độ phức tạp**:
   - Ước lượng lợi nhuận kỳ vọng theo lớp (`ExpectedReturnEdge`) trên `train.npz` (fallback `cal_a.npz`) và tùy chọn trừ Cal-prior bias (`edge_cal_center`) chỉ tính trên `cal_contexts`.
   - `ExecutionPipeline.fit()` chặn cứng mọi segment tên `val`/`validation`/`oos`/`test` (kể cả hậu tố `_`/`-` như `val_0`, `oos_fold1`, `test-fold`) và kiểm tra chồng lấn timestamp từng cặp giữa các `cal_segments` bằng `DataLeakageError`.
   - Tìm kiếm lưới siêu tham số ứng viên trên `cal_a`/`cal_b`, chọn ứng viên tổng quát tốt nhất trên `val.npz` có áp dụng cổng *Earn Its Place*.
   - Tập `oos.npz` bị cấm tuyệt đối trong giai đoạn fit/chọn, chỉ được chạy suy luận đúng một lần duy nhất sau khi `PolicyArtifact` đã đóng băng.
4. **Xuất engine suy luận độc lập (`RULE-2`)**: Đóng gói `02_policy_artifact.json` (kèm `edge_bias_bps`, `pipeline_preset`, `stages`) cùng script `order_engine.py` (chỉ dùng Python stdlib + `numpy`, không import `quantautoml`, tương thích ngược 100% với artifact cũ).

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    Bundle["05_packaging/bundle/\n(predictor.py, features_schema.json, ensemble_meta.json)"]
    Segs["01_data/segments/\n(train, cal_a, cal_b, val, oos .npz)"]

    subgraph FitSelect["Huấn luyện & Đấu loại Policy (Zero-OOS-Leakage)"]
        S1["ExpectedReturnEdge.fit()\ntrên train.npz (fallback cal_a.npz)\n+ tùy chọn Cal-prior edge_bias_bps"]
        S2["PolicySelector._build_candidates()\nrisk_adjusted_ev / cost_aware_deadzone /\nneutral_cross / continuous_vol_target"]
        S3["Đánh giá trên cal_a, cal_b\nTính cal_score (NetSharpe - MDD/Trade/Complexity Penalty)"]
        S4["Chọn top-2 mỗi họ theo cal_score -> Đánh giá trên val\nÁp dụng stability-aware score & Hurdle vs baseline"]
        S1 --> S2 --> S3 --> S4
    end

    subgraph EnginePipe["ExecutionPipeline / ComposedOrderEngine (BaseExecutionStage nhân quả)"]
        E1["EdgeEVStage (edge)\n-> edge_bps, std_bps, confidence, tau_rem"]
        E2["EdgeCenterStage (signal, tùy chọn)\n-> trừ edge_bias_bps & rolling mean"]
        E3["PolicyStage (policy)\n-> state.weight"]
        E4["Risk Stages: VolatilityTargetStage (tắt ở pure_proba)\n-> EntropyGateStage -> SessionFlatStage"]
        E5["NoTradeBandStage (turnover)\n-> state.weight cuối (tôn trọng forced_flat)"]
        E1 --> E2 --> E3 --> E4 --> E5
    end

    subgraph ExportOOS["Đóng gói & Suy luận mù OOS"]
        X1["export_order_engine()\n02_policy_artifact.json + order_engine.py (RULE-2)"]
        X2["build_engine_from_artifact().generate_batch(oos_ctx)\n-> 03_oos_order_plan.npz"]
        X3["01_policy_tournament.json\n04_oos_execution_report.json"]
        X1 --> X2 --> X3
    end

    Bundle --> S3
    Segs --> S1
    Segs --> S3
    S4 --> X1
    S2 -.->|"dùng"| EnginePipe
    X2 -.->|"target_weights -> positions_override"| BT["Phase 07 Backtest\n(xem 07-backtest.md)"]
```

---

## 3. Cấu hình (Configuration Contract)

Cấu hình `[execution]` được định nghĩa bởi `ExecutionConfig` (`frozen=True, extra="forbid"`) trong `src/quantautoml/common/config.py`. Ngoài ra, `run_execution_on_run_dir()` cũng đọc `fee_bps`, `slippage_bps`, `price_col`, `open_col` và `eod_flat_time` (truyền làm `session_flat_time`) từ mục `[backtest]` của `run_dir/config.toml`.

### Bảng cấu hình `[execution]` (`ExecutionConfig`)

| Tham số | Kiểu dữ liệu | Mặc định | Ràng buộc / Validation | Ý nghĩa |
| :--- | :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `True` | — | Bật/tắt Phase `06_execution` trong `run_pipeline()`. |
| `mode` | `Literal["select", "fixed"]` | `"select"` | `"select"` hoặc `"fixed"` | Chế độ vận hành tầng execution. |
| `module` | `Literal["meta_label", "boosted_tree_kelly", "nsga2"]` | `"meta_label"` | Chọn 1 trong 3 module | Công tắc chọn module Execution: `"meta_label"` (Module 1 mặc định: Grid Search + `MetaLabelGateStage`), `"boosted_tree_kelly"` (Module 2: Grid Search + `BoostedTreeKellyStage` depth≤3 + Fractional Kelly), hoặc `"nsga2"` (Module 3: `NSGA2PolicyOptimizer` đa mục tiêu Pareto tối ưu Sharpe, Win Rate, Net Return, `-(MDD+Drag)`). |
| `candidates` | `list[str]` | `["risk_adjusted_ev", "cost_aware_deadzone", "neutral_cross", "continuous_vol_target"]` | Không rỗng; chỉ cho phép 4 tên policy hợp lệ | Danh sách họ policy tham gia đấu loại trong `PolicySelector`. |
| `edge_horizon` | `int` | `21` | `>= 1` | Kỳ hạn $h$ nến dùng trong `ExpectedReturnEdge.fit()`. |
| `execution_price` | `Literal["close", "next_open"]` | `"next_open"` | `"close"` hoặc `"next_open"` | Giả định giá khớp lệnh khi đánh giá ứng viên và báo cáo OOS execution. |
| `cost_multiplier_grid` | `list[float]` | `[1.5, 2.5, 3.5]` | Không rỗng, hữu hạn, `> 0.0` | Lưới `cost_multiplier` cho `cost_aware_deadzone` và hệ số quy đổi `edge_scale_bps` cho `continuous_vol_target`. |
| `exit_multiplier_grid` | `list[float]` | `[0.0]` | Không rỗng, hữu hạn, trong `[-20.0, 20.0]` | Lưới `exit_multiplier` cho `cost_aware_deadzone` (chỉ sinh cặp `-mult <= exit_m <= mult`; giá trị âm bật reversal hysteresis giữ vị thế qua vùng `0`). |
| `deadzone_bps_grid` | `list[float]` | `[0.0]` | Không rỗng, hữu hạn, `>= 0.0` | Lưới `deadzone_bps` cho `continuous_vol_target`. |
| `rebalance_delta_grid` | `list[float]` | `[0.20, 0.35, 0.50]` | Không rỗng, hữu hạn, trong `[0.0, 2.0]` | Lưới `delta` của `NoTradeBandController` cho `continuous_vol_target` và `risk_adjusted_ev`. |
| `enter_pct_grid` | `list[float]` | `[0.10, 0.15, 0.20]` | Không rỗng, từng phần tử trong `(0.0, 0.5)` | Lưới ngưỡng phân vị vào lệnh cho `neutral_cross`. |
| `exit_pct_grid` | `list[float]` | `[0.30, 0.40, 0.50, 0.55]` | Không rỗng, từng phần tử trong `(0.0, 0.85]` | Lưới ngưỡng phân vị thoát lệnh cho `neutral_cross` (chỉ sinh cặp `exit_pct >= enter_pct`). |
| `ev_z_enter_grid` | `list[float]` | `[0.03, 0.06, 0.10, 0.15]` | Không rỗng, hữu hạn, `> 0.0` | Lưới ngưỡng `z_enter` cho `risk_adjusted_ev`. |
| `ev_z_exit_grid` | `list[float]` | `[0.0, 0.02, 0.05]` | Không rỗng, hữu hạn, `>= 0.0` | Lưới ngưỡng `z_exit` cho `risk_adjusted_ev` (chỉ sinh cặp `z_exit < z_enter`). |
| `rank_window` | `int` | `500` | `>= 20` | Độ dài cửa sổ trượt phân vị nhân quả cho `NeutralCrossHysteresisPolicy`. |
| `session_bar_minutes` | `int` | `5` | `>= 1` | Thời lượng mỗi nến (phút) dùng tính `tau_rem` trong phiên. |
| `session_scaling` | `bool` | `True` | `bool` | Bật/tắt hệ số khuếch tán cuối phiên `tau_rem` (đặt `False` để tránh nén 2 lần khi Regime Head đã có `time_int`; vẫn giữ nguyên ép đóng lệnh tại `session_flat_time`). |
| `vol_target_annual` | `float \| None` | `0.15` | `> 0.0` hoặc `None` | Mục tiêu biến động năm hóa cho `VolatilityTargetOverlay` (`None` = tắt overlay; bị bỏ qua khi `pipeline_preset="pure_proba"`). |
| `vol_lookback` | `int` | `42` | `>= 5` | Số nến tính độ lệch chuẩn trượt nhân quả của lợi nhuận close-to-close (đồng thời sinh `last_past_ret_z` chuẩn hóa thang đo). |
| `vol_lock_on_entry` | `bool` | `False` | `bool` | Khi `True`, khóa hệ số co biến động của `VolatilityTargetOverlay` tại thời điểm mở lệnh / đảo chiều và chỉ giải phóng khi về phẳng (`0.0`), loại bỏ micro-churn do dao động vol nội lệnh giữa Tier 1 và Tier 2. |
| `min_confidence` | `float` | `0.0` | `[0.0, 1.0)` | Ngưỡng độ tin cậy tối thiểu cho `EntropyGateOverlay` (`0.0` = tắt overlay). |
| `min_trades_per_segment` | `int` | `20` | `>= 1` | Số giao dịch tối thiểu trên mỗi segment Cal và Val; dưới ngưỡng bị phạt cứng `-2.0`. |
| `min_trades_per_day` | `float \| None` | `None` | `> 0.0` hoặc `None` | Sàn tần suất giao dịch bất biến theo độ dài segment: tự động quy đổi `effective_min_trades = max(min_trades_per_segment, round(eff_rate * n_days))` khi `n_days >= 5`, áp phạt tỷ lệ mượt `trade_density_penalty_weight * (floor - n_trades) / floor` (dưới `min_trades_per_segment` vẫn chịu phạt cứng `-2.0`). |
| `vol_adaptive_trade_floor` | `bool` | `False` | `bool` | Khi `True`, co giãn `min_trades_per_day` theo tỷ lệ biến động tương đối `clip(seg_ann_vol / ref_cal_ann_vol, 0.5, 1.5)` (tham chiếu chỉ tính trên `Cal`) để không ép giao dịch quá mức trong pha thị trường trầm lắng (vd. `Cal-B` vol thấp). |
| `trade_density_penalty_weight` | `float` | `2.0` | `>= 0.0` | Độ dốc phạt mượt dưới mục tiêu `min_trades_per_day` (không ảnh hưởng phạt cứng `-2.0` dưới `min_trades_per_segment`). |
| `min_side_trade_ratio` | `float` | `0.0` | `[0.0, 0.5]` | Tỷ lệ cân bằng 2 chiều tối thiểu `min(long, short) / total` trên Cal/Val; dưới ngưỡng bị phạt `-1.5` và không đủ điều kiện làm baseline. |
| `side_parity_penalty` | `float` | `0.0` | `>= 0.0` | Phạt mất cân bằng chất lượng PnL 2 chiều: `side_parity_penalty * min(2.0, max(0.0, -min(long_net_sharpe, short_net_sharpe)))` trên cả `Cal` và `Val`, ngăn policy dùng một chiều lãi lớn che giấu chiều kia lỗ sâu. |
| `max_sharpe_drag` | `float \| None` | `None` | `> 0.0` hoặc `None` | Ngưỡng phạt chênh lệch `gross_sharpe - net_sharpe` trên Cal (lấy `max` các đoạn) và Val: phạt tuyến tính `excess` khi `drag <= 1.5 * max_sharpe_drag`, và tăng dốc `3×` (`excess + 2 * (drag - 1.5 * max_sharpe_drag)`) khi vượt `1.5×` để chặn tuyệt đối các policy churn ma sát nặng. |
| `edge_center_window` | `int` | `0` | `>= 0` | Cửa sổ trượt nhân quả trừ tâm `edge_bps` trong `EdgeCenterStage` (`< 2` = tắt). |
| `edge_center_method` | `Literal["mean", "median"]` | `"mean"` | `"mean"` hoặc `"median"` | Phương pháp ước lượng tâm trượt/tĩnh của `EdgeCenterStage` (`"median"` duy trì cửa sổ sắp xếp `O(log W)` qua `bisect`, kháng nhiễu lệch đuôi). |
| `edge_center_min_warmup` | `int` | `0` | `>= 0` | Số quan sát tối thiểu trong cửa sổ trước khi trừ tâm trượt (`0` = hành vi cũ `>= 1`; đặt `> 0` giúp chống nhiễu khởi động lạnh). |
| `causal_warmup` | `bool` | `False` | `bool` | Khi `True`, mồi nhân quả phần đuôi segment liền trước (`cal_a -> cal_b`, `cal_b -> val`, `val -> oos`) vào các bộ đệm trượt (`EdgeCenterStage`, `VolatilityTargetOverlay`, `NeutralCrossHysteresisPolicy`) sau đó `reset_position_state()` để xóa trạng thái vị thế & mốc giá qua embargo (`RULE-1`: ném `DataLeakageError` nếu `warmup_ctx.timestamps[-1] >= ctx.timestamps[0]`). |
| `edge_cal_center` | `bool` | `False` | `bool` | Khi `True`, `PolicySelector` ước lượng `edge_bias_bps` tĩnh bằng trung bình `edge_bps` hữu hạn trên các segment `Cal` (không dùng `Val`/`OOS`) và trừ qua `EdgeCenterStage`. |
| `pipeline_preset` | `Literal["standard", "pure_proba"]` | `"standard"` | `"standard"` hoặc `"pure_proba"` | Preset lắp ghép `ExecutionPipeline`: `"standard"` gồm đủ chuỗi stage chuẩn; `"pure_proba"` loại bỏ `VolatilityTargetStage` để đánh giá/chạy thuần xác suất. |
| `meta_label_enabled` | `bool` | `False` | `bool` | Bật/tắt `MetaLabelGateStage` (L2-Logistic Meta-Labeling) trong `PolicySelector`. |
| `meta_label_mode` | `Literal["entry_gate", "scale"]` | `"entry_gate"` | `"entry_gate"` hoặc `"scale"` | Chế độ lọc khi `p_win < threshold`: `"entry_gate"` chỉ lọc mở lệnh/đảo chiều; `"scale"` co giãn liên tục tới `meta_label_scale_full_prob`. |
| `meta_label_target` | `Literal["bar_horizon", "trade_event"]` | `"trade_event"` | `"trade_event"` hoặc `"bar_horizon"` | Nguồn nhãn huấn luyện Meta-Labeling trên `Cal`: `"trade_event"` (mặc định — trích xuất từng sự kiện mở lệnh thực tế của policy sơ cấp qua `extract_trade_events()` và gán `y = 1` nếu lệnh thực sự có lãi ròng `> 2 * cost_bps`); `"bar_horizon"` (gán nhãn theo lợi suất tiến `edge_horizon` nến trên mọi nến vượt ngưỡng edge). |
| `meta_label_l2_alpha` | `float` | `1.0` | `> 0.0` | Hệ số phạt L2 của bộ giải IRLS Logistic Regression (chuẩn hóa trung bình theo $1/N$) trên `Cal-A`/`Cal-B`. |
| `meta_label_threshold_grid` | `list[float]` | `[0.0, 0.45, 0.50, 0.55]` | Không rỗng, hữu hạn, trong `[0.0, 1.0)` | Lưới ngưỡng $P(\text{win})$ cố định trong `PolicySelector` (`0.0` = tắt gate để cạnh tranh trực tiếp với baseline; bị thay thế khi `meta_label_prune_quantiles` được cấu hình). |
| `meta_label_prune_quantiles` | `list[float] \| None` | `None` | Không rỗng, hữu hạn, từng phần tử trong `[0.0, 1.0)` hoặc `None` | Tự chuẩn hóa ngưỡng Meta-Label theo phân vị `p_win` học nhân quả trên chính các entry event của `Cal` (vd. `[0.0, 0.20, 0.35, 0.50]` cắt bottom 20%/35%/50% lệnh yếu nhất — bất biến theo tỷ lệ thắng nền & Risk/Reward của từng tài sản). |
| `meta_label_scale_full_prob` | `float` | `0.65` | `(0.0, 1.0]` | Mốc $P(\text{win})$ đạt hệ số nhân `1.0` khi `meta_label_mode = "scale"`. |
| `meta_label_min_edge_cost_mult` | `float` | `1.0` | `>= 0.0` | Lọc mẫu huấn luyện trên Cal: chỉ học trên các nến có `|edge_bps| >= mult * cost_bps`. |
| `meta_label_use_exhaustion_features` | `bool` | `False` | `bool` | Khi `True`, bổ sung 2 đặc trưng chống đuôi cạn lực (`ev_zscore_sq = min(ev_z^2, 25)` và `aligned_past_ret = side * past_ret_z`) để mô hình L2-Logistic phát hiện tín hiệu quá mua/quá bán phi đơn điệu. |
| `meta_label_min_oos_auc` | `float` | `0.0` | `[0.0, 1.0]` | Cổng ROC-AUC nhân quả `Cal-A -> Cal-B` tối thiểu để cho phép bật `MetaLabelGateStage` cho một policy sơ cấp (khi `len(cal_contexts) >= 2`, điểm `Cal` luôn được chấm out-of-sample qua cross-fit/causal-fit để loại bỏ lạc quan in-sample). |
| `tree_kelly_n_trees` | `int` | `20` | `[1, 100]` | Số cây nông boosting của `BoostedTreeKellyStage` (khi `module = "boosted_tree_kelly"`). |
| `tree_kelly_max_depth` | `int` | `2` | `[1, 3]` | Độ sâu tối đa mỗi cây trong `BoostedTreeKellyStage`. |
| `tree_kelly_learning_rate` | `float` | `0.08` | `(0.0, 1.0]` | Hệ số co (shrinkage) mỗi bước boosting của `BoostedTreeKellyStage`. |
| `tree_kelly_l2_lambda` | `float` | `2.0` | `> 0.0` | Hệ số phạt L2 trên trọng số lá Newton-Raphson. |
| `tree_kelly_min_child_samples` | `int` | `15` | `>= 2` | Số mẫu tối thiểu mỗi lá cây. |
| `tree_kelly_fraction` | `float` | `0.5` | `[0.0, 2.0]` | Hệ số Fractional Kelly (`0.0` = chỉ `entry_gate`; `> 0.0` = co giãn kích thước vị thế khóa tại điểm mở lệnh). |
| `tree_kelly_min_size` | `float` | `0.25` | `(0.0, 1.0]` | Sàn kích thước vị thế khi qua cổng `BoostedTreeKellyStage`. |
| `evo_population_size` | `int` | `32` | `[8, 200]` | Kích thước quần thể mỗi thế hệ của `NSGA2PolicyOptimizer` (khi `module = "nsga2"`). |
| `evo_generations` | `int` | `15` | `[1, 100]` | Số thế hệ tiến hóa NSGA-II trên `Cal-A`/`Cal-B`. |
| `evo_crossover_prob` | `float` | `0.85` | `[0.0, 1.0]` | Xác suất lai ghép SBX trong NSGA-II. |
| `evo_mutation_prob` | `float` | `0.20` | `[0.0, 1.0]` | Xác suất đột biến đa thức trên từng gen. |
| `evo_seed` | `int` | `42` | `>= 0` | Hạt giống ngẫu nhiên đảm bảo NSGA-II tất định 100%. |
| `evo_pareto_val_limit` | `int` | `12` | `[1, 64]` | Số nghiệm đại diện tối đa trên mặt Pareto đưa sang `Val` để chấm điểm & áp cổng Hurdle. |
| `evo_winrate_weight` | `float` | `0.25` | `[0.0, 5.0]` | Trọng số ưu tiên `win_rate` khi chọn nghiệm Pareto trên `Val`. |
| `evo_return_weight` | `float` | `0.15` | `[0.0, 5.0]` | Trọng số ưu tiên `net_return_pct` khi chọn nghiệm Pareto trên `Val`. |
| `max_mdd_penalty_threshold` | `float` | `0.18` | `> 0.0` | Ngưỡng MDD trên Cal và Val bắt đầu áp dụng phạt tuyến tính. |
| `mdd_penalty_weight` | `float` | `5.0` | `>= 0.0` | Trọng số phạt cho phần MDD vượt ngưỡng. |
| `complexity_penalty` | `float` | `0.05` | `>= 0.0` | Trọng số phạt độ phức tạp (`policy.complexity + debias_comp + meta_comp`) trong `cal_score` (`+0.05` static bias, `+0.15` rolling window, `+0.25` meta-label). |
| `hurdle_ratio` | `float` | `0.05` | `>= 0.0` | Ngưỡng cải thiện tối thiểu trên Val để policy phức tạp hơn vượt qua baseline. |
| `selection_metric` | `Literal["daily_lcb", "daily_sharpe", "bar_sharpe"]` | `"daily_lcb"` | `"daily_lcb"`, `"daily_sharpe"`, hoặc `"bar_sharpe"` | Thước đo Sharpe dùng để xếp hạng Cal, chọn Val và cổng Hurdle: `"daily_lcb"` (Daily Compounded Net Sharpe trừ $z \cdot \widehat{\text{SE}}$, mặc định), `"daily_sharpe"`, hoặc `"bar_sharpe"`. |
| `selection_lcb_z` | `float` | `0.5` | `>= 0.0` | Hệ số độ tin cậy $z$ cho Lower Confidence Bound $\text{LCB} = \widehat{\text{SR}}_{\text{daily}} - z \cdot \widehat{\text{SE}}(\widehat{\text{SR}}, N_{\text{eff}}, \gamma_3, \gamma_4)$ với $N_{\text{eff}} = \min(N_{\text{days}}, \max(n_{\text{trades}}, 2))$. |
| `auto_scale_grid` | `bool` | `False` | `bool` | Khi `True`, tự sinh ngưỡng vào/ra và scale theo phân vị `[70%, 85%, 90%, 95%, 97%, 98%]` của `|edge_bps|` trên `Cal` (và `vol_scales` tại `{q70, q90, q97}`) với sàn dương thực sau phí (`>= 1.25 × 2 * cost_bps`, tức `>= 2.5 ×` phí một chiều) để phủ cả vùng chọn lọc cao (`q97–q98`) lẫn vùng trung bình. |
| `auto_debias` | `bool` | `False` | `bool` | Khi `True`, tự động đấu loại các nhánh khử lệch trong `PolicySelector`: `{raw (0, 0), static (mean_cal, 0)}` và tự bổ sung thêm nhánh `{rolling (0, edge_center_window)}` nếu `edge_center_window >= 2`, sau đó lưu cấu hình thắng vào `PolicyArtifact`. |

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.0. Kiến trúc Stage Module (`stages/` & `pipeline.py`)

Từ v1.4, tầng Execution được tổ chức thành pipeline lắp ghép tuần tự các stage nhân quả (tương tự `FeatureFunnel`), tách biệt hợp đồng nền với thuật toán từng stage:

1. **Hợp đồng tối giản (`src/quantautoml/execution/stages/base.py`)**:
   - `StageKind = Literal["edge", "signal", "regime", "policy", "risk", "turnover"]`.
   - `BarInput` (dataclass `frozen=True`): quan sát thô bất biến tại nến $t$ gồm `proba: NDArray[np.float64] | None`, `score: float`, `close: float`, `cost_bps: float`, `timestamp: np.datetime64 | None = None`.
   - `ExecutionState` (dataclass): trạng thái nhân quả truyền dọc pipeline gồm `bar: BarInput`, `weight: float = 0.0`, `prev_weight: float = 0.0`, và `signals: dict[str, float]`. Mọi giá trị đặc thù của từng stage (`edge_bps`, `raw_edge_bps`, `std_bps`, `confidence`, `tau_rem`, `forced_flat`, hay tín hiệu ML tùy biến như `regime_cluster`, `p_win`) đều trao đổi qua `state.signals` mà không cần sửa `base.py`.
   - `StageFitContext` (dataclass `frozen=True`): gói `cal_segments` (chỉ chứa tập hiệu chuẩn) và `periods_per_year` truyền cho `fit()`.
   - `StageSpec` (Pydantic `frozen=True`): biểu diễn tuần tự hóa `kind`, `name`, `params` của một stage.
   - `BaseExecutionStage(ABC)`: lớp trừu tượng khai báo `name: ClassVar[str]`, `kind: ClassVar[StageKind]` cùng 5 phương thức `fit(ctx) -> Self` (mặc định no-op), `reset() -> None`, `step(state) -> None`, `to_spec() -> StageSpec`, `from_spec(spec) -> Self`.

2. **7 Built-in Stage Wrappers (`src/quantautoml/execution/stages/builtin.py`)**:

   | Stage Class | `name` | `kind` | Thành phần được bọc & Hành vi chính |
   | :--- | :--- | :--- | :--- |
   | `EdgeEVStage` | `"edge_ev"` | `"edge"` | Bọc `ExpectedReturnEdge` + `entropy_confidence` + `tau_rem`; ghi `edge_bps`, `raw_edge_bps`, `std_bps`, `confidence`, `tau_rem` vào `state.signals`. `fit()` gọi `ExpectedReturnEdge.fit_segments()` theo từng segment (không nối giá vượt ranh giới embargo) nếu chưa fit. |
   | `EdgeCenterStage` | `"edge_center"` | `"signal"` | Trừ `edge_bias_bps` tĩnh (học bằng trung bình `cal_edges` hữu hạn khi `cal_center=True`) và/hoặc trừ trung bình trượt nhân quả theo `window >= 2`, cập nhật `state.signals["edge_bps"]` (giữ `raw_edge_bps`). |
   | `PolicyStage` | `"policy"` | `"policy"` | Bọc bất kỳ `BaseOrderPolicy` (`risk_adjusted_ev`, `cost_aware_deadzone`, `neutral_cross`, `continuous_vol_target`) và ghi kết quả vào `state.weight`. |
   | `VolatilityTargetStage` | `"vol_target"` | `"risk"` | Bọc `VolatilityTargetOverlay`, co `state.weight` theo mục tiêu biến động năm hóa và ghi `state.signals["realized_vol"]`. |
   | `MetaLabelGateStage` | `"meta_label_gate"` | `"risk"` | ML Stage (Module 1, `stages/meta_label.py`): L2-Logistic Regression thuần `numpy` (IRLS chuẩn hóa loss theo $1/N$) fit trên từng đoạn `Cal` dự đoán $P(d_t \cdot r_{\text{fwd}, t}^{\text{bps}} > 2 \cdot \text{cost\_bps})$ và áp dụng `"entry_gate"` hoặc `"scale"`. |
   | `BoostedTreeKellyStage` | `"boosted_tree_kelly"` | `"risk"` | ML Stage (Module 2, `stages/tree_kelly.py`): Gradient Boosted Shallow Trees (`max_depth <= 3`) thuần `numpy` học trên `trade_event` (`next_open`) với 8 đặc trưng (gồm `exhaustion` + `session_phase`), kết hợp Entry Gate và Fractional Kelly Sizing khóa size tại điểm mở lệnh; tuần tự hóa mảng cây phẳng vào `PolicyArtifact` & `order_engine.py` (`RULE-2`). |
   | `EntropyGateStage` | `"entropy_gate"` | `"risk"` | Bọc `EntropyGateOverlay`, chặn mở vị thế mới khi `confidence < min_confidence`. |
   | `SessionFlatStage` | `"session_flat"` | `"risk"` | Ép `state.weight = 0.0` và đánh dấu `state.signals["forced_flat"] = 1.0` khi `minute_of_day >= flat_minutes` (luôn độc lập với `session_scaling`). |
   | `NoTradeBandStage` | `"no_trade_band"` | `"turnover"` | Bọc `NoTradeBandController`; nếu `state.signals.get("forced_flat", 0.0) >= 0.5`, gọi `controller.reset()` và giữ `state.weight = 0.0`. |

3. **Registry (`src/quantautoml/execution/stages/registry.py`)**:
   - `EXECUTION_STAGE_REGISTRY`: bản đồ tên $\to$ lớp cho toàn bộ 7 stage chuẩn.
   - `register_execution_stage(stage_cls, *, overwrite=False)`: đăng ký stage tùy biến kế thừa `BaseExecutionStage` (ném `ExecutionError` nếu tên rỗng hoặc trùng khi `overwrite=False`).
   - `build_stage_from_spec(spec)`: tái dựng stage từ `StageSpec` qua `stage_cls.from_spec(spec)`.

4. **`ExecutionPipeline` & `StreamingExecutionPipeline` (`src/quantautoml/execution/pipeline.py`)**:
   - `fit(ctx: StageFitContext) -> Self`: kiểm tra `RULE-1` — nếu tên bất kỳ segment nào (chuẩn hóa chữ thường) trùng hoặc có tiền tố `val`/`validation`/`oos`/`test` kèm `_`/`-`, hoặc phát hiện chồng lấn timestamp (non-NaT) giữa các segment hiệu chuẩn, lập tức ném `DataLeakageError`. Sau đó gọi `stage.fit(ctx)` tuần tự; riêng `EdgeCenterStage(cal_center=True)` nhận `cal_edges` thu từ các stage phía trước (`EdgeEVStage`).
   - `create_stream() -> StreamingExecutionPipeline`: `deepcopy` từng stage, gọi `reset()`, cung cấp `step(bar: BarInput) -> ExecutionState` (tự động cập nhật `prev_weight = state.weight`).
   - `generate_batch(ctx: ExecutionContext) -> OrderPlan`: dùng vectorized fast-path khi stage đầu có đúng kiểu `type(stage) is EdgeEVStage` (không bỏ qua subclass tùy biến) và gọi `stream.step_from(..., start_index=1)`, bảo toàn tuyệt đối parity `Batch == Streaming` (`< 1e-12`).
   - `stage_specs() -> list[StageSpec]`: tuần tự hóa danh sách stage để lưu vào `PolicyArtifact.stages`.
   - `ExecutionPipeline.from_preset(preset, ...)`:
     - `preset="standard"`: `[EdgeEVStage, EdgeCenterStage (khi edge_cal_center hoặc edge_center_window >= 2 hoặc edge_bias_bps != 0), PolicyStage, VolatilityTargetStage (khi vol_target_annual != None), EntropyGateStage (khi min_confidence > 0), SessionFlatStage (khi session_flat_time != None), NoTradeBandStage]`.
     - `preset="pure_proba"`: giống `"standard"` nhưng **bỏ qua `VolatilityTargetStage`** (kể cả khi `vol_target_annual` được truyền vào hoặc có `VolatilityTargetOverlay` trong `risk_overlays`).

### 4.1. Stage 1 — Edge & Confidence (`src/quantautoml/execution/edge.py`)

- **`ExpectedReturnEdge`**:
  - `fit(y, close_px, classes)` / `fit_segments(segments, classes)`: Tính lợi nhuận kỳ hạn $h$ (`edge_horizon`) bằng bps riêng biệt trong từng segment (không bao giờ tính vượt ranh giới embargo giữa hai segment rời rạc):
    $$r^{(h)}_{\text{bps}, t} = \left(\frac{\text{Close}_{t+h}}{\text{Close}_t} - 1\right) \times 10^4$$
  - Hỗ trợ tự động cả nhãn gốc (ví dụ `{-2, -1, 0, 1, 2}`) và chỉ số lớp đã mã hóa (`0..C-1`). Với mỗi lớp $c$, ước lượng trung bình điều kiện $\mu_c$ (fallback về trung bình toàn cục `global_mean` nếu lớp vắng mặt), sau đó tâm hóa quanh 0 để triệt tiêu xu hướng trôi thị trường (market drift) của tập Train/Cal:
    $$\tilde{\mu}_c = \mu_c - \frac{1}{C}\sum_{k=1}^{C}\mu_k$$
  - `transform(proba)` / `step(proba_t)`: Tính kỳ vọng lợi nhuận tại nến $t$:
    $$\text{edge\_bps}_t = \sum_{c=1}^{C} p_{t,c}\,\tilde{\mu}_c$$
- **`entropy_confidence(proba)`**:
  - Chuẩn hóa lại hàng xác suất sau khi clip vào $[10^{-12}, 1.0]$, rồi tính độ chắc chắn chuẩn hóa theo entropy Shannon:
    $$\text{conf}_t = \text{clip}\!\left(1 - \frac{-\sum_{c=1}^{C} \tilde{p}_{t,c}\ln\tilde{p}_{t,c}}{\ln C},\; 0,\; 1\right)$$
  - Nếu $C \le 1$, trả về `1.0`.

### 4.2. Stage 2 — Pluggable Order Policies (`src/quantautoml/execution/policies.py`)

Mọi policy kế thừa `BaseOrderPolicy` với giao diện `reset()`, `step(score_t, edge_bps_t, cost_bps) -> float`, `params_dict()` và `generate()` (gọi tuần tự `step()`):

1. **`CostAwareDeadzonePolicy`** (`name="cost_aware_deadzone"`, `complexity=1.0`):
   - Không cần warm-up. Nếu `edge_bps_t` non-finite $\Rightarrow$ ép về `0.0`.
   - Miền hợp lệ: `cost_multiplier > 0` và `-cost_multiplier <= exit_multiplier <= cost_multiplier` (mặc định `cost_multiplier=2.5`, `exit_multiplier=0.0`).
   - Ngưỡng hiệu dụng: `enter_thr = cost_multiplier * max(cost_bps, 0.5)`, `exit_thr = exit_multiplier * max(cost_bps, 0.5)`.
   - Máy trạng thái: thoát `+1` nếu `edge_bps_t <= exit_thr`; thoát `-1` nếu `edge_bps_t >= -exit_thr`; khi phẳng (`0.0`), vào `+1` nếu `edge_bps_t >= enter_thr` hoặc vào `-1` nếu `edge_bps_t <= -enter_thr`. Khi `exit_multiplier < 0` (reversal hysteresis), vị thế được giữ xuyên qua vùng `0` và chỉ đóng khi `edge_bps_t` đảo chiều vượt ngưỡng âm `exit_thr`, hạn chế cắt lệnh sớm do nhiễu quanh `0`.
2. **`NeutralCrossHysteresisPolicy`** (`name="neutral_cross"`, `complexity=1.5`):
   - Duy trì cửa sổ trượt nhân quả kích thước `rank_window` bằng `deque` + danh sách đã sắp xếp (`bisect_left`, `bisect_right`, `insort`).
   - Trả về `0.0` trong thời gian warm-up (`len(_buf) < rank_window`) hoặc khi `score_t` non-finite / `n_fin < 2`.
   - Tính mid-rank percentile $\text{pct}_t = \frac{\text{less} + 0.5\cdot(\text{equal} - 1)}{n_{\text{fin}} - 1}$.
   - Cho phép `exit_pct ∈ [enter_pct, 0.85]` (kể cả `exit_pct >= 0.5` để cắt qua mức trung tính hoặc đảo chiều), khắc phục giới hạn `exit_pct < 0.5` của `HysteresisBuffer`.
3. **`ContinuousConvictionPolicy`** (`name="continuous_vol_target"`, `complexity=2.0`):
   - Không trạng thái (`reset()` là no-op).
   - Nếu `edge_bps_t` non-finite hoặc $|\text{edge\_bps}_t| \le \text{deadzone\_bps}$ $\Rightarrow$ `0.0`; ngược lại trả về trọng số liên tục:
     $$w_t = \text{clip}\!\left(\frac{\text{edge\_bps}_t}{\text{edge\_scale\_bps}},\; -1.0,\; 1.0\right)$$
   - Trong `PolicySelector._build_candidates()`, `edge_scale_bps = max(5.0, mult * 6.0)` với `deadzone_bps = 0.0`.

### 4.3. Stage 4 — Causal Risk Overlays (`src/quantautoml/execution/risk.py`)

Áp dụng tuần tự lên `raw_w` ngay sau Stage 2 (trước Session Flat Guard và No-Trade Band):

1. **`VolatilityTargetOverlay`**:
   - Tính lợi nhuận close-to-close từng nến $r_t = \frac{\text{Close}_t}{\text{Close}_{t-1}} - 1$, duy trì cửa sổ trượt kích thước `lookback` bằng tổng chạy `_sum` và `_sum_sq`.
   - Khi đủ `lookback` lợi nhuận, tính phương sai mẫu (`ddof=1`) và biến động năm hóa $\sigma_{\text{ann}} = \sqrt{\text{var}} \cdot \sqrt{\text{periods\_per\_year}}$.
   - Nếu $\sigma_{\text{ann}} > 10^{-12}$ hữu hạn, co tỷ trọng với hệ số `scale = min(1.0, vol_target_annual / ann_vol)` (chỉ giảm đòn bẩy khi biến động vượt mục tiêu, không khuếch đại $> 1$).
2. **`EntropyGateOverlay`**:
   - Nếu `min_confidence > 0.0`, chặn mở vị thế mới (`prev_weight == 0.0 and weight != 0.0`) về `0.0` khi `confidence_t < min_confidence`. Không tác động đến vị thế đang nắm giữ.

### 4.4. `ComposedOrderEngine`, Session Flat Guard & `NoTradeBandController` (`engine.py`, `turnover.py`)

`ComposedOrderEngine` nhận thêm `edge_bias_bps: float = 0.0` và `pipeline_preset: Literal["standard", "pure_proba"] = "standard"`, khởi tạo nội bộ `self.pipeline = ExecutionPipeline.from_preset(...)` và ủy quyền `generate_batch()` cho `self.pipeline` (trong khi `create_stream()` trả về `StreamingOrderEngine` tương đương 1-1). Trong mỗi bước nến:
1. **Session Scaling (`session_scaling`)**: Khi `session_scaling = True` và `session_flat_time` khác `None`, tính `tau_rem = min(1.0, b_rem / edge_horizon)` để truyền vào `policy.step()`; khi `session_scaling = False`, `_tau_rem()` luôn trả `1.0` (tránh nén 2 lần với model đã có `time_int`).
2. **Edge Centering (`edge_bias_bps` & `edge_center_window`)**: Trừ `edge_bias_bps` tĩnh (Cal-prior) trước khi áp trung bình trượt nhân quả `edge_center_window >= 2` (nếu bật).
3. **Session Flat Guard**: Nếu `session_flat_time` được cấu hình (định dạng `"HH:MM"`) và `minute_of_day >= _flat_minutes`: đặt `weight = 0.0`, reset `NoTradeBandController` và đặt `_prev_weight = 0.0` (luôn hoạt động độc lập với `session_scaling`).
4. **`NoTradeBandController`**: Giữ nguyên trọng số trước `_prev` trừ khi `delta == 0.0` hoặc $|w_{\text{target}} - \text{\_prev}| \ge \text{delta}$, sau đó clip vào $[-1.0, +1.0]$. Giá trị non-finite ép về `0.0`.

### 4.5. `PolicySelector` (`src/quantautoml/execution/selector.py`)

1. **Khởi tạo & Kiểm tra `RULE-1`**:
   - Yêu cầu `cal_contexts` không rỗng. Nếu truyền `oos_index`, kiểm tra `np.intersect1d(oos_index, seg_idx).size == 0` với mọi segment trong `cal_contexts` và `val_context`; vi phạm ném `DataLeakageError`.
   - Fit `ExpectedReturnEdge(horizon=cfg.edge_horizon)` trên `(fit_y, fit_close, val_ctx.classes)`.
   - Nếu `cfg.edge_cal_center == True`, ước lượng `edge_bias_bps = mean(finite edge_est.transform(c.proba))` gộp trên toàn bộ `cal_contexts` (tuyệt đối không chạm `val`/`oos`); ngược lại `edge_bias_bps = 0.0`.
   - Tính `periods_per_year` từ `val_ctx.timestamps` (fallback `12000.0` nếu `span <= 0`).
2. **Sinh ứng viên & Đánh giá (`evaluate_weights_summary`)**:
   - Với `cost_aware_deadzone`, duyệt `cost_multiplier_grid × exit_multiplier_grid` thỏa `-mult <= exit_m <= mult`. Khi `cfg.pipeline_preset == "pure_proba"`, bỏ qua `VolatilityTargetOverlay`.
   - Căn chỉnh lợi nhuận giống hệt Tier 1 (`close`: `close_px[1:]/close_px[:-1] - 1` với `weights[:-1]`; `next_open`: `open_px[2:]/open_px[1:-1] - 1` với `weights[:-2]`).
   - Tính `turnover = 0.5 * |pos - prev|`, `net = gross - 2.0 * turnover * (cost_bps / 1e4)` (`= gross - |pos - prev| * one_way_cost`, đồng bộ 1-1 với `FrictionCostModel` và `realworld.commission` của Tier 2), Sharpe nến năm hóa, **Daily Compounded Net Sharpe** (`daily_net_sharpe`, $\times\sqrt{252}$ khi `n_days >= 5`, fallback về bar-level nếu `< 5` ngày), **Sharpe Lower Confidence Bound** (`sharpe_lcb` theo Lo 2002 / Bailey–López de Prado 2014 với $N_{\text{eff}} = \min(N_{\text{days}}, \max(n_{\text{trades}}, 2))$), `deflated_sharpe_ratio`, MDD, `n_trades`, `long_trades`, `short_trades`, `side_balance_ratio`, `avg_hold_bars`, `active_ratio`, `cost_drag_pct`.
3. **Chấm điểm trên Cal & Chọn trên Val**:
   - Đặt $S(m)$ là thước đo đang kích hoạt bởi `cfg.selection_metric` (`sharpe_lcb` khi `"daily_lcb"`, `daily_net_sharpe` khi `"daily_sharpe"`, `net_sharpe` khi `"bar_sharpe"`). Trên tất cả segment trong `cal_contexts` (`cal_a`, `cal_b`), chấm điểm ưu tiên tính ổn định giữa các đoạn Cal (đồng bộ với `_val_selection_score`):
     $$\text{cal\_score} = 0.5\cdot\overline{S}_{\text{cal}} + 0.5\cdot\min_{\text{cal}} S - w_{\text{mdd}}\cdot\max\!\left(0,\; \text{MDD}_{\max,\text{cal}} - \text{MDD}_{\text{thr}}\right) - \text{trade\_pen}_{\text{cal}} - \text{side\_pen}_{\text{cal}} - \text{drag\_pen}_{\text{cal}} - \lambda_{\text{comp}}\cdot\text{complexity}$$
   - Sắp xếp giảm dần theo `cal_score`, chọn tối đa 3 ứng viên đứng đầu cho mỗi nhóm `(policy_name, meta_gate_active, debias_kind)` (`_select_top_per_policy`, với `debias_kind ∈ {"raw", "static", "rolling"}`) để mọi nhánh khử lệch và ứng viên ít ma sát đều cạnh tranh công bằng trên Val, rồi chọn `best_val` tối đa hóa `_val_selection_score()` (kết hợp `0.5 * S(val) + 0.5 * min(S(cal), S(val))` trừ các khoản phạt MDD, số lệnh theo `_trade_floor_penalty`, lệch chiều và drag).
4. **Cổng Hurdle (*Earn Its Place*) & Đóng gói `PolicyArtifact`**:
   - Tìm `baseline`: ứng viên có `_policy_complexity` nhỏ nhất (`cost_aware_deadzone`: 1.0, `risk_adjusted_ev`: 1.25, `neutral_cross`: 1.5, `continuous_vol_target`: 2.0; ưu tiên ứng viên đạt sàn lệnh & cân bằng chiều, hòa thì ưu tiên `cal_score` cao hơn).
   - Nếu `baseline` đủ điều kiện, `complexity(best_val) > complexity(baseline)`, $S(\text{baseline}_{\text{val}}) > 0$ và $S(\text{best\_val}_{\text{val}}) < S(\text{baseline}_{\text{val}}) \cdot (1 + \text{hurdle\_ratio})$: chọn `baseline` và đặt `hurdle_applied = True`.
   - Ghi `edge_bias_bps`, `pipeline_preset` và `stages=[s.model_dump() for s in chosen_engine.pipeline.stage_specs()]` vào `PolicyArtifact`.

### 4.6. Exporter & Standalone `order_engine.py` (`exporter.py`, `templates/order_engine_template.py`, `runner.py`)

- `build_engine_from_artifact(artifact)` tái dựng chính xác `ComposedOrderEngine` từ `PolicyArtifact`, chuyển tiếp `edge_bias_bps` và `pipeline_preset` (bỏ qua `VolatilityTargetOverlay` khi `pipeline_preset == "pure_proba"`).
- `export_order_engine(artifact, out_dir)` ghi `02_policy_artifact.json` và sao chép `templates/order_engine_template.py` thành `order_engine.py`.
- Class `OrderEngine` trong `order_engine.py` chỉ sử dụng Python stdlib (`json`, `math`, `bisect`, `collections.deque`, `pathlib`) và `numpy` (`RULE-2`), đọc `edge_bias_bps` (mặc định `0.0` cho artifact cũ) và `pipeline_preset` (mặc định `"standard"`; đặt `_vol_target = None` khi `"pure_proba"`), cung cấp cả `step()` và `generate_batch()` khớp `< 1e-12` với `ComposedOrderEngine` và `ExecutionPipeline`.
- `run_execution_on_run_dir(run_dir, config_path=None, out_dir=None)` tự nạp bundle & segments (`train`/`cal_a`/`cal_b`/`val`/`oos`), chạy `PolicySelector`, xuất artifact & `order_engine.py`, sinh `oos_plan` một lần duy nhất và ghi đầy đủ 5 artifact vào `06_execution/`.

---

## 5. Data Contracts & Artifacts

### 5.1. Data Contracts

| Schema / Class | Module | Các trường chính |
| :--- | :--- | :--- |
| `ExecutionContext` | `execution/contracts.py` | Dataclass frozen: `proba [N,C]` (`float32`), `scores [N]` (`float32`), `classes`, `open_px`/`high_px`/`low_px`/`close_px [N]` (`float64`), `timestamps [N]`, `cost_bps` (`>= 0`). |
| `OrderPlan` | `execution/contracts.py` | Dataclass frozen: `target_weights [N]` (`[-1, 1]`), `edge_bps [N]`, `confidence [N]` (`[0, 1]`), `stop_loss`, `take_profit`. |
| `ExecutionMetricsSummary` | `execution/contracts.py` | Pydantic frozen: `gross_sharpe`, `net_sharpe`, `daily_gross_sharpe`, `daily_net_sharpe`, `sharpe_lcb`, `deflated_sharpe_ratio`, `n_days`, `gross_return_pct`, `net_return_pct`, `cost_drag_pct`, `max_drawdown`, `mean_turnover`, `n_trades`, `avg_hold_bars`, `active_ratio`, `long_trades`, `short_trades`, `side_balance_ratio`, `long_net_return_pct`, `short_net_return_pct`, `long_net_sharpe`, `short_net_sharpe`, `ann_vol`. |
| `PolicyArtifact` | `execution/contracts.py` | Pydantic frozen (`extra="forbid"`): `policy_name`, `version` (`"1.0"`), `classes`, `class_means_bps`, `class_vars_bps2`, `edge_horizon`, `policy_params`, `rebalance_delta`, `vol_target_annual`, `vol_lookback`, `vol_lock_on_entry` (`False`), `periods_per_year`, `min_confidence`, `execution_price`, `session_flat_time`, `session_bar_minutes`, `session_scaling`, `edge_center_window`, `edge_center_method` (`"mean"` \| `"median"`), `edge_center_min_warmup` (`0`), `edge_bias_bps` (`0.0`), `pipeline_preset` (`"standard"` \| `"pure_proba"`), `stages` (`list[dict[str, Any]]`, mặc định `[]`), `fitted_on_segments`, `selected_on_segment`. |
| `BarInput`, `ExecutionState`, `StageFitContext`, `StageSpec`, `BaseExecutionStage` | `execution/stages/base.py` | Hợp đồng stage nhân quả tối giản (`signals: dict[str, float]`, `StageKind`, tuần tự hóa `StageSpec`). |
| `ExecutionPipeline`, `StreamingExecutionPipeline` | `execution/pipeline.py` | Điều phối chuỗi `BaseExecutionStage` với `fit()` chống leakage (`RULE-1`), `create_stream()`, `generate_batch()`, `stage_specs()`, `from_preset()`. |
| `PolicyCandidateResult` | `execution/selector.py` | Pydantic frozen: `policy_name`, `policy_params`, `rebalance_delta`, `cal_score`, `cal_net_sharpe`, `val_net_sharpe`, `val_net_return_pct`, `val_mdd`, `val_n_trades`, `cal_metrics`, `val_metrics`. |
| `PolicySelectionResult` | `execution/selector.py` | Dataclass frozen: `artifact`, `selected_candidate`, `candidates`, `baseline_val_net_sharpe`, `hurdle_applied`. |
| `ExecutionRunResult` | `execution/runner.py` | Dataclass frozen: `out_dir`, `selection`, `oos_summary`, `artifact_path`, `engine_path`. |

### 5.2. Artifacts dưới `runs/<run>/06_execution/`

| Đường dẫn Artifact | Nguồn sinh | Nội dung chính |
| :--- | :--- | :--- |
| `06_execution/01_policy_tournament.json` | `runner.py` | `selected`, `baseline_val_net_sharpe`, `hurdle_applied`, `n_candidates`, `top_candidates` (tối đa 10 ứng viên đứng đầu theo `cal_score`). |
| `06_execution/02_policy_artifact.json` | `exporter.py` | JSON hóa của `PolicyArtifact` đã đóng băng. |
| `06_execution/03_oos_order_plan.npz` | `runner.py` | Các mảng NumPy trên tập OOS: `target_weights`, `edge_bps`, `confidence`, `timestamps`. |
| `06_execution/04_oos_execution_report.json` | `runner.py` | `policy_name`, `execution_price`, `oos_metrics`, `val_metrics` (`ExecutionMetricsSummary`), và `distribution_shift` (tóm tắt drift `val` & `oos`, tắt warning console). |
| `06_execution/order_engine.py` | `exporter.py` | Mã nguồn suy luận vị thế độc lập (`OrderEngine`, pure stdlib + `numpy`). |

---

## 6. Invariants, Hard Gates & Exceptions

### 6.1. Các Quy tắc Bất biến (Hard Gates)

| Quy tắc | Cách thực thi trong mã nguồn |
| :--- | :--- |
| **RULE-1 (Zero Look-Ahead Leakage)** | - `ExpectedReturnEdge.fit()` / `fit_segments()` chỉ dùng `train.npz` (hoặc từng segment `cal` riêng rẽ không vượt ranh giới embargo); `edge_cal_center` chỉ tính `edge_bias_bps` trên `cal_contexts`.<br>- `ExecutionPipeline.fit()` ném `DataLeakageError` nếu tên segment trùng hoặc có tiền tố `val`/`validation`/`oos`/`test` (`_`/`-`), hoặc các segment trong `cal_segments` có timestamp (non-NaT) chồng lấn.<br>- `PolicySelector.select()` ném `DataLeakageError` nếu `oos_index` giao với `cal_contexts` hoặc `val_context`.<br>- Toàn bộ 7 built-in stage và mọi policy/overlay đều nhân quả tuyệt đối ($\le t$) và đảm bảo Batch == Streaming == `order_engine.py` parity (`< 1e-12`). |
| **Earn Its Place** | `PolicySelector.select()` chỉ chấp nhận policy có độ phức tạp cao hơn baseline nếu `val_net_sharpe >= baseline.val_net_sharpe * (1 + hurdle_ratio)` khi `baseline.val_net_sharpe > 0`; ngược lại tự động fallback về baseline. |
| **RULE-2 (Decoupled Inference Engine)** | `06_execution/order_engine.py` sinh từ `order_engine_template.py` chỉ phụ thuộc Python stdlib + `numpy`, hoàn toàn không import `quantautoml` hay framework huấn luyện. |
| **RULE-3 (Friction-Aware Evaluation)** | `evaluate_weights_summary()` trừ chi phí 1 chiều trên cả 2 đầu vào/ra `|w_t - w_{t-1}| * cost_bps / 1e4` (`= 2 * turnover * one_way_cost`) với `cost_bps = fee_bps + slippage_bps` (đồng bộ `FrictionCostModel` và Tier 2) trong cả vòng chọn Cal/Val lẫn báo cáo OOS. |

### 6.2. Các Ngoại lệ chuyên biệt (`src/quantautoml/common/exceptions.py`)

| Ngoại lệ | Điều kiện phát sinh |
| :--- | :--- |
| `DataLeakageError` | `oos_index` giao với bất kỳ phân đoạn nào trong `cal_contexts` hoặc `val_context` khi chạy `PolicySelector.select()`; hoặc truyền segment tên/tiền tố `val`/`validation`/`oos`/`test` hay các segment có timestamp chồng lấn vào `ExecutionPipeline.fit()`. |
| `ExecutionError` | Thiếu `05_packaging/bundle/predictor.py`, `val.npz`, `oos.npz`, hoặc không có `cal_a.npz`/`cal_b.npz`; thiếu cột giá trong `features_schema.json`; `ExpectedReturnEdge` chưa fit, lệch độ dài `y`/`close_px`, không đủ `> horizon` nến, hoặc sai số cột `proba`; `cal_contexts` rỗng; không sinh được ứng viên nào; `policy_name` không hợp lệ trong `PolicyArtifact`/`StageSpec`; đăng ký trùng hoặc tra cứu stage không tồn tại trong `EXECUTION_STAGE_REGISTRY`. |
| `ValueError` | Sai hình dạng/độ dài mảng trong `ExecutionContext`, `cost_bps < 0`, hoặc tham số khởi tạo policy/overlay/controller nằm ngoài miền hợp lệ. |

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### 7.1. Mã nguồn (Source Files)

| File | Vai trò chính |
| :--- | :--- |
| `src/quantautoml/common/config.py` | Định nghĩa `ExecutionConfig` và validator cho các lưới tham số. |
| `src/quantautoml/common/exceptions.py` | Định nghĩa `ExecutionError`, `DataLeakageError`. |
| `src/quantautoml/pipeline.py` | Điều phối Phase `06_execution` và truyền `target_weights` sang Phase `07_backtest` (`positions_override`). |
| `src/quantautoml/execution/contracts.py` | `ExecutionContext`, `OrderPlan`, `ExecutionMetricsSummary`, `PolicyArtifact`. |
| `src/quantautoml/execution/edge.py` | `ExpectedReturnEdge` và `entropy_confidence()`. |
| `src/quantautoml/execution/policies.py` | `BaseOrderPolicy`, `CostAwareDeadzonePolicy`, `NeutralCrossHysteresisPolicy`, `ContinuousConvictionPolicy`. |
| `src/quantautoml/execution/risk.py` | `BaseRiskOverlay`, `VolatilityTargetOverlay`, `EntropyGateOverlay`. |
| `src/quantautoml/execution/turnover.py` | `NoTradeBandController`. |
| `src/quantautoml/execution/stages/base.py` | Hợp đồng lõi tối giản: `StageKind`, `BarInput`, `ExecutionState`, `StageFitContext`, `StageSpec`, `BaseExecutionStage`. |
| `src/quantautoml/execution/stages/builtin.py` | 7 stage chuẩn bọc thành phần hiện hữu: `EdgeEVStage`, `EdgeCenterStage`, `PolicyStage`, `VolatilityTargetStage`, `EntropyGateStage`, `SessionFlatStage`, `NoTradeBandStage`. |
| `src/quantautoml/execution/stages/meta_label.py` | ML Stage đầu tiên: `MetaLabelGateStage` (L2-Logistic Meta-Labeling thuần `numpy` fit trên `Cal` và suy luận độc lập `RULE-2`). |
| `src/quantautoml/execution/stages/registry.py` | `EXECUTION_STAGE_REGISTRY`, `register_execution_stage()`, `build_stage_from_spec()`. |
| `src/quantautoml/execution/stages/__init__.py` | Export thống nhất các hợp đồng stage, 7 built-in stage và registry. |
| `src/quantautoml/execution/pipeline.py` | `ExecutionPipeline`, `StreamingExecutionPipeline` (`fit`, `create_stream`, `generate_batch`, `stage_specs`, `from_preset`). |
| `src/quantautoml/execution/engine.py` | `StreamingOrderEngine`, `ComposedOrderEngine` (ủy quyền `generate_batch()` cho `self.pipeline: ExecutionPipeline`). |
| `src/quantautoml/execution/selector.py` | `PolicyCandidateResult`, `PolicySelectionResult`, `evaluate_weights_summary()`, `PolicySelector`. |
| `src/quantautoml/execution/exporter.py` | `build_engine_from_artifact()`, `export_order_engine()`. |
| `src/quantautoml/execution/runner.py` | `ExecutionRunResult`, `run_execution_on_run_dir()`. |
| `src/quantautoml/execution/templates/order_engine_template.py` | Template độc lập cho `order_engine.py` (`OrderEngine`, pure stdlib + `numpy`). |

### 7.2. Bộ kiểm thử (Test Suite)

| Loại | File kiểm thử | Phạm vi kiểm chứng |
| :--- | :--- | :--- |
| Unit | `tests/unit/test_execution_config.py` | Xác thực `ExecutionConfig` và các validator lưới tham số. |
| Unit | `tests/unit/test_execution_engine.py` | `ExpectedReturnEdge`, `entropy_confidence`, 3 policy, `NoTradeBandController`, Risk Overlays, Session Flat Guard, và Batch == Streaming parity. |
| Unit | `tests/unit/test_execution_selector_exporter.py` | `PolicySelector` (`RULE-1`), `build_engine_from_artifact()`, `export_order_engine()` (`RULE-2`), `OrderEngine` parity, và `run_execution_on_run_dir()`. |
| Unit | `tests/unit/test_execution_pipeline.py` | `BaseExecutionStage`, 7 built-in stage, `EXECUTION_STAGE_REGISTRY`, `ExecutionPipeline` (`RULE-1` `DataLeakageError`, `from_preset`, Batch == Streaming parity), `edge_cal_center`, `exit_multiplier < 0`, `PolicyArtifact` tương thích ngược, và `order_engine.py` AST `RULE-2` + parity `< 1e-12`. |
| Unit | `tests/unit/test_execution_meta_label.py` | `MetaLabelGateStage` (`ExecutionConfig`, IRLS chống nối giá xuyên embargo, `RULE-1` `DataLeakageError`, `to_spec`/`from_spec`, parity `< 1e-12` Batch/Streaming/Standalone ở cả `"entry_gate"` & `"scale"`, AST `RULE-2`, và `PolicySelector`). |
| Unit | `tests/unit/test_p0_p1_contracts.py` | Hợp đồng P0 + P1: `EdgeCenterStage` `"median"` & `min_warmup`, `causal_warmup` (`RULE-1` `DataLeakageError`), `vol_lock_on_entry`, `side_parity_penalty`, `vol_adaptive_trade_floor`, `MetaLabelGateStage` exhaustion features & `calc_binary_roc_auc` / `meta_label_min_oos_auc` gate, `order_engine.py` parity `< 1e-12` + `RULE-2` AST. |

---

## 8. Bổ sung v1.1 (2nd-Moment EV, Pre-Refit Cache & Stability-Aware Selection)

- **2nd-Moment Edge & `RiskAdjustedEVPolicy` (`edge.py`, `policies.py`):** Mở rộng `ExpectedReturnEdge` tính đồng thời kỳ vọng và phương sai/độ lệch chuẩn bậc 2 có co giãn khuếch tán theo phiên (`diffusion_session_scaling`), bổ sung `RiskAdjustedEVPolicy` định cỡ vị thế theo tỷ số EV điều chỉnh rủi ro.
- **Chống Refit Leakage (`runner.py`):** `run_execution_on_run_dir()` ưu tiên nạp cache pre-refit `04_ensemble/03_cal_oos_predictions.npz` và xác thực khớp `index` với `cal_a.npz`/`cal_b.npz` trước khi chạy `PolicySelector` (RULE-1).
- **Stability-Aware Selection (`selector.py`):** `_val_selection_score()` kết hợp `0.5 * val_net_sharpe + 0.5 * min(cal_a, cal_b, val)` trừ phạt MDD vượt ngưỡng và phạt số lệnh thấp, hạn chế chọn nhầm policy tăng đột biến cục bộ trên Val.
- **Kiểm thử bổ sung:** [`tests/unit/test_execution_ev.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_execution_ev.py), [`tests/integration/test_refit_execution_leakage.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_refit_execution_leakage.py).
