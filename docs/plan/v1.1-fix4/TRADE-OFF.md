# Architectural & Quantitative Trade-offs — `v1.1-fix4`

**Feature/Topic:** Greedy Diversity Pruning trong `ModelDecisionEngine`
**Status:** Draft

---

## 1. Chiến lược xử lý cặp mô hình tương quan cao (`corr >= diversity_threshold`)

### Các phương án đã cân nhắc:
- **Phương án A (Hiện tại — All-or-Nothing):** Kiểm tra `max_corr` của cả 3 mô hình; nếu bất kỳ cặp nào $\ge 0.88$ thì fallback thẳng về `SINGLE_MODEL`.
  - *Ưu điểm:* Code đơn giản.
  - *Nhược điểm:* Quá cực đoan. Trong thực tế GBDT Trio (`lightgbm`, `xgboost`, `catboost`), `lightgbm` và `xgboost` thường có tương quan `0.90–0.95` vì cùng là histogram/leaf-wise GBDT, trong khi `catboost` (oblivious trees) rất khác biệt (`0.75–0.78`). Phương án A vô tình khóa chết khả năng ensemble với `catboost` chỉ vì sự có mặt của `lightgbm`.
- **Phương án B (Bỏ tay `lightgbm` trong `config.toml`):** Chỉ bật `enabled_models = ["xgboost", "catboost"]`.
  - *Ưu điểm:* Không cần sửa code.
  - *Nhược điểm:* Mất tính tự động của AutoML. Ở những dataset khác, `lightgbm` có thể vượt `xgboost` về IC Sharpe — nếu tắt cứng trong config sẽ mất cơ hội dùng `lightgbm + catboost`.
- **Phương án C (Được chọn — Greedy Pruning theo thứ hạng Tournament):** Giữ đủ 3 mô hình trong Tournament; khi có cặp vi phạm `corr >= diversity_threshold`, tự động loại mô hình có `(ic_sharpe, mean_ic)` thấp hơn trong cặp có tương quan cao nhất, rồi đánh giá lại 3 cổng RULE-05 trên tập con còn lại.
  - *Ưu điểm:* Tự động chọn đúng cặp tốt nhất (`xgb + cat` hoặc `lgb + cat`) tùy theo dataset; giữ nguyên toàn bộ 3 cổng kiểm duyệt RULE-05; không tăng độ phức tạp tuning (thậm chí giảm số mô hình cần tune từ 3 xuống 2).
  - *Nhược điểm:* Cần quản lý rõ ràng `pairwise_correlations` (toàn bộ 3 cặp ban đầu) vs `diversity_score` (tính trên tập con `active_models` sau prune) để tránh gây nhầm lẫn khi đọc báo cáo.

### Kết luận:
Chọn **Phương án C** vì vừa bảo toàn triết lý AutoML tự thích ứng theo dữ liệu, vừa triệt tiêu đúng điểm nghẽn đã chứng minh bằng thực nghiệm ở `runs/tb5_label_nov27v2`.

---

## 2. Đánh giá lại tập con sau prune: Equal-Weight vs Exhaustive Subset Search

### Các phương án đã cân nhắc:
- **Phương án A (Được chọn — Greedy Pruning + Equal-Weight Re-evaluation):** Chỉ cắt tỉa các cặp vi phạm `diversity_threshold`, sau đó chấm đúng 1 lần trên tập `active_models` bằng Equal-Weight Rank-Normalized Ensemble.
  - *Ưu điểm:* Không làm tăng số lần thử nghiệm ngầm (tránh data snooping / selection bias trên OOF folds), giữ đúng tinh thần RULE-05.
  - *Nhược điểm:* Nếu 3 mô hình đều đa dạng (`corr < 0.88`) nhưng mô hình thứ 3 yếu làm giảm `marginal_gain` của bộ 3, phương án này không tự thử cắt mô hình thứ 3.
- **Phương án B (Exhaustive Subset Search — thử mọi tập con $\binom{3}{2}$ và chọn tập có `marginal_gain` cao nhất):**
  - *Ưu điểm:* Có thể tìm được tập con 2 mô hình có `marginal_gain` cao hơn bộ 3 ngay cả khi không trùng lặp.
  - *Nhược điểm:* Tăng rủi ro overfitting trên 5 Walk-Forward folds vì chọn tập con hậu nghiệm theo chính chỉ số đánh giá (`marginal_gain`).

### Kết luận:
Chọn **Phương án A** (chỉ cắt tỉa theo tiêu chí **tương quan dự đoán không dùng nhãn $Y$** — unsupervised collinearity pruning) để không gây thêm selection bias trên nhãn $Y$ của Walk-Forward folds.

---

## 3. Cấu trúc trường `DecisionReport` cho báo cáo (`02_decision_report.json`)

### Quyết định:
- Thêm `pruned_models: list[str] = Field(default_factory=list)` vào `DecisionReport`.
- Giữ nguyên `pairwise_correlations` chứa đầy đủ tất cả cặp ban đầu (trước prune), đồng thời `diversity_score` phản ánh `1.0 - max_corr` của tập `active_models` khi `len(active_models) >= 2` (hoặc của tập ban đầu khi fallback vì tất cả đều trùng lặp).
- Lý do: Bảo toàn 100% tương thích ngược với mọi test và script `extract_insights.py` cũ, đồng thời cung cấp đầy đủ dấu vết kiểm toán (audit trail) cho kỹ sư định lượng.

---

## 4. Nâng mặc định `models.complexity_penalty` lên `0.25`

### Các mức đã cân nhắc:
- **`0.05` (mặc định cũ trong `config.py`) / `0.15` (trong `generate_config.py` & `nov27v2`):**
  - *Vấn đề thực nghiệm:* Với `complexity_score = 0.419` ở `nov27v2`, mức phạt `0.15 * 0.419 = 0.063` quá nhẹ so với biến động IC Sharpe giữa các trial, nên Optuna vẫn ưu tiên `max_depth = 7`, `reg_lambda = 0.034`, dẫn tới IC sụt 36% từ `cal_a` (`0.145`) sang `oos` (`0.093`) và tụt mạnh xuống `0.041–0.047` ở `cal_b`/`val`.
- **`0.25` (Được chọn):**
  - *Ưu điểm:* Phạt rõ rệt các cấu trúc cây sâu / ít regularization (`0.25 * 0.42 ≈ 0.105` IC Sharpe), đủ mạnh để đẩy Optuna về vùng `max_depth ∈ [3, 5]` và `reg_lambda` cao hơn mà vẫn cho phép mô hình phức tạp hơn thắng nếu thực sự tạo thêm `> +0.05..0.10` IC Sharpe trên 5 Walk-Forward folds.
  - *Nhược điểm:* Trên các dataset rất lớn và ít nhiễu, người dùng có thể cần hạ thủ công xuống `0.10–0.15` trong `config.toml` (vẫn tùy chỉnh tự do vì chỉ đổi giá trị mặc định).
- **`0.40+`:** Quá gắt, có nguy cơ ép mọi mô hình về underfit (stump / cây quá nông).

### Kết luận:
Chọn **`0.25`** và đồng bộ nhất quán ở cả 4 nơi (`config.py`, `scripts/generate_config.py`, `config.toml`, `docs/CONFIGURATION.md`) để chấm dứt tình trạng lệch mặc định (`0.05` vs `0.15`).

---

## 5. Đặt `eod_flat_time` tại `HysteresisBuffer` vs đặt tại `BacktestingPyStrategy` (Tier 2)

### Các phương án đã cân nhắc:
- **Phương án A (Chỉ đóng lệnh trong `strategy.py` ở Tier 2):**
  - *Nhược điểm:* Tạo độ lệch nghiêm trọng giữa Tier 1 (vẫn tính lợi nhuận qua đêm) và Tier 2 (đóng lệnh lúc 14:25), đồng thời `quantautoml diagnose` không phản ánh hiệu ứng đóng lệnh cuối phiên.
- **Phương án B (Được chọn — Đặt tại `HysteresisBuffer` với mặc định `None` trong `BacktestConfig`, cấu hình `"14:25"` trong `config.toml`):**
  - *Ưu điểm:* Single Source of Truth — Tier 1, Tier 2 và `diagnose` dùng chung chính xác một chuỗi `positions`; ghi đè được `min_hold_bars` để không bao giờ ôm lệnh qua đêm; giữ `default = None` trong `BacktestConfig` để không phá vỡ bất kỳ bộ dữ liệu 24/7 (crypto) hay unit test hiện có nào.
  - *Lưu ý vận hành:* Với `execution_price = "close"`, `eod_flat_time = "14:25"` đóng lệnh ở giá đóng cửa `14:25`. Với `execution_price = "next_open"` (hoặc Tier 2 `trade_on_close = false`), lệnh đóng phát ra ở nến `14:25` sẽ khớp ở `Open[14:30]` (hoặc đặt `"14:20"` nếu muốn khớp hẳn ở `Open[14:25]` trước phiên ATC).

---

## 6. Đặt `split.horizon_h = 52` thay vì `21`

- Trên nến 5 phút của thị trường Việt Nam (09:00–11:30 & 13:00–14:45 ≈ 51 nến/ngày), khi nhãn `tb5_label` đóng rào cản dọc trong ngày (không qua đêm), khoảng nhìn trước tối đa của nến đầu ngày là ~51 nến.
- Đặt `horizon_h = 52` chỉ cắt thêm `31` dòng mỗi ranh giới (`~0.3%` của mỗi segment `9,928` dòng), gần như không mất dữ liệu nhưng đảm bảo tuyệt đối RULE-01 (không nhãn nào vắt ngang ranh giới phân đoạn).
