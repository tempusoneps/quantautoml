# System Architecture & Algorithm Design — `v1.1-fix4`

## 1. Overview

`v1.1-fix4` nâng cấp tầng quyết định `ModelDecisionEngine` (thuộc Phase 03 — Model Selection) từ kiểm tra **all-or-nothing** sang **Greedy Diversity Pruning + Re-Evaluation**, giúp loại bỏ mô hình dư thừa trong các cặp tương quan cao trước khi đánh giá tổ hợp Equal-Weights theo RULE-05.

## 2. Decision Flow Diagram

```mermaid
flowchart TD
    In["TournamentResult (best_per_model, oof_predictions)"] --> Sort["Xếp hạng ứng viên theo (ic_sharpe, mean_ic) giảm dần -> Top K <= 3"]
    Sort --> CheckLen{"len(candidates) < 2?"}
    CheckLen -->|Có| Single1["SINGLE_MODEL: [best_single]"]
    CheckLen -->|Không| Corr["Tính ma trận tương quan cặp Spearman per-fold (lưu toàn bộ vào pairwise_correlations)"]
    Corr --> PruneLoop{"Còn cặp (m1, m2) trong active_models có corr >= diversity_threshold?"}
    PruneLoop -->|Có| Drop["Chọn cặp có corr lớn nhất -> loại mô hình đứng sau (yếu hơn) -> thêm vào pruned_models"]
    Drop --> PruneLoop
    PruneLoop -->|Không| CheckActive{"len(active_models) < 2?"}
    CheckActive -->|Có| SingleDiv["SINGLE_MODEL: [best_single] (Diversity too low)"]
    CheckActive -->|Không| EvalPool["Tính Equal-Weight Rank Ensemble CHỈ trên active_models -> kiểm tra Marginal Gain & WF Consistency"]
    EvalPool --> GatePass{"Đạt cả Marginal Gain & WF Consistency?"}
    GatePass -->|Có| Ens["ENSEMBLE: active_models (kèm pruned_models trong report)"]
    GatePass -->|Không| SingleGate["SINGLE_MODEL: [best_single] (ghi rõ cổng không đạt + pruned_models)"]
```

## 3. Formal Algorithm Specification

Giả sử tập ứng viên ban đầu đã được sắp xếp theo thứ tự giảm dần của `(ic_sharpe, mean_ic)`:
$$C_0 = [m_0, m_1, \dots, m_{k-1}], \quad k \le 3$$

### Bước 1: Tính tương quan cặp theo từng Walk-Forward fold
Với mọi cặp $(m_i, m_j)$ ($i < j$) trong $C_0$:
$$\rho(m_i, m_j) = \frac{1}{F} \sum_{f=1}^{F} \text{Spearman}\big(\hat{y}^{(f)}_{m_i}, \hat{y}^{(f)}_{m_j}\big)$$
Lưu toàn bộ các cặp vào `pairwise_correlations` (để báo cáo và debug luôn thấy đầy đủ quan hệ của cả 3 họ mô hình).

### Bước 2: Cắt tỉa tham lam (`_prune_correlated_candidates`)
Khởi tạo `active = list(C_0)`, `pruned = []`:
1. Tìm tất cả các cặp $(m_a, m_b)$ trong `active` ($a < b$, tức $m_a$ mạnh hơn $m_b$) thỏa $\rho(m_a, m_b) \ge \tau_{\text{div}}$ (`diversity_threshold`, mặc định `0.88`).
2. Nếu không còn cặp nào vi phạm → dừng vòng lặp.
3. Chọn cặp vi phạm có $\rho(m_a, m_b)$ **lớn nhất** (nếu bằng nhau, ưu tiên cặp có mô hình yếu hơn đứng sau cùng để kết quả hoàn toàn tất định).
4. Loại $m_b$ khỏi `active`, thêm $m_b$ vào `pruned`, quay lại bước 1.

### Bước 3: Tái đánh giá 3 cổng RULE-05 trên `active`
- Nếu `len(active) < 2`:
  - Trả về `SINGLE_MODEL` với `[m_0]`.
  - `max_corr = max(pairwise_correlations.values())`, `diversity_score = 1.0 - max_corr`.
  - `rationale` chứa `"Diversity too low"` (giữ nguyên hợp đồng test hiện tại).
- Nếu `len(active) >= 2`:
  - Tính `active_max_corr = max(rho(u, v) for u, v in combinations(active, 2))`.
  - `diversity_score = 1.0 - active_max_corr` (luôn thỏa `active_max_corr < diversity_threshold`).
  - Tính `ens_pred` (trung bình đều phân vị theo từng fold) **chỉ trên các mô hình thuộc `active`**.
  - Tính `marginal_gain = ic(ens_pred, y_test) - ic(preds[m_0], y_test)` và `wf_consistency` trên `active`.
  - Nếu `marginal_gain >= cfg.marginal_gain_threshold` và `wf_consistency >= cfg.wf_consistency_threshold`:
    - Trả về `ENSEMBLE`, `selected_models = active`, `pruned_models = pruned`.
  - Ngược lại:
    - Trả về `SINGLE_MODEL`, `selected_models = [m_0]`, `pruned_models = pruned`, `rationale` nêu rõ cổng không đạt.

## 4. EOD Force-Flat Architecture (`HysteresisBuffer`)

Để triệt tiêu rủi ro Overnight Gap đồng bộ trên cả Tier 1, Tier 2 (`tempusonebt`), và `quantautoml diagnose`, logic ép đóng lệnh cuối phiên được đặt **duy nhất tại `HysteresisBuffer`** (single source of truth cho chuỗi `positions`):

1. **Parsing & Validation (`BacktestConfig` & `HysteresisBuffer.__init__`):**
   - `eod_flat_time: str | None = None` chấp nhận chuỗi `"HH:MM"` (`00 <= HH <= 23`, `00 <= MM <= 59`), quy đổi thành `eod_minutes = HH * 60 + MM`.
2. **Vectorized Time Mask (NumPy, không phụ thuộc pandas):**
   - Từ `timestamps: NDArray[np.datetime64]` có cùng độ dài với `scores`:
     $$\text{minute\_of\_day}_t = \big(\text{timestamps.astype("datetime64[m]").astype(np.int64)}\big) \bmod 1440$$
     $$\text{is\_eod}_t = (\text{minute\_of\_day}_t \ge \text{eod\_minutes})$$
3. **Thứ tự ưu tiên trong State Machine (`positions_from_percentile`):**
   - **Ưu tiên cao nhất:** Nếu `np.isnan(p)` **HOẶC** `is_eod[t]` là `True` → lập tức đặt `state = 0.0`, `held = 0` (ghi đè cả `min_hold_bars` để không bao giờ ôm lệnh qua đêm).
   - Khi `eod_flat_time is None` (hoặc `timestamps is None` khi gọi trực tiếp ở unit test cũ): hành vi giống hệt phiên bản trước.
4. **Hiệu ứng lan truyền xuống Tier 2:**
   - Vì `BacktestingPyStrategy` (`strategy.py`) đọc trực tiếp mảng `_position` từ Tier 1, khi nến `14:25` chuyển `target = 0`, Tier 2 tự động gọi `self.position.close()` mà không cần sửa code `strategy.py`.

## 5. Non-Functional Requirements

- **Determinism:** Cả Greedy Diversity Pruning và EOD Force-Flat đều thuần túy tất định; cùng đầu vào luôn cho đúng một kết quả.
- **Zero Leakage (RULE-01):** `split.horizon_h = 52` đảm bảo Purging & Embargo bao trùm trọn vẹn 1 phiên 5 phút (~51 nến/ngày); `eod_flat_time` chỉ nhìn `timestamps[t]` của chính nến hiện tại.
- **Latency:** Greedy Pruning $O(K^2)$ ($K \le 3$, $< 1\text{ ms}$); EOD mask là phép toán modulo NumPy $O(N)$ ($< 0.2\text{ ms}$ cho $10{,}000$ nến).
