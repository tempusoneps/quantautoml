# Feature Funnel Specification & Policies: Quant AutoML Pipeline

Tài liệu này cung cấp đặc tả kỹ thuật chi tiết cho phễu lọc tính năng thông minh 8 tầng (**Feature Funnel: F1 $\to$ F2 $\to$ F3 $\to$ F4 $\to$ F5 $\to$ F6 $\to$ F7 $\to$ F8**), bao gồm các công thức toán học, ngưỡng lọc, cơ chế kiểm soát rò rỉ dữ liệu và chính sách xử lý đặc thù cho từng loại đặc trưng (Continuous, Boolean, Categorical).

---

## 1. Kiến Trúc Tổng Thể & Luồng Dữ Liệu (Funnel Architecture)

Phễu thanh lọc tính năng được thiết kế theo nguyên tắc **Single Responsibility Principle (SRP)** và tuân thủ tuyệt đối quy tắc **Zero Look-Ahead Leakage (RULE-1)**:
- **`fit()`** chỉ được nhận phân đoạn **Train** của dữ liệu.
- Mọi phân đoạn khác (**Cal-A, Cal-B, Val, OOS**) chỉ được gọi **`transform()`** theo đúng metadata và tham số đã học được từ Train.
- Dữ liệu đầu vào và đầu ra của mọi bộ lọc luôn đảm bảo chuẩn số học **`np.float32`**.

```mermaid
flowchart TD
    Raw["Tập đặc trưng đầu vào (float32)\n[Continuous, Bool, Categorical]"] --> F1["F1: NaN/Inf Triage & MI Score\n(Hard Gate NaN > 60%, Discrete-aware MI)"]
    F1 --> F2["F2: Stationarity Filter\n(AND gate: lag1_autocorr > 0.995 AND temporal_drift > 1.5)"]
    F2 --> F3["F3: IC Stability, FDR Gate, Term Structure & Barrier-Regime\n(Rolling ICIR > 0.3, BH-FDR <= 0.05, Horizons {1,5,10,21})"]
    F3 --> F4["F4: GBDT Importance Mix\n(XGBoost + CatBoost + LightGBM top-100 union)"]
    F4 --> F5["F5: Fast Nonlinear Collinearity\n(Fast dCor AVL O(N log N))"]
    F5 --> F6["F6: IC-Behavior Hierarchical Clustering\n(Distance: 1 - |corr(IC_i, IC_j)|, Max-MI)"]
    F6 --> F7["F7: Regime-Aware MI & Synergy\n(Bull/Bear/Sideways MI, Synergistic Pairs)"]
    F7 --> F8["F8: Joint Mutual Information (JMI)\n(Chốt tập đa dạng <= max_features, mặc định 30)"]
    F8 --> Final["Tập đặc trưng tinh tuyển (Golden Features)\nĐầu vào cho Model Tournament (Phase 3)"]
```

---

## 2. Đặc Tả Chi Tiết 8 Tầng Lọc Tính Năng

### 2.1. Tầng F1: NaN/Inf Triage & MI Score (`triage.py`)
- **Mục tiêu:** Dọn dẹp dữ liệu bất thường ($\pm\text{Inf}$), loại bỏ đặc trưng rác thiếu hụt trầm trọng, phân loại cơ chế thiếu hụt (MCAR/MAR/MNAR) và chấm điểm chất lượng ban đầu.
- **Quy tắc & Ngưỡng:**
  - Thay thế $\pm\text{Inf} \to \text{NaN}$.
  - **Hard Gate:** Loại bỏ bất kỳ cột nào có $\text{NaN\_Ratio} > \text{max\_nan\_ratio}$ (mặc định $0.60$) hoặc toàn bộ giá trị là $\text{NaN}$.
  - **Điểm số chất lượng:** $\text{Score} = \text{MI}(X, Y) \times (1 - \text{NaN\_Ratio})$.
- **Chính sách phân loại Missing:**
  - `MNAR` (Missing Not At Random) nếu $\text{MI}(\text{indicator}, Y) > \text{indicator\_mi\_min}$.
  - `MAR` (Missing At Random) nếu $\max |\text{Spearman}(\text{indicator}, X_{\text{other}})| > 0.30$.
  - Còn lại là `MCAR` (Missing Completely At Random).
  - Chỉ các cột `MNAR` và `MAR` mới sinh thêm cột chỉ báo $\text{is\_nan\_<col>}$ ($0.0 / 1.0$).
- **Chính sách xử lý biến Boolean & Categorical:**
  - **Không bỏ qua (No Skip):** Biến bool và categorical vẫn phải chịu kiểm tra Hard Gate bình đẳng để dọn sạch dữ liệu rác.
  - **Tối ưu hóa MI rời rạc:** Nhận biết danh sách `discrete_features` từ `FitContext` (truy xuất từ `IngestionReport.bool_cols` và `string_maps.keys()`), truyền mask vào `mutual_info_classif(..., discrete_features=mask)` để tính toán MI theo phân phối xác suất rời rạc giải tích, tránh sai số do xấp xỉ $k$-NN liên tục và tăng tốc độ $3-5$ lần.
  - **Chống cột đối ngẫu trùng lặp (Anti-Dual Indicator):** Với biến boolean vốn chỉ có một giá trị kèm $\text{NaN}$ (ví dụ chỉ có $\{1.0, \text{NaN}\}$ hoặc $\{0.0, \text{NaN}\}$), không sinh thêm cột $\text{is\_nan\_<col>}$ (để tránh tạo bản sao đối ngẫu $1 - X$), mà chỉ impute giá trị bù đối ứng ($0.0$ hoặc $1.0$).

---

### 2.2. Tầng F2: Multi-Metric Variance Check (`variance.py`)
- **Mục tiêu:** Loại bỏ các đặc trưng hằng số, gần như hằng số (bất biến theo cỡ mẫu $N$), hoặc có biến động phương sai cục bộ bất thường.
- **Quy tắc & Ngưỡng:**
  - **Cột hằng số:** Nếu $n_{\text{unique}} < 2$ $\to$ Loại.
  - **Tỷ lệ giá trị phổ biến nhất (Near-Constant, bất biến theo $N$):** Nếu $\text{top\_freq\_ratio} = \frac{\max_v \text{count}(X_j = v)}{N_{\text{valid}}} > \text{max\_top\_freq\_ratio}$ (mặc định $0.995$) $\to$ Loại. Giữ lại đầy đủ các đặc trưng rời rạc/chu kỳ/lượng tử hóa (`session_progress`, `hour`, `body`, `cluster_kmeans_*`) ngay cả khi $N$ lớn.
  - **Tỷ lệ giá trị duy nhất (tùy chọn opt-in):** Chỉ áp dụng khi `min_unique_ratio > 0.0` (mặc định `0.0`): nếu $n_{\text{unique}} > 2$ và $\frac{n_{\text{unique}}}{N} < \text{min\_unique\_ratio}$ $\to$ Loại.
  - **Hệ số biến thiên:** $|CV| = \frac{\sigma}{\max(|\mu|, \epsilon)} < \text{min\_cv}$ ($10^{-6}$) $\to$ Loại.
  - **Đột biến phương sai cuộn (tùy chọn):** Khi `max_peak_var_ratio` được cấu hình (mặc định `None`): $\text{peak\_var\_ratio} = \frac{\text{Percentile}_{90}(\text{Var}_{w=63})}{\text{Var}_{\text{train}}} > \text{max\_peak\_var\_ratio}$ $\to$ Loại.

---

### 2.3. Tầng F3: IC Stability, FDR Gate & Term Structure (`ic_stability.py`)
- **Mục tiêu:** Đảm bảo khả năng dự báo bền vững theo thời gian, kiểm soát đa giả thuyết (FDR) an toàn trước tự tương quan chuỗi, và kiểm tra tính đơn điệu suy giảm của cấu trúc kỳ hạn.
- **Quy tắc & Ngưỡng:**
  1. **ICIR trên Target Horizon:** $\text{ICIR}(h_{\text{target}}) = \frac{\text{Mean}(\text{Rolling\_IC})}{\text{Std}(\text{Rolling\_IC})} > \text{icir\_min}$ ($0.30$) với cửa sổ cuộn không chồng lấn $w=63$. Dấu của IC phải đồng nhất qua các kỳ hạn.
  2. **Kiểm soát đa giả thuyết Benjamini-Hochberg:** Tính $p$-value bằng kiểm định **1-sample t-test trên chuỗi `Rolling_IC` không chồng lấn** tại $h_{\text{target}}$ (tránh thổi phồng t-stat do overlapping forward returns), sau đó áp Benjamini-Hochberg:
     $$p_{(1)} \le p_{(2)} \le \dots \le p_{(M)}, \quad k = \max \left\{ i : p_{(i)} \le \frac{i}{M} \alpha \right\} \quad (\alpha = 0.05)$$
     Chỉ giữ các feature có $p \le p_{(k)}$.
  3. **Cấu trúc kỳ hạn đơn điệu (Term Structure Monotonicity):** Từ `target_horizon` trở đi ($h_i \ge h_{\text{target}}$), mức độ thông tin phải suy giảm tự nhiên (không loại nhầm alpha trung hạn khi $h < h_{\text{target}}$ bị nhiễu microstructure):
     $$|\text{ICIR}(h_i)| \ge |\text{ICIR}(h_{i+1})| - \epsilon_{\text{tolerance}} \quad (\epsilon = 0.05)$$
  4. **Các cổng vệ sinh dữ liệu tự động bật/tắt độc lập (Train-only, thay thế hoàn toàn chặn tay):**
     - `max_adjacent_equal_ratio` (F2): loại biến lịch / biến bậc thang theo ngày/giờ có tỷ lệ nến liền kề bằng nhau vượt ngưỡng.
     - `max_unconditional_drift` & `max_temporal_eta2` (F2): loại biến trôi trung bình độc lập và biến time-proxy theo ANOVA $\eta^2$.
     - `dual_direction_max_temporal_eta2` (F3 `dual_gbdt`): chặn time-proxy riêng trên nhánh Direction nhưng vẫn bảo toàn biến biến động chậm cho nhánh Regime.
     - `min_ic_sign_consistency` (F3): yêu cầu tỷ lệ block thời gian trong Train giữ cùng dấu IC đạt ngưỡng tối thiểu.

---

### 2.4. Tầng F4: Fast Nonlinear Collinearity (`collinearity.py`)
- **Mục tiêu:** Loại bỏ đặc trưng đa cộng tuyến phi tuyến mà Pearson/Spearman bỏ sót.
- **Phương pháp:** Tính Distance Correlation bằng thuật toán Fast AVL $\mathcal{O}(N \log N)$ (thông qua thư viện `dcor`).
- **Quy tắc:**
  - Nếu $\text{dCor}(X_i, X_j) > \text{dcor\_threshold}$ ($0.85$):
  - So sánh $|Rank IC(h_{\text{target}})|$ giữa 2 đặc trưng; loại bỏ đặc trưng có IC thấp hơn.
  - Duyệt tham lam từ feature có $|Rank IC|$ cao nhất, độ phức tạp $\mathcal{O}(F \cdot K)$, không bao giờ tạo ma trận $N \times N$.

---

### 2.5. Tầng F5: IC-Behavior Hierarchical Clustering (`clustering.py`)
- **Mục tiêu:** Gom cụm các chỉ báo có hành vi dự báo biến thiên đồng pha theo thời gian, tránh nhồi nhét nhiều biến thể của cùng một họ tín hiệu.
- **Phương pháp:**
  - Ma trận đặc trưng: Chuỗi $\text{Rolling\_IC}_{w=63}(t)$ của từng feature trên target horizon.
  - Khoảng cách hành vi: $d(i, j) = 1 - |\text{corr}(\text{IC}_i, \text{IC}_j)|$.
  - Thuật toán gom cụm: `scipy.cluster.hierarchy.linkage(method="average")` kết hợp `fcluster(criterion="distance", t=0.30)`.
  - Trong mỗi cụm, chọn **1 đại diện duy nhất** có $\text{MI}(X, Y)$ cao nhất (hòa $\to$ chọn $|Rank IC|$ cao hơn).

---

### 2.6. Tầng F6: Regime-Aware MI & Synergy Detection (`regime_synergy.py`)
- **Mục tiêu:** Bảo vệ các đặc trưng chuyên biệt cho từng pha thị trường và các cặp tương tác phi tuyến (Synergy / XOR).
- **Quy tắc:**
  1. **Xác định Regime:** Chia Bull ($+1$), Bear ($-1$), Sideways ($0$) dựa trên tỷ suất lợi nhuận $h=1$ đã realized ($\text{ret}_{h1}[:t]$ dịch 1 nến), ngưỡng $\pm 0.5\sigma$ trên cửa sổ $w=63$.
  2. **Regime MI Floor:** Giữ lại feature nếu $\max_{\text{regime}} \text{MI}_{\text{regime}}(X, Y) \ge \text{mi\_floor}$ (bảo vệ feature chỉ hiệu quả khi Bear hoặc Sideways).
  3. **Cặp Hiệp Đồng (Synergy Gate):** Phát hiện cặp $(X_i, X_j)$ thỏa mãn:
     $$I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y) > \text{synergy\_delta}$$
     Cả 2 feature thuộc cặp hiệp đồng sẽ được tự động bảo vệ qua vòng này.

---

### 2.7. Tầng F7: Joint Mutual Information Selector (`jmi.py`)
- **Mục tiêu:** Chọn lọc tập ứng viên đa dạng, giàu thông tin bổ sung và ít trùng lặp trước khi chuyển sang tầng chấm điểm GBDT cuối cùng.
- **Thuật toán JMI:**
  - Bước 1: Chọn feature đầu tiên có $\text{MI}(X, Y)$ cao nhất.
  - Bước $k$: Chọn feature $f \notin S$ tối đa hóa:
    $$J(f) = \sum_{s \in S} I(f, s; Y)$$
  - Dừng lại khi số lượng đạt $\min(\text{max\_features}, n_{\text{features}})$ (mặc định $\text{max\_features} = 150$, hỗ trợ hạn mức `regime_max_features = 30`).

---

### 2.8. Tầng F8: GBDT Importance Mix (`gbdt_mix.py`)
- **Mục tiêu:** Chốt tập đặc trưng tinh tuyển cuối cùng (**Golden Feature Set**) dựa trên mức độ đóng góp thực chiến (gain importance) của bộ ba mô hình GBDT (`xgboost`, `catboost`, `lightgbm`) huấn luyện hoàn toàn trên tập `Train`.
- **Quy tắc & Chiến lược gộp:**
  - Huấn luyện mỗi mô hình nhẹ trên `Train` (hoặc trung bình qua `gbdt_mix_n_folds` khối thời gian), lấy `gbdt_mix_top_k_per_model` (mặc định `20`) đặc trưng có importance cao nhất từ mỗi mô hình.
  - Gộp theo chiến lược `gbdt_mix_strategy`: `"union"` (mặc định — hợp top-K của 3 mô hình, thường cho ~40–55 đặc trưng), `"rrf"` (Reciprocal Rank Fusion), hoặc `"vote"` (đồng thuận tối thiểu `gbdt_mix_min_votes` mô hình).

---

## 3. Báo Cáo Phễu Lọc (Funnel Reporting)

Mỗi tầng lọc trả về một đối tượng `FilterReport`:
```python
@dataclass(frozen=True)
class FilterReport:
    stage: str                  # Tên tầng lọc (F1, F2, ...)
    n_in: int                   # Số lượng feature nhận vào
    n_out: int                  # Số lượng feature sống sót
    dropped: dict[str, str]     # Ánh xạ: tên feature -> lý do bị loại
    notes: tuple[str, ...] = () # Ghi chú vận hành (cảnh báo, missing kind, ...)
```

Khi kết thúc pipeline, toàn bộ kết quả lọc được ghi ra artifact `01_funnel_report.json` và `02_selected_features.json` để phục vụ audit và kiểm tra suy luận độc lập.

---

## 4. Chế Độ Tách 2 Đầu (`features.mode = "dual_gbdt"`, `dual_gbdt.py`)

Bên cạnh 2 chế độ 8 tầng truyền thống (`funnel_stat` mặc định và `funnel_gbdt`), `FeatureFunnel` hỗ trợ chế độ **`dual_gbdt`** chuyên biệt cho bài toán phân loại đa lớp đối xứng lẻ (ví dụ `tb5_label` 5 lớp `{-2, -1, 0, +1, +2}`):

- **Luồng 3 tầng gọn sạch (`F1 -> F2 -> f3_dual_gbdt`):**
  1. `F1: NaNInfTriage`: lọc `exclude_patterns`, `max_nan_ratio`, sinh chỉ báo thiếu và fit ngưỡng `winsorize_quantiles` (xuất node `Clip` vào `preprocessor.onnx`).
  2. `F2: StationarityFilter`: kiểm tra `max_lag1_autocorr`, `max_temporal_drift`, và `max_block_std_ratio` (chặn feature variance-drift).
  3. `F3: DualHeadGBDTFilter` (`src/quantautoml/features/funnel_8/dual_gbdt.py`): tách 2 nhánh GBDT Mix + Greedy `fast_dcor` (sắp xếp theo điểm RRF gain) độc lập:
     - **Nhánh Regime ($z = |y - m|$):** Bỏ qua cổng F3 Rank IC tuyến tính để bảo toàn nhóm feature thời gian/biến động, cân bằng lớp bằng `dual_regime_balance_power` (mặc định `0.5`), giữ tối đa `dual_regime_max_features` (mặc định `25`).
     - **Nhánh Direction ($d = \mathbb{I}(y > m)$ trên $\{z \ge 1\}$):** Tùy chọn lọc trước F3 (`dual_direction_use_f3`, mặc định `False`), gán trọng số cường độ `dual_direction_tier_power` (mặc định `1.0`), giữ tối đa `dual_direction_max_features` (mặc định `25`).
- **Hợp nhất cho 1 `preprocessor.onnx` duy nhất:** Gộp hai nhánh thành tập hợp có thứ tự `selected_features_` và xuất thêm `regime_feature_indices_`, `direction_feature_indices_` (cùng `regime_features`, `direction_features` trong `02_selected_features.json`) để Phase 03–05 cắt lát cột riêng cho từng đầu của `FactorizedGBDCandidate`. Với bài toán nhị phân hoặc số lớp chẵn, tự động fallback về 1 nhánh GBDT Mix + RRF-dCor (`max_features`).
