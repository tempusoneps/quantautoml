# Nghiên Cứu: Các Phương Pháp Suy Luận Từ Dự Đoán 5 Lớp Sang Tín Hiệu Vào Lệnh (Predict-to-Signal)

Tài liệu này tổng hợp các phương pháp định lượng để chuyển đổi vector xác suất dự đoán 5 chiều từ mô hình phân loại đa lớp sang quyết định vào lệnh (trading signal) và tỷ trọng vị thế (position sizing).

---

## 1. Định Nghĩa Bài Toán & Đầu Vào

Giả sử đầu ra của mô hình tại thời điểm $t$ là vector xác suất 5 chiều đã được chuẩn hóa:

$$\mathbf{p} = \left[p_{L,TP},\ p_{L,EOD},\ p_{S,TP},\ p_{S,EOD},\ p_{0}\right], \qquad \sum_{i=0}^{4} p_i = 1,\quad p_i \in [0, 1]$$

Trong đó:
| Chỉ số | Ký hiệu | Ý nghĩa |
| :---: | :--- | :--- |
| `0` | $p_{L,TP}$ | Mua (Long) và giá chạm Take Profit (TP) |
| `1` | $p_{L,EOD}$ | Mua (Long) và có lãi tại thời điểm cuối ngày (End of Day) |
| `2` | $p_{S,TP}$ | Bán (Short) và giá chạm Take Profit (TP) |
| `3` | $p_{S,EOD}$ | Bán (Short) và có lãi tại thời điểm cuối ngày (End of Day) |
| `4` | $p_{0}$ | Không mua không bán (Flat / đi ngang / chạm SL / không thỏa điều kiện) |

> [!WARNING]
> **Tuyệt đối không sử dụng `argmax(p)` trực tiếp** để sinh tín hiệu vào lệnh vì hai nguyên nhân:
> 1. **Mất cân bằng lớp (Class Imbalance):** Lớp $p_0$ thường chiếm tỷ trọng lớn nhất, khiến `argmax` gần như luôn chọn Flat hoặc bỏ lỡ các kèo có kỳ vọng lợi nhuận dương.
> 2. **Phân mảnh xác suất theo chiều:** Hai lớp cùng ủng hộ chiều Mua ($p_{L,TP}$ và $p_{L,EOD}$) bị chia tách xác suất; từng lớp riêng lẻ có thể nhỏ hơn $p_0$ dù tổng xác suất thắng chiều Mua rất cao (tương tự cho chiều Bán).

---

## 2. Các Phương Pháp Suy Luận $\mathbf{p} \to \text{Signal}$

### Phương pháp 1: Gộp Xác Suất Theo Chiều (Directional Aggregation + Net Score)

Gộp các lớp cùng chiều giao dịch, có thể gắn thêm trọng số ưu tiên cho kèo chạm TP (do biên độ lợi nhuận lớn hơn kèo lãi EOD):

$$P_{\text{Long}} = w_{TP}\,p_{L,TP} + w_{EOD}\,p_{L,EOD}, \qquad P_{\text{Short}} = w_{TP}\,p_{S,TP} + w_{EOD}\,p_{S,EOD}$$

Tính điểm tín hiệu ròng:

$$S = P_{\text{Long}} - P_{\text{Short}}$$

**Quy tắc quyết định:**
- **Long (`+1`):** khi $S > \tau$ và $P_{\text{Long}} > \theta_{\min}$.
- **Short (`-1`):** khi $S < -\tau$ và $P_{\text{Short}} > \theta_{\min}$.
- **Flat (`0`):** các trường hợp còn lại.

*Lưu ý:* Điều kiện phụ $P_{\text{Long}} > \theta_{\min}$ giúp loại bỏ các trường hợp chênh lệch dương giả tạo khi $p_0$ quá lớn (ví dụ $P_{\text{Long}} = 0.25$, $P_{\text{Short}} = 0.05$, $p_0 = 0.70$).

---

### Phương pháp 2: Ma Trận Kỳ Vọng Lợi Nhuận Sau Phí (Expected Value / Payoff Matrix) *(Khuyên dùng)*

Đây là phương pháp chuẩn **Lý thuyết Quyết định (Decision Theory)**, tự động cân bằng sự chênh lệch Risk/Reward giữa kịch bản chạm TP và kịch bản lãi cuối ngày.

Ước lượng lợi nhuận/thua lỗ trung bình thực nghiệm của từng trạng thái (chỉ ước lượng trên tập **Train/Cal**) để lập ma trận payoff $\mathbf{R} \in \mathbb{R}^{3 \times 5}$ cho 3 hành động $a \in \{\text{Long}, \text{Short}, \text{Flat}\}$:

- **Kỳ vọng khi chọn Long:**
  $$\text{EV}(\text{Long}) = p_{L,TP}\cdot r_{TP} + p_{L,EOD}\cdot \bar{r}_{L,EOD} - p_{S,TP}\cdot l_{SL} - p_{S,EOD}\cdot \bar{l}_{S,EOD} - p_0\cdot \bar{l}_{0} - c_{\text{friction}}$$
- **Kỳ vọng khi chọn Short:** tính đối xứng tương tự.
- **Kỳ vọng khi chọn Flat:** $\text{EV}(\text{Flat}) = 0$.

Trong đó $c_{\text{friction}} = \text{Taker Fee} + \text{Slippage}$ là chi phí ma sát giao dịch khứ hồi.

**Quy tắc quyết định:**

$$a^* = \arg\max_{a \in \{\text{Long}, \text{Short}, \text{Flat}\}} \text{EV}(a) \quad \text{với điều kiện } \text{EV}(a^*) > h_{\text{hurdle}}$$

*(Ngưỡng $h_{\text{hurdle}} > 0$ đóng vai trò biên an toàn chống sai số ước lượng xác suất).*

---

### Phương pháp 3: Tín Hiệu Điều Chỉnh Theo Rủi Ro (Risk-Adjusted EV / Pseudo-Sharpe)

Phương pháp EV thuần chỉ nhìn vào giá trị trung bình $\mu(a) = \text{EV}(a)$ mà bỏ qua độ phân tán kết quả. Ví dụ: trạng thái $(45\%\ \text{Long\_TP},\ 40\%\ \text{Short\_TP})$ có rủi ro hai chiều rất lớn.

Tính thêm phương sai lợi nhuận của hành động $a$:

$$\sigma^2(a) = \sum_{k=0}^{4} p_k \left(r_{a,k} - \mu(a)\right)^2 \implies z(a) = \frac{\mu(a) - c_{\text{friction}}}{\sigma(a) + \epsilon}$$

- **Lọc tín hiệu:** Chỉ vào lệnh khi $z(a^*) > z_{\min}$ (tương đương ngưỡng Sharpe kỳ vọng trên từng lệnh).
- **Chia khối lượng vị thế (Fractional Kelly Sizing):**
  $$w = \text{clip}\left(\kappa \cdot \frac{\mu(a^*)}{\sigma^2(a^*) + \epsilon},\ -1,\ 1\right), \quad \kappa \in (0, 0.5]$$

---

### Phương pháp 4: Lọc Độ Chắc Chắn Bằng Entropy & Tỷ Lệ Áp Đảo (Confidence Gating)

Sử dụng làm **cổng lọc phụ (filter gate)** kết hợp với Phương pháp 1 hoặc 2 nhằm chặn các vùng mô hình đang phân vân:

1. **Shannon Entropy:**
   $$H(\mathbf{p}) = -\sum_{i=0}^{4} p_i \log(p_i + \epsilon)$$
   Nếu $H(\mathbf{p}) > H_{\max}$ (phân phối xác suất quá dàn trải) $\to$ ép tín hiệu về **Flat**.

2. **Dominance Ratio / Log-Odds:**
   Chỉ cho phép mở Long khi $\frac{P_{\text{Long}}}{P_{\text{Short}} + \epsilon} > \gamma$ (ví dụ $\gamma \ge 2.0$, xác suất chiều thuận phải áp đảo tối thiểu gấp đôi chiều nghịch).

---

### Phương pháp 5: Tín Hiệu Liên Tục & Dải Đệm Trễ (Hysteresis Buffer Bands)

Khi suy luận liên tục qua nhiều nến trong ngày, việc dùng một ngưỡng cứng đơn lẻ $\tau$ sẽ gây hiện tượng rung lắc liên tục quanh ngưỡng (**whipsaw**), đẩy vòng quay danh mục (turnover) và phí giao dịch tăng vọt.

Áp dụng **2 ngưỡng tách biệt** $\tau_{\text{enter}} > \tau_{\text{exit}}$ lên tín hiệu liên tục $S$ (hoặc $\text{EV}$):

- Đang **Flat** $\to$ mở **Long** khi $S > \tau_{\text{enter}}$; mở **Short** khi $S < -\tau_{\text{enter}}$.
- Đang giữ **Long** $\to$ chỉ đóng về **Flat** khi $S < \tau_{\text{exit}}$ (và đảo chiều sang **Short** khi $S < -\tau_{\text{enter}}$).
- Đang giữ **Short** $\to$ chỉ đóng về **Flat** khi $S > -\tau_{\text{exit}}$ (và đảo chiều sang **Long** khi $S > \tau_{\text{enter}}$).

*(Cơ chế này tương thích trực tiếp với tầng `backtest/buffer.py` theo quy tắc **RULE-09** của `quantautoml`).*

---

### Phương pháp 6: Học Trực Tiếp Hàm Ánh Xạ $\mathbf{p} \to \text{Signal}$ (Learned Decision Layer)

Thay vì chọn thủ công các hệ số $(w_{TP}, w_{EOD}, \tau)$, tối ưu trực tiếp vector trọng số $\mathbf{v} \in \mathbb{R}^5$ sao cho điểm tín hiệu $S = \mathbf{v}^\top \mathbf{p}$ tối đa hóa **Rank IC** hoặc **Net Sharpe** (sau phí) trên tập hiệu chuẩn (**Cal-B**), kèm ràng buộc đơn điệu dấu để đảm bảo ý nghĩa tài chính:

$$v_{L,TP} \ge v_{L,EOD} \ge 0, \qquad v_{S,TP} \le v_{S,EOD} \le 0$$

---

## 3. So Sánh Nhanh Các Phương Pháp

| Phương pháp | Độ phức tạp | Số siêu tham số | Xử lý lệch Risk/Reward | Kiểm soát Turnover | Phù hợp nhất khi |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. Directional Aggregation | Thấp | Ít ($w, \tau, \theta_{\min}$) | Trung bình | Không | Prototype nhanh, baseline đơn giản |
| 2. Payoff Matrix (EV) | Trung bình | Rất ít ($h_{\text{hurdle}}$) | **Rất tốt** | Không | **Baseline chuẩn Quant**, tính giải thích cao |
| 3. Risk-Adjusted EV | Trung bình | Ít ($z_{\min}, \kappa$) | **Rất tốt** | Không | Cần kết hợp cả tín hiệu lẫn Position Sizing |
| 4. Confidence / Entropy Gating | Thấp | Ít ($H_{\max}, \gamma$) | Không | Gián tiếp | Làm cổng lọc phụ kết hợp với PP 1 hoặc 2 |
| 5. Hysteresis Buffer Bands | Thấp | 2 ($\tau_{\text{enter}}, \tau_{\text{exit}}$) | Không | **Rất tốt** | Giao dịch đa nến / intraday có phí ma sát |
| 6. Learned Decision Layer | Cao | 5 trọng số ($\mathbf{v}$) | Tốt (học từ dữ liệu) | Tùy hàm mục tiêu | Dữ liệu Cal-B đủ lớn, cần tối ưu cuối chuỗi |

---

## 4. Nguyên Tắc An Toàn Định Lượng Khi Triển Khai

1. **Hiệu chuẩn xác suất (Calibration) là điều kiện tiên quyết:** Các công thức EV và Risk-Adjusted EV chỉ có ý nghĩa toán học khi $\mathbf{p}$ phản ánh đúng tần suất thực tế. Bắt buộc hiệu chuẩn bằng **Temperature Scaling** trên tập `Cal-A` (tuân thủ **RULE-03**, không dùng Isotonic Regression để bảo toàn thứ hạng).
2. **Zero Look-Ahead Leakage (RULE-01):** Toàn bộ ma trận payoff ($\bar{r}, \bar{l}$), ngưỡng $\tau_{\text{enter}}/\tau_{\text{exit}}$, ngưỡng entropy $H_{\max}$, và vector $\mathbf{v}$ chỉ được `fit()` trên tập Train/Cal; tuyệt đối không tinh chỉnh trên Validation hoặc OOS.
3. **Lộ trình triển khai khuyến nghị:**
   - **Bước 1 (Baseline):** Kết hợp **Phương pháp 2 (Payoff Matrix EV)** + **Phương pháp 5 (Hysteresis Buffer Bands)** để có ý nghĩa tài chính minh bạch, ít overfit và đo được ngay Net Sharpe sau phí.
   - **Bước 2 (Nâng cấp):** Bổ sung **Phương pháp 3 (Risk-Adjusted EV / Fractional Kelly)** hoặc **Phương pháp 4 (Entropy Gate)** và chỉ giữ lại nếu cải thiện rõ rệt Net Sharpe trên tập đánh giá (tuân thủ tư duy *Earn Its Place*).
