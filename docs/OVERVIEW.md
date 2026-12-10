# Quant AutoML Pipeline

> **End-to-End Autonomous Quantitative AutoML Pipeline** — Hệ thống tự động hóa xây dựng, tinh tuyển đặc trưng, huấn luyện tổ hợp mô hình GBDT, đóng gói ONNX siêu nhẹ (`< 5 ms/row`) và kiểm thử mù có tính chi phí ma sát (Friction-Aware Blind OOS Backtesting) cho dữ liệu chuỗi thời gian tài chính.

![Quant AutoML Pipeline Architecture](docs/diagrams/architecture.svg)

---

## Điểm Nổi Bật & Quy Tắc Bất Biến (Core Hard Gates)

| Mã Quy Tắc | Tên Quy Tắc | Bản Chất Kỹ Thuật & Ngưỡng Ràng Buộc |
| :--- | :--- | :--- |
| **RULE-1** | **Zero Look-Ahead Leakage** | `fit()` chỉ được gọi trên tập **Train**. Không xáo trộn dữ liệu (`shuffle=False`). Áp dụng **Purging & Embargo** $h$ nến giữa mọi phân vùng thời gian (`Train`, `Cal-A`, `Cal-B`, `Val`, `OOS`). |
| **RULE-2** | **Decoupled Inference Engine** | Script suy luận `bundle/predictor.py` hoàn toàn độc lập (chỉ import `numpy`, `onnxruntime` và thư viện chuẩn), độ trễ $< 5.0\text{ ms/row}$, tích hợp cảnh báo `DistributionShiftWarning` khi $|z\text{-score}| > 3.0$. |
| **RULE-3** | **Dual-Tier Friction Backtest** | Nghiệm thu độc lập trên tập `OOS` với phí giao dịch (`fee_bps`) + trượt giá (`slippage_bps`), dải đệm trễ **Hysteresis Buffer Bands** (Tier 1 NumPy) và khớp lệnh thực chiến tại `Open[t+1]` qua `backtesting.py` (Tier 2). |
