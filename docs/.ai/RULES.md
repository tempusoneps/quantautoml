# Project Rules & Invariants — Quant AutoML Pipeline

Tài liệu này tập hợp các quy tắc bất biến (Invariants / Hard Gates) bắt buộc mọi lập trình viên và AI Agent phải tuân thủ khi phát triển mã nguồn trong dự án **Quant AutoML Pipeline**.

Các ngưỡng, bộ lọc và cổng chất lượng khác (FDR, hurdle ensemble, ECE guard, precision tolerance, ...) là **quyết định thiết kế có thể cấu hình** trong `config.toml`, được mô tả trong `docs/specs/` và `docs/CONFIGURATION.md`; chúng không phải là rule bất biến.

---

## 🚨 BẢNG QUY TẮC CỐT LÕI (CORE HARD GATES)

| Mã Quy Tắc | Tên Quy Tắc | Bản Chất Kỹ Thuật / Ngưỡng Ràng Buộc | Chế Tài / Hậu Quả Vi Phạm |
| :--- | :--- | :--- | :--- |
| **RULE-1** | **Zero Look-Ahead Leakage** | `fit()` chỉ được gọi trên tập Train. Cấm xáo trộn dữ liệu (`shuffle=False`). Áp dụng Purging & Embargo $h$ nến giữa các ranh giới thời gian. | Pipeline lập tức dừng, ném `DataLeakageError`. Code không được merge. |
| **RULE-2** | **Decoupled Inference Engine** | Script suy luận `predictor.py` xuất ra trong Model Bundle **không được phép `import quantautoml`**, PyTorch, LightGBM, Scikit-Learn hay Optuna. Chỉ dùng `numpy` và `onnxruntime`. `order_engine.py` chỉ dùng `numpy` và thư viện chuẩn. | Đảm bảo tính siêu nhẹ, độc lập nền tảng và độ trễ suy luận $< 5.0\text{ ms/row}$. |
| **RULE-3** | **Nghiệm Thu Sau Chi Phí Ma Sát** | Nghiệm thu OOS (Giai đoạn 6) bắt buộc tính toán **Net Sharpe sau khi trừ chi phí giao dịch (Fees + Slippage)** và có cơ chế kiểm soát vòng quay danh mục (Hysteresis Buffer Bands hoặc turnover governor của tầng Execution). | Loại bỏ các chiến lược "lãi ảo trên giấy" nhưng lỗ nặng trong thực tế vì phí sàn. |
| **RULE-4** | **Cấm Tự Chạy Pipeline Training** | AI Agent **không bao giờ được phép tự chạy** `.venv/bin/quantautoml run`, `uv run quantautoml run`, `quantautoml run` hay `python -m quantautoml run`. Chỉ chuẩn bị/kiểm duyệt config rồi đưa lệnh để người dùng tự chạy. | Tránh chiếm tài nguyên và tự ý kích hoạt các lượt chạy dài ngoài kiểm soát. |
| **RULE-5** | **Test Case Nhanh, Chỉ Kiểm Tra Cú Pháp** | Các test case **chỉ nên kiểm tra cú pháp, import, schema và hợp đồng giao diện**, không viết test kiểm tra logic nặng. **Tuyệt đối không được phép có test case chạy lâu.** | Giữ tốc độ phản hồi và kiểm thử gần như tức thời. |
| **RULE-6** | **Đồng Bộ Tài Liệu & Diagram Khi Đổi Code** | Mọi thay đổi về hành vi, công thức, cấu hình, CLI/API, artifact đầu ra, luồng giai đoạn hoặc cấu trúc module **phải cập nhật đồng thời tài liệu (`docs/`), sơ đồ kiến trúc/pha (`docs/diagrams/*.{svg,html}`)** theo bảng ánh xạ tại `.agents/rules/keep-docs-in-sync.md`, và chạy lại `scripts/generate_readme.sh` / `scripts/generate_agents_markdown.sh` khi sửa file nguồn. | Tránh lệch tài liệu/sơ đồ–mã nguồn; đảm bảo `docs/`, `docs/diagrams/`, `README.md` và `AGENTS.md`/`GEMINI.md`/`CLAUDE.md` luôn phản ánh đúng code hiện tại. |
| **RULE-7** | **Cấm Chạy Python Inline** | Tuyệt đối **không chạy mã Python inline** qua `python -c`, `python3 -c`, `.venv/bin/python -c` hoặc heredoc (`python - << 'EOF'`, `.venv/bin/python - << 'EOF'`). Mọi script tạm/ad-hoc bắt buộc phải ghi thành file `.py` trong thư mục artifact/scratch hoặc `/tmp/` rồi mới thực thi. | Giữ lệnh shell minh bạch, dễ đọc/kiểm tra lại, dễ tái lập và tránh lỗi escape chuỗi trong terminal. |
| **RULE-8** | **Tư Duy AutoML Tổng Quát (AutoML-First)** | Mọi đề xuất, ý tưởng hay nâng cấp phải hướng tới **hệ thống AutoML tổng quát** có khả năng **tự thích nghi trên mọi tài sản, mọi khung thời gian, mọi mức phí** (bất biến thang đo, tự học nhân quả trên `Train`/`Cal`). Cấm đề xuất giải pháp chính là chỉnh tay/hard-code theo 1 tập dữ liệu cụ thể. | Đảm bảo khả năng tổng quát hóa đa thị trường và tránh overfit cấu hình vào một tập dữ liệu đơn lẻ. |

---

## 2. Tiêu Chuẩn Lập Trình & Chất Lượng Mã Nguồn (Code Quality Standards)

1. **Python $\ge 3.12$ & Static Typing:**
   - 100% các hàm, phương thức và lớp phải có Type Hints đầy đủ.
   - Sử dụng `Pydantic` v2 hoặc `@dataclass` cho các data contract / cấu hình.
2. **Xử lý ngoại lệ minh bạch:**
   - Sử dụng các lớp ngoại lệ chuyên biệt kế thừa từ `quantautoml.common.exceptions.QuantAutoMLError`.
   - Không dùng `try ... except Exception: pass` nuốt lỗi.
3. **Tuân thủ ranh giới thư mục:**
   - Tuân thủ nghiêm ngặt bảng phân chia trách nhiệm trong [`docs/STRUCTURE.md`](../STRUCTURE.md).
   - Module tầng dưới không được phép phụ thuộc ngược (reverse dependency) lên module tầng trên.
