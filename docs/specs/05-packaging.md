# Đặc tả Kỹ thuật: ONNX Model Bundle Packaging (Phase 05)

Tài liệu này đặc tả chi tiết giai đoạn **05_packaging** của pipeline **Quant AutoML**, chịu trách nhiệm đóng gói toàn bộ bộ tiền xử lý (`FeatureFunnel`), các mô hình GBDT đã huấn luyện, trọng số ensemble, hệ số hiệu chuẩn nhiệt độ và hợp đồng dữ liệu thành một **ONNX Model Bundle** độc lập hoàn toàn với môi trường huấn luyện, đồng thời nghiệm thu nghiêm ngặt sai số số học `float32` và kiến trúc suy luận siêu nhẹ (RULE-2).

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

### Mục tiêu
1. **Export thuần túy (Zero Fitting):** `ONNXBundleExporter` tuyệt đối không fit lại bất kỳ bộ tiền xử lý hay mô hình nào; thống kê kiểm tra drift (`train_mean`, `train_std`, `is_binary`) được tính duy nhất trên `X_train_raw` sau khi đi qua `preprocessor.onnx` (RULE-1).
2. **Đóng gói nguyên tử (Atomic Export):** Toàn bộ bundle được dựng trong thư mục tạm `.bundle-build-*` nằm cùng thư mục cha với `out_dir`, sau đó mới di chuyển từng tệp bằng `os.replace` khi mọi bước kiểm định đều đạt. Nếu thất bại, thư mục đích không bị ghi đè dở dang.
3. **Hợp đồng I/O ONNX đồng nhất:** Mọi mô hình GBDT (`lightgbm`, `xgboost`, `catboost`) đều được chuẩn hóa về cùng một giao diện ONNX: đầu vào `X` (`float32[N, n_features]`) $\to$ đầu ra `probabilities` (`float32[N, C]`), loại bỏ hoàn toàn nút `ZipMap` và đầu ra `label`.
4. **Kiểm định sai số số học:** So sánh trực tiếp đầu ra giữa suy luận Python gốc (`_python_reference`) và `predictor.py` chạy trên ONNX Runtime trên tập `Val`; yêu cầu $\max |\hat{y}_{\text{py}} - \hat{y}_{\text{onnx}}| < \text{precision\_tol}$ (mặc định $10^{-4}$).
5. **Engine suy luận độc lập (RULE-2):** Tệp `predictor.py` xuất vào bundle chỉ phụ thuộc thư viện chuẩn Python (`json`, `warnings`, `pathlib`), `numpy` và `onnxruntime` — không `import quantautoml` hay bất kỳ thư viện huấn luyện nào.

### Phạm vi kích hoạt trong Pipeline
Phase `05_packaging` chỉ chạy khi đồng thời có:
- `cfg.packaging is not None`
- `tuning_result is not None`, `ensemble_result is not None`, `calibration_result is not None`.

Nếu thiếu bất kỳ điều kiện nào, phase được ghi `"status": "skipped"` trong `00_run_manifest.json` và không tạo thư mục `05_packaging/`.

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    In["Đầu vào: split, funnel, tuning_result, ensemble_result, calibration_result, cfg.packaging"] --> RefitCheck{"cfg.models.refit_on_train_cal=True và STATIC_5WAY?"}

    RefitCheck -->|"Có"| Refit["Nối Train + Cal-A + Cal-B (đã transform); _fit_oof_candidates() refit model với params/weights/T đã khóa"]
    RefitCheck -->|"Không"| KeepCands["Giữ nguyên tuning_result.tuned_candidates"]

    Refit --> Spec["Lấy PreprocessorSpec: funnel.preprocessor_spec() hoặc _identity_spec()"]
    KeepCands --> Spec

    Spec --> TmpDir["Tạo thư mục build tạm (.bundle-build-*)"]
    TmpDir --> PreOnnx["build_preprocessor_onnx(spec) -> preprocessor.onnx (opset 17)"]
    PreOnnx --> Schema["run_preprocessor_onnx(X_train_raw) -> FeatureSchemaContract.from_train() -> check_input(X_val_raw) -> features_schema.json"]
    Schema --> Conv["Với mỗi candidate k: export_candidate_onnx() -> _normalize_io() -> model_k.onnx (opset 15)"]
    Conv --> Meta["Ghi ensemble_meta.json & sao chép templates/predictor_template.py -> predictor.py"]

    Meta --> RefPy["Tính reference = _python_reference(X_val_model)"]
    RefPy --> LoadPred["load_predictor(predictor.py) (tắt bytecode) -> predictor.predict_proba(X_val_raw)"]
    LoadPred --> Gate{"validate_numerical_precision(reference, got, tol) < precision_tol?"}

    Gate -->|"Không đạt"| Fail["Ném PrecisionValidationError; xóa thư mục build tạm"]
    Gate -->|"Đạt"| Manifest["Ghi bundle_manifest.json; os.replace() từng tệp vào 05_packaging/bundle/"]
```

---

## 3. Cấu hình (Configuration Contract)

Định nghĩa tại `PackagingConfig` ([`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py#L168-L173)), kế thừa `_Strict` (`frozen=True, extra="forbid"`):

| Khóa cấu hình | Kiểu dữ liệu | Mặc định | Ràng buộc (Pydantic) | Mô tả & Nơi sử dụng |
| :--- | :--- | :--- | :--- | :--- |
| `precision_tol` | `float` | `1e-4` | `gt=0.0` | Ngưỡng sai số tuyệt đối tối đa $\max \|\hat{y}_{\text{py}} - \hat{y}_{\text{onnx}}\|$ trên `Val`. |
| `drift_z_threshold` | `float` | `3.0` | `gt=0.0` | Ngưỡng $\|z\|$-score kích hoạt `DistributionShiftWarning` trong `Predictor._check_drift()`. |
| `latency_budget_ms` | `float` | `5.0` | `gt=0.0` | Ngân sách độ trễ suy luận (ms/row) theo RULE-2; được `pipeline.py` truyền xuống Phase 07 (`OOSBacktestRunner.run`) để nghiệm thu độ trễ. |
| `std_floor` | `float` | `1e-8` | `gt=0.0` | Giá trị sàn cho `train_std` trong `FeatureSchemaContract.from_train()` tránh chia cho 0 khi tính $z$-score. |
| `latency_repeats` | `int` | `200` | `ge=1` | Số lần lặp đo độ trễ suy luận của bundle; truyền xuống `OOSBacktestRunner.run` ở Phase 07. |

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.1. Biểu diễn ONNX cho Bộ tiền xử lý (`preprocessor.py` — v1.9)
Triển khai tại [`src/quantautoml/packaging/preprocessor.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/preprocessor.py), xuất đồ thị ONNX với **`_OPSET = 17`** và **`_IR_VERSION = 9`**.

`PreprocessorSpec` (định nghĩa tại [`src/quantautoml/common/types.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/types.py)) gồm 6 trường:
- `n_in: int` — số cột thô đầu vào `X[N, n_in]`.
- `final_idx: tuple[int, ...]` — chỉ số các cột giữ lại trong `X` thô ban đầu (cắt sớm ngay đầu đồ thị).
- `output_names: tuple[str, ...]` — tên cột đầu ra (`len == len(final_idx)`).
- `clip_bounds: tuple[tuple[int, float, float], ...] = ()` — bộ `(out_pos, lo, hi)` cho cột `numeric` bật `winsorize_quantiles`.
- `cat_remap: tuple[tuple[int, tuple[float, ...]], ...] = ()` — bộ `(out_pos, sorted_train_vals)` cho cột `categorical` để ánh xạ chính xác về `0..K-1`, còn `NaN`/`±Inf`/unseen category $\to$ `NaN`.
- `categorical_output_idx: tuple[int, ...] = ()` — các vị trí `out_pos` thuộc nhánh `categorical`.

Đồ thị ánh xạ `X: float32[N, n_in]` $\to$ `Xp: float32[N, len(final_idx)]` theo chuỗi **gather-first**:
1. **Sanitize live input:** `IsInf(X) -> is_inf` và `Where(is_inf, nan, X) -> Xc` (chốt an toàn `±Inf -> NaN` cho dữ liệu suy luận thực tế).
2. **Gather sớm:** `Gather(Xc, final_idx, axis=1) -> Xs` (hoặc xuất thẳng `Xp` nếu không có `clip_bounds` và không có `cat_remap`).
3. **Winsorize bảo toàn `NaN` (nếu `clip_bounds` khác rỗng):** dựng mảng hằng `clip_lo`, `clip_hi` (`[1, n_out]`, mặc định `−inf`/`+inf`), chạy `IsNaN(src) -> xs_nan`, `Min(src, clip_hi) -> X_hi`, `Max(X_hi, clip_lo) -> X_clip`, `Where(xs_nan, nan, X_clip) -> Xw` (hoặc `Xp` nếu không có `cat_remap`).
4. **Ánh xạ danh mục (nếu `cat_remap` khác rỗng):** với từng vị trí `pos in 0..n_out-1`, trích lát cột `Gather(src, pos_idx_pos, axis=1) -> col_pos`; nếu `pos` nằm trong `cat_remap`:
   - `Equal(col_pos, train_vals_pos) -> eq_pos` (khớp từng bit với `F1_cat.transform()`)
   - `Cast(eq_pos, INT64) -> eq_i64_pos`
   - `ReduceSum(eq_i64_pos, axes_1, keepdims=1) -> cnt_pos` (chuẩn Opset 17 với `axes_1 = int64([1])`)
   - `Greater(cnt_pos, 0) -> matched_pos`
   - `ArgMax(eq_i64_pos, axis=1, keepdims=1) -> argmax_pos`
   - `Cast(argmax_pos, FLOAT) -> code_pos`
   - `Where(matched_pos, code_pos, nan) -> out_pos`
   - Cuối cùng ghép lại bằng `Identity` (nếu `n_out == 1`) hoặc `Concat(out_cols, axis=1) -> Xp`.

*(Trường hợp biên `len(final_idx) == 0` xuất tensor rỗng `[N, 0]` hợp lệ. Khi bỏ qua Phase `02_features`, `identity_spec(dataset.feature_names)` trong `stages/packaging.py` đặt `final_idx = tuple(range(n_in))` không kèm `clip_bounds`/`cat_remap`.)*

Đồ thị được kiểm tra hợp lệ bằng `onnx.checker.check_model(model)` trước khi lưu. Hàm hỗ trợ `run_preprocessor_onnx(path, X)` chạy qua `CPUExecutionProvider` với mảng liên tục `np.float32`.

### 4.2. Chuyển đổi mô hình GBDT sang ONNX (`converters.py`)
Triển khai tại [`src/quantautoml/packaging/converters.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/converters.py#L17-L110) với **`_CONVERTER_OPSET = 15`** và **`_IR_VERSION = 9`**:

- Kiểm tra `model.estimator_ is not None` (nếu chưa fit $\to$ ném `ModelError`).
- Định tuyến theo `model.name`:
  - **`lightgbm`**: `onnxmltools.convert_lightgbm(estimator_, initial_types=[("X", FloatTensorType([None, n_features]))], zipmap=False, target_opset=15)`.
  - **`xgboost`**: `onnxmltools.convert_xgboost(estimator_, initial_types=[("X", FloatTensorType([None, n_features]))], target_opset=15)`.
  - **`catboost`**: xuất tạm bằng `estimator_.save_model(str(tmp), format="onnx")`, nạp lại qua `onnx.load`, xóa tệp `.catboost.tmp` trong khối `finally`.
  - Tên mô hình khác $\to$ ném `PackagingError`.
- **Chuẩn hóa I/O (`_normalize_io`):**
  1. Đổi tên đầu vào đầu tiên của graph thành `"X"` và cập nhật mọi tham chiếu trong các node.
  2. Tìm tensor xác suất `[N, C]` qua `_probabilities_tensor(graph)` (tensor đầu vào của node `ZipMap`, hoặc đầu ra tên `"probabilities"`; nếu không tìm thấy $\to$ ném `PackagingError`).
  3. Loại bỏ toàn bộ node `ZipMap`, đổi tên tensor xác suất thành `"probabilities"`.
  4. Ghi đè `graph.output` chỉ giữ duy nhất một `TensorValueInfo("probabilities", FLOAT, [None, None])`, xóa `graph.value_info`, đặt `m.ir_version = 9`.
  5. Xác thực qua `onnx.checker.check_model(onnx_model)` rồi lưu `model_{k}.onnx`.

### 4.3. Hợp đồng Schema & Thống kê Drift (`schema.py`)
Triển khai tại [`src/quantautoml/packaging/schema.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/schema.py#L16-L87):
- `FeatureSchemaContract.from_train(...)` nhận `x_train_model = run_preprocessor_onnx(pre_path, X_train_raw)`:
  - Tính `train_mean` và `train_std` bằng `np.nanmean` / `np.nanstd` ở độ chính xác `float64` (trả về toàn 0 nếu `X_model_train` có 0 dòng), khử `NaN`/`Inf` qua `np.nan_to_num`, và áp sàn `std = np.maximum(std, std_floor)`.
  - Xác định `is_binary` cho từng cột: `True` nếu cột có ít nhất một giá trị không `NaN` và mọi giá trị không `NaN` đều thuộc `{0.0, 1.0}` (ví dụ cột boolean hoặc biến categorical nhị phân). Các cột này bị loại khỏi kiểm tra drift.
- `check_input(X, names=None)` xác nhận `X` là mảng 2D, đúng `len(input_features)` cột, `dtype == np.float32`, và (nếu truyền `names`) khớp chính xác thứ tự tên cột; vi phạm sẽ ném `SchemaMismatchError`.

### 4.4. Kiểm định sai số số học (`validator.py` & `bundle.py`)
Triển khai tại [`src/quantautoml/packaging/validator.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/validator.py#L11-L31) và [`src/quantautoml/packaging/bundle.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/bundle.py#L126-L158):
1. `_python_reference(...)` tính đầu ra tham chiếu trên `X_val_model` theo đúng thứ tự của pipeline huấn luyện:
   - Lấy `predict_proba(X_val_model)` từ từng ứng viên.
   - Binary: `score = sum(w * p[:, 1])` $\to$ hiệu chuẩn `p1 = calibrator.calibrate(score)` $\to$ ghép `[1 - p1, p1]` (`float32`).
   - Multiclass: `combined = sum(w * p)` $\to$ `calibrator.calibrate(combined)` (`float32`).
2. Nạp `predictor.py` vừa xuất qua [`load_predictor()`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/predictor_loader.py#L13-L25) (tạm đặt `sys.dont_write_bytecode = True` để không tạo `__pycache__` trong bundle) và chạy `predictor.predict_proba(X_val_raw)` (tắt cảnh báo drift trong lúc kiểm tra độ chính xác).
3. `validate_numerical_precision(reference, got, tol=cfg.precision_tol)`:
   - Kiểm tra cả hai mảng đều là `np.float32`, cùng `shape`, và không chứa `NaN`/`Inf` (mảng rỗng trả `0.0`).
   - Tính `diff = float(np.max(np.abs(y_py.astype(np.float64) - y_onnx.astype(np.float64))))`.
   - Nếu không thỏa `diff < tol`: ném `PrecisionValidationError`, chặn việc phát hành bundle.

### 4.5. Engine suy luận độc lập (`templates/predictor_template.py`)
Triển khai tại [`src/quantautoml/packaging/templates/predictor_template.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/templates/predictor_template.py#L1-L78):
- **Cấu hình ONNX Runtime:** `_session(path)` đặt `intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `providers = ["CPUExecutionProvider"]` để suy luận đơn luồng ổn định, độ trễ thấp.
- **`Predictor.__init__(bundle_dir, *, warn_on_drift=True)`:** Đọc `ensemble_meta.json`, `features_schema.json`, khởi tạo phiên cho `preprocessor.onnx` và từng `model_k.onnx`, kẹp nhiệt độ `self._temp = max(float(meta["temperature"]), 1e-4)`, khởi tạo `self.last_drift_report = None`.
- **`Predictor.predict_proba(X, names=None)`:**
  1. Kiểm tra `names` (nếu có), `X.ndim == 2`, `X.shape[1] == self._n_in`, `X.dtype == np.float32` (sai ném `ValueError`).
  2. Chạy `xp = self._pre.run(None, {"X": np.ascontiguousarray(X)})[0]`.
  3. Gọi `_check_drift(xp)`: tính $z = (xp - \mu_{\text{train}}) / \sigma_{\text{train}}$ trên các cột không phải nhị phân (`~is_binary`), ghi bản tóm tắt có cấu trúc vào `self.last_drift_report` (`drift_z_threshold`, `n_rows`, `n_features_checked`, `n_features_exceeded`, `n_features_mean_shifted`, `top_shifted_features` gồm top 10 đặc trưng với `mean_z_shift`, `exceed_ratio`, `max_abs_z`). Chỉ phát `DistributionShiftWarning` khi `warn_on_drift=True` (các runner `06_execution` và `07_backtest` tắt cảnh báo console bằng `warn_on_drift=False` và ghi `distribution_shift` vào báo cáo JSON).
  4. Chạy từng model ONNX lấy tensor `"probabilities"`.
  5. Tổ hợp trọng số và áp dụng Temperature Scaling (cùng công thức clip $10^{-7}$ và logit/softmax như `TemperatureCalibrator`), trả về mảng `[N, C]` kiểu `np.float32`.
- **`Predictor.predict(X, names=None)`:**
  - Gọi `predict_proba(X, names)`.
  - Binary: trả về `proba[:, 1]`.
  - Multiclass: trả về giá trị kỳ vọng `(proba @ self._classes).astype(np.float32)`.

---

## 5. Data Contracts & Artifacts

### 5.1. Cấu trúc thư mục Bundle (`runs/<run>/05_packaging/bundle/`)

| Tệp trong bundle | Mô tả & Schema |
| :--- | :--- |
| `preprocessor.onnx` | Đồ thị ONNX (opset 17, IR 9) biến đổi `X[N, n_in]` $\to$ `Xp[N, n_model]`. |
| `model_0.onnx`, ..., `model_{K-1}.onnx` | Các mô hình GBDT chuẩn hóa ONNX (opset 15, IR 9): `X` $\to$ `probabilities`. |
| `features_schema.json` | JSON serialize của `FeatureSchemaContract`. |
| `ensemble_meta.json` | Metadata suy luận: `task_type`, `classes`, `models`, `weights`, `temperature`, `drift_z_threshold`. |
| `predictor.py` | Bản sao độc lập của `templates/predictor_template.py` (~78 dòng). |
| `bundle_manifest.json` | JSON serialize của `BundleManifest`. |

### 5.2. Pydantic Schemas

**`FeatureSchemaContract`** (`features_schema.json`, `frozen=True, extra="forbid"`):
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `input_features` | `list[str]` | Danh sách tên cột đầu vào thô theo đúng thứ tự. |
| `model_features` | `list[str]` | Danh sách tên cột sau `preprocessor.onnx`. |
| `dtype` | `Literal["float32"]` | Luôn là `"float32"`. |
| `train_mean` | `list[float]` | Trung bình từng `model_feature` trên `Train`. |
| `train_std` | `list[float]` | Độ lệch chuẩn từng `model_feature` trên `Train` (đã áp `std_floor`). |
| `is_binary` | `list[bool]` | Cờ nhận diện cột 0/1 (loại trừ khỏi cảnh báo drift). |
| `task_type` | `str` | Giá trị `TaskType.value`. |
| `classes` | `list[int] \| None` | Danh sách nhãn lớp theo thứ tự từ mô hình đã fit. |

**`BundleManifest`** (`bundle_manifest.json`, `frozen=True`):
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `files` | `list[str]` | Danh sách tên tệp đã sắp xếp trong bundle (chụp trước khi ghi `bundle_manifest.json`). |
| `max_abs_diff` | `float` | Sai số lớn nhất $\max \|\hat{y}_{\text{py}} - \hat{y}_{\text{onnx}}\|$ đo được trên `Val`. |
| `n_models` | `int` | Số lượng mô hình `model_k.onnx` trong bundle. |
| `task_type` | `str` | Giá trị `TaskType.value`. |

**`00_run_manifest.json`:** Ghi nhận `"phase": "05_packaging"`, `"status": "completed" | "skipped"`, và `artifacts: {"bundle_dir": "05_packaging/bundle", "bundle_manifest": "05_packaging/bundle/bundle_manifest.json"}`.

---

## 6. Invariants, Hard Gates & Exceptions

| Quy tắc | Yêu cầu bất biến | Cách thực thi trong mã nguồn |
| :--- | :--- | :--- |
| **RULE-1** | Zero Look-Ahead Leakage | Thống kê `train_mean`/`train_std`/`is_binary` chỉ tính từ `split.train.X`. `split.val` chỉ dùng để đối chiếu sai số số học; `split.oos` hoàn toàn không được truyền vào `ONNXBundleExporter`. |
| Thiết kế | Numerical Precision Contract | Toàn bộ đầu vào/đầu ra ở chuẩn `np.float32`. `validate_numerical_precision()` bắt buộc $\max \|\hat{y}_{\text{py}} - \hat{y}_{\text{onnx}}\| < \text{precision\_tol}$ ($10^{-4}$); vi phạm sẽ ném `PrecisionValidationError` và hủy xuất bundle nhờ cơ chế atomic build. |
| **RULE-2** | Decoupled Inference Engine | `predictor.py` chỉ import `json`, `warnings`, `pathlib`, `numpy`, `onnxruntime` — tuyệt đối không import `quantautoml`, `lightgbm`, `xgboost`, `catboost`, `sklearn`, `optuna` hay `torch`. Độ trễ $< 5.0\text{ ms/row}$ (`latency_budget_ms`) được nghiệm thu ở Phase 07. |

### Ngoại lệ (Exceptions)
Định nghĩa tại [`src/quantautoml/common/exceptions.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/exceptions.py#L48-L58):
- `PackagingError(QuantAutoMLError)`: Lỗi đóng gói chung (lệch số `candidates` và `ensemble.weights`, không có converter cho tên mô hình, graph ONNX thiếu đầu ra `probabilities`, không load được `predictor.py`).
- `PrecisionValidationError(PackagingError)`:  (sai `dtype`, lệch `shape`, chứa `NaN`/`Inf`, hoặc `max_abs_diff >= tol`).
- `SchemaMismatchError(PackagingError)`: Vi phạm hợp đồng `features_schema.json` (sai số cột, sai `dtype`, sai tên/thứ tự cột).
- `ModelError(QuantAutoMLError)`: Cố gắng export ứng viên chưa được `fit()` (`estimator_ is None`).
- `DistributionShiftWarning(UserWarning)`: Cảnh báo runtime trong `predictor.py` khi có đặc trưng liên tục vượt ngưỡng $|z| > \text{drift\_z\_threshold}$ (không làm dừng suy luận).

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### Mã nguồn chính
| Tệp | Trách nhiệm |
| :--- | :--- |
| [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py#L168-L173) | Schema cấu hình `PackagingConfig`. |
| [`src/quantautoml/packaging/bundle.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/bundle.py) | `ONNXBundleExporter`, `BundleManifest`, `_python_reference`, cơ chế atomic build. |
| [`src/quantautoml/packaging/converters.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/converters.py) | `export_candidate_onnx()` cho LightGBM/XGBoost/CatBoost và `_normalize_io()`. |
| [`src/quantautoml/packaging/preprocessor.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/preprocessor.py) | `build_preprocessor_onnx()`, `run_preprocessor_onnx()`. |
| [`src/quantautoml/packaging/schema.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/schema.py) | `FeatureSchemaContract` (`from_train`, `check_input`, JSON serialization). |
| [`src/quantautoml/packaging/validator.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/validator.py) | `validate_numerical_precision()` . |
| [`src/quantautoml/packaging/predictor_loader.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/predictor_loader.py) | `load_predictor()` nạp `predictor.py` mà không sinh `__pycache__`. |
| [`src/quantautoml/packaging/templates/predictor_template.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/templates/predictor_template.py) | Mã nguồn `Predictor` siêu nhẹ và `DistributionShiftWarning` (RULE-2). |
| [`src/quantautoml/packaging/__init__.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/packaging/__init__.py) | Public exports của package `quantautoml.packaging`. |
| [`src/quantautoml/pipeline.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py#L312-L378) | Điều phối Phase `05_packaging`, `refit_on_train_cal`, `_identity_spec`, `_model_classes`. |

### Bộ kiểm thử (Tests)
| Tệp kiểm thử | Phạm vi kiểm chứng |
| :--- | :--- |
| [`tests/unit/test_packaging_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_packaging_config.py) | Validation của `PackagingConfig`. |
| [`tests/unit/test_preprocessor_spec.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_preprocessor_spec.py) | Sinh `PreprocessorSpec` từ `FeatureFunnel`. |
| [`tests/unit/test_preprocessor_onnx.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_preprocessor_onnx.py) | Đồ thị `preprocessor.onnx` khớp chính xác `FeatureFunnel.transform`. |
| [`tests/unit/test_packaging_converters.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_packaging_converters.py) | Chuyển đổi LightGBM/XGBoost/CatBoost và chuẩn hóa I/O không ZipMap. |
| [`tests/unit/test_packaging_schema.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_packaging_schema.py) | `FeatureSchemaContract`, `std_floor`, `is_binary`, `check_input`. |
| [`tests/unit/test_packaging_validator.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_packaging_validator.py) | `validate_numerical_precision()` và `PrecisionValidationError`. |
| [`tests/unit/test_predictor_template.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_predictor_template.py) | `Predictor` độc lập (RULE-2), `DistributionShiftWarning`, Binary & Multiclass. |
| [`tests/unit/test_packaging_bundle.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_packaging_bundle.py) | `ONNXBundleExporter`, atomic export, `BundleManifest`. |
| [`tests/unit/test_pipeline_packaging.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_pipeline_packaging.py) | Tích hợp Phase `05_packaging` trong `run_pipeline()` và `refit_on_train_cal`. |
| [`tests/integration/test_zero_leakage_packaging.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_zero_leakage_packaging.py) | Kiểm thử tích hợp Zero Leakage (RULE-1) cho đóng gói bundle. |

---

## 8. Bổ sung v1.1 (Factorized Multi-Head ONNX & `predict_class()`)

- **Đóng gói Multi-Head Factorized (`bundle.py`):** Khi mô hình là `FactorizedGBDCandidate`, `ONNXBundleExporter` xuất cặp đồ thị `model_{i}_dir.onnx` và `model_{i}_regime.onnx`, lưu metadata ánh xạ đầu ra vào `ensemble_meta.json`, và kiểm định sai số số học `max_abs_diff < 1e-4` trên toàn bộ đường suy luận hợp nhất.
- **Hàm `predict_class()` trong `predictor_template.py`:** Bổ sung `Predictor.predict_class(X) -> np.ndarray[int32]` áp dụng `class_multipliers` (nếu có) thuần `numpy + onnxruntime` (đảm bảo RULE-2).
- **Kiểm thử bổ sung:** [`tests/unit/test_factorized_packaging.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_factorized_packaging.py).

---

## 9. Bổ sung v1.4 (Per-Head ONNX Column Routing cho `dual_gbdt`)

- **Một `preprocessor.onnx` dùng chung + định tuyến lát cắt theo từng đầu (`bundle.py`):**
  - `preprocessor.onnx` giữ nguyên 1 tệp duy nhất (xuất `N_union` cột sau tiền xử lý và node `Clip` nếu có `winsorize_quantiles`).
  - Với mỗi `FactorizedGBDCandidate`, `ONNXBundleExporter` đọc `regime_feature_idx_` và `direction_feature_idx_`, xuất `model_{k}_regime.onnx` với đúng `n_reg = len(reg_idx)` đầu vào (hoặc `n_model_feats` nếu `None`) và `model_{k}_dir.onnx` với đúng `n_dir = len(dir_idx)` đầu vào (hoặc `n_model_feats` nếu `None`).
  - Mỗi mục trong `ensemble_meta.json["factorized_models"]` bổ sung thêm 2 khóa:
    - `"regime_feature_indices": list[int] | None`
    - `"direction_feature_indices": list[int] | None`
  - Cổng kiểm định độ chính xác `validate_numerical_precision(reference, got, tol=precision_tol)` chạy trên toàn chuỗi `X_val_raw -> preprocessor.onnx -> slice -> model_k_{regime,dir}.onnx` đảm bảo $\max |\hat{y}_{\text{py}} - \hat{y}_{\text{onnx}}| < 10^{-4}$.
- **Suy luận độc lập thuần NumPy + ONNX Runtime (`predictor_template.py`, RULE-2):**
  - `Predictor.__init__` đọc `entry.get("regime_feature_indices")` và `entry.get("direction_feature_indices")` sang `np.ndarray[intp]` hoặc `None` (tương thích ngược 100% với bundle cũ không có 2 khóa này).
  - Trong `_run_factorized_model`, đầu Regime nhận `xp_reg = np.ascontiguousarray(xp[:, reg_idx])` và đầu Direction nhận `xp_dir = np.ascontiguousarray(xp[:, dir_idx])` (hoặc toàn bộ `xp` khi `None`), không thêm bất kỳ dependency ngoài nào.
- **Kiểm thử hợp đồng:** `tests/unit/test_dual_head_contracts.py`.
