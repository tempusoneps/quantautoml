# Đặc tả Kỹ thuật: Giai đoạn 1 — Nạp Dữ liệu, Suy luận Bài toán & Phân chia Chuỗi thời gian (Ingestion & Adaptive Temporal Split)

---

## 1. Tổng quan & Phạm vi (Overview & Scope)

Giai đoạn 1 (`01_data`) là cổng đầu vào bắt buộc của toàn bộ **Quant AutoML Pipeline**, đảm nhiệm ba trách nhiệm cốt lõi theo đúng nguyên tắc Single Responsibility:

1. **Nạp & Chuẩn hóa Dữ liệu (`DataIngestion`):** Đọc tệp đặc trưng (`.parquet` / `.csv`) và tệp nhãn tùy chọn, cắt theo khoảng thời gian `[date_from, date_to]`, đồng bộ toàn bộ dấu thời gian về **UTC độ phân giải microsecond (`datetime64[us]`)**, mã hóa cột kiểu `Boolean` / `String` / `Categorical` / `Enum`, căn chỉnh inner-join theo timestamp, suy xuất các cột lợi suất tương lai (`fwd_ret_h`) còn thiếu cho phễu đặc trưng, kiểm tra tính toàn vẹn của `horizon_h` so với chuỗi `NaN` cuối bảng, và ép kiểu ma trận đặc trưng về `np.float32` (kiểm soát tràn số).
2. **Suy luận Bài toán (`infer_task_type`):** Tự động phân loại bài toán thành `BINARY_CLASSIFICATION`, `MULTICLASS_CLASSIFICATION` (tối đa `MAX_CLASSES = 10` lớp), hoặc `UNSUPERVISED` (khi không có nhãn), đồng thời mã hóa nhãn thành mã lớp liên tiếp `0..K-1` (`np.int32`) và gán mã `UNLABELED = -1` cho các dòng khuyết nhãn giữa chuỗi.
3. **Phân chia Chuỗi thời gian Thích ứng (`AdaptiveTimeSeriesSplitter`):** Phân chia dữ liệu theo đúng thứ tự thời gian (tuyệt đối không xáo trộn) giữa chế độ **Static 5-Way** (khi $N \ge 10{,}000$) và **OOF-Assisted** (khi $500 \le N < 10{,}000$), chèn khoảng đệm **Purging & Embargo** đúng bằng `horizon_h` dòng tại mọi ranh giới phân đoạn, và tự động kiểm định các bất biến chống rò rỉ (`verify_split`).

---

## 2. Luồng dữ liệu (Data Flow)

```mermaid
flowchart TD
    Cfg["config.toml\n(DataConfig, LabelsConfig, SplitConfig)"] --> LoadCfg["load_config() -> PipelineConfig"]
    LoadCfg --> ReadFeat["DataIngestion._read_frame(features_path)\nUTC + datetime64[us] + monotonic check"]
    ReadFeat --> SliceFeat["_slice_date_range(date_from, date_to)"]
    SliceFeat --> EncFeat["_encode_features()\nBool->Int8->f32, Str/Cat->Ordinal->f32"]

    LoadCfg --> HasLbl{"labels_path != None?"}
    HasLbl -- "Có" --> ReadLbl["_read_frame(labels_path) +\n_slice_date_range()"]
    ReadLbl --> IgnoreOther["ignore_other_columns?\nselect [ts_col, selected]"]
    IgnoreOther --> Join["Inner Join on ts_col\nCheck match_ratio >= min_match_ratio"]
    EncFeat --> Join

    HasLbl -- "Không" --> Unsup["joined = features\nselected = None"]
    EncFeat --> Unsup

    Join --> CastF32["Cast features -> float32\nCheck float64->float32 overflow"]
    Unsup --> CastF32

    CastF32 --> MapLbl["_extract_selected_label() +\n_apply_mapping() (giữ nguyên trailing NaN)"]
    MapLbl --> DeriveFwd{"cfg.features != None?"}
    DeriveFwd -- "Có" --> FwdRet["_derive_forward_returns()\nfwd_ret_h = price[t+h]/price[t] - 1"]
    DeriveFwd -- "Không" --> TrailCheck
    FwdRet --> TrailCheck["Kiểm tra max_trailing_nan <= horizon_h\nCắt n_drop = trailing[selected] dòng cuối"]

    TrailCheck --> SanitizeInf["Đếm n_inf rồi thay ±Inf -> NaN\n(đếm n_nan sau khi thay)"]
    SanitizeInf --> TaskInf["infer_task_type(y_raw)\nBinary / Multiclass / Unsupervised"]
    TaskInf --> DS["Dataset\n(X: f32, y: i32, labels_aux: f32, timestamps)"]

    DS --> SplitMode{"N >= 10,000?"}
    SplitMode -- "Có (STATIC_5WAY)" --> Static5["Chia theo static_ratios\ntrain | cal_a | cal_b | val | oos\nPurge horizon_h giữa mọi ranh giới"]
    SplitMode -- "Không (500 <= N < 10,000)" --> OOF["Chia 80 / 10 / 10\ntrain | val | oos\n+ 5 Expanding OOF Folds trên train"]

    Static5 --> Verify["verify_split(result, horizon_h)\nDataLeakageError nếu vi phạm"]
    OOF --> Verify
    Verify --> Out["Artifacts trong runs/<run>/01_data/\n(JSON reports + segments/*.npz)"]
```

---

## 3. Cấu hình (Configuration Contract)

Toàn bộ cấu hình được nạp qua `load_config()` từ tệp TOML và xác thực bằng Pydantic v2 với `ConfigDict(frozen=True, extra="forbid")` (`_Strict` trong `src/quantautoml/common/config.py`).

### 3.1. `[data]` (`DataConfig`)

| Khóa cấu hình | Kiểu dữ liệu | Giá trị mặc định | Ràng buộc & Ghi chú |
| :--- | :--- | :--- | :--- |
| `features_path` | `Path` | *(Bắt buộc)* | Đường dẫn tệp đặc trưng (`.parquet` hoặc `.csv`). |
| `labels_path` | `Path \| None` | `None` | Đường dẫn tệp nhãn (`.parquet` hoặc `.csv`). Bỏ trống nếu chạy chế độ `UNSUPERVISED`. |
| `timestamp_col` | `str` | `"timestamp"` | Tên cột thời gian chung cho cả tệp đặc trưng và tệp nhãn. |
| `min_match_ratio` | `float` | `0.95` | `0.0 < min_match_ratio <= 1.0`. Tỷ lệ khớp tối thiểu khi inner-join: `n_joined / min(n_feature_rows, n_label_rows)`. |
| `date_from` | `str \| None` | `None` | Mốc bắt đầu bao gồm (`>=`), chuẩn ISO-8601. Chuỗi chỉ gồm ngày `YYYY-MM-DD` được hiểu là `00:00:00+00:00`; datetime naive được mặc định UTC. |
| `date_to` | `str \| None` | `None` | Mốc kết thúc bao gồm (`<=`), chuẩn ISO-8601. Chuỗi chỉ gồm ngày `YYYY-MM-DD` được hiểu là `23:59:59.999999+00:00`. Phải thỏa `date_from <= date_to`. |

### 3.2. `[labels]` (`LabelsConfig`)

| Khóa cấu hình | Kiểu dữ liệu | Giá trị mặc định | Ràng buộc & Ghi chú |
| :--- | :--- | :--- | :--- |
| `selected` | `str \| None` | `None` | Tên cột nhãn mục tiêu. Bắt buộc có khi `data.labels_path` được thiết lập; ngược lại phải là `None` (`PipelineConfig._labels_consistency`). |
| `ignore_other_columns` | `bool` | `False` | `True`: chỉ giữ lại `[timestamp_col, selected]` từ tệp nhãn, bỏ qua các cột nhãn còn lại (không kiểm tra kiểu số và không đưa vào `labels_aux`). |
| `mapping` | `dict[str, float] \| None` | `None` | Ánh xạ nhãn chuỗi sang số có hướng (VD: `{"Long": 1, "Short": -1, "None": 0, "NaN": 0}`). Nếu đặt, không được rỗng và mọi giá trị phải hữu hạn (`math.isfinite`). |

### 3.3. `[split]` (`SplitConfig`)

| Khóa cấu hình | Kiểu dữ liệu | Giá trị mặc định | Ràng buộc & Ghi chú |
| :--- | :--- | :--- | :--- |
| `horizon_h` | `int` | *(Bắt buộc)* | `horizon_h >= 1`. Số nến (bars) dùng cho Purging & Embargo giữa mọi phân đoạn và giữa các fold OOF. Phải $\ge$ `max_trailing_nan` của mọi cột nhãn và `ic_horizons`. |
| `static_ratios` | `tuple[int, int, int, int, int]` | `(60, 10, 10, 10, 10)` | Tỷ lệ phần trăm 5 phân đoạn `[train, cal_a, cal_b, val, oos]` khi ở chế độ `STATIC_5WAY`. Mọi phần tử phải `> 0` và có tổng đúng bằng `100`. *(Lưu ý: `scripts/generate_config.py` sinh mặc định `[75, 5, 5, 5, 10]` và `horizon_h = 52`.)* |

---

## 4. Chi tiết thuật toán & Xử lý (Algorithm & Implementation Details)

### 4.1. Đọc tệp, chuẩn hóa Timestamp & Cắt khoảng thời gian (`DataIngestion`)

1. **Đọc tệp (`_read_frame`):**
   - Hỗ trợ `.parquet` (`pl.read_parquet`) và `.csv` (`pl.read_csv(..., try_parse_dates=True)`). Định dạng khác ném `InvalidDataError`.
   - Kiểm tra `timestamp_col` tồn tại và bảng không rỗng (`df.height > 0`).
   - Nếu cột timestamp có kiểu `pl.Date`, ép về `pl.Datetime("ns")`. Nếu không phải `pl.Datetime` -> `InvalidDataError`.
   - **Chuẩn hóa múi giờ & độ phân giải:** Nếu `time_zone is None` (naive), gọi `dt.replace_time_zone("UTC")` và đánh dấu `source_timezone = "naive"`, `naive_utc_assumed = True`; ngược lại gọi `dt.convert_time_zone("UTC")`. Lưu `timestamp_original_time_unit`, sau đó ép tất cả về đơn vị `"us"` (`datetime64[us]`); đánh dấu `timestamp_precision_normalized = True` nếu bất kỳ tệp nào không có đơn vị gốc `"us"`.
   - **Kiểm tra đơn điệu nghiêm ngặt:** Ném `TimestampAlignmentError` nếu tồn tại giá trị `null`, trùng lặp (`values[1:] == values[:-1]`), hoặc không tăng nghiêm ngặt (`values[1:] < values[:-1]`).
2. **Cắt khoảng thời gian (`_slice_date_range`):**
   - Áp dụng độc lập lên cả `features` và `labels` ngay sau khi đọc bằng `parse_iso_bound`. Nếu sau khi lọc còn 0 dòng -> `InvalidDataError`.
3. **Mã hóa Đặc trưng (`_encode_features`):**
   - `pl.Boolean` $\to$ `Int8` $\to$ `Float32` (ghi tên cột vào `bool_columns_cast`).
   - `pl.String`, `pl.Categorical`, `pl.Enum` $\to$ sắp xếp các giá trị duy nhất khác null theo thứ tự bảng chữ cái (alphabetical), gán mã nguyên `0, 1, ...` (`replace_strict(..., default=None)`), ép `Float32` (ghi bảng ánh xạ vào `string_columns_encoded`).
   - Toàn bộ cột đặc trưng sau bước này bắt buộc phải là kiểu số (`_require_numeric`).
4. **Ghép bảng (Inner Join) & Kiểm tra Tràn số `float32`:**
   - Khi `labels_path` khác `None`: kiểm tra không có cột trùng tên giữa features và labels; kiểm tra `selected` có trong `label_cols`; kiểm tra các cột nhãn khác (`c != selected`) phải là kiểu số (trừ khi `ignore_other_columns=True`).
   - Thực hiện `features.join(labels, on=ts_col, how="inner", maintain_order="left")`. Nếu `n_joined == 0` hoặc `n_joined / min(n_feature_rows, n_label_rows) < min_match_ratio` -> `TimestampAlignmentError`.
   - Đọc đặc trưng sang `float64` (`x64`) rồi ép sang `float32` (`x32`). Nếu `np.any(np.isfinite(x64) & ~np.isfinite(x32))` -> ném `InvalidDataError` (chặn tràn số sang `±inf`).

### 4.2. Ánh xạ Nhãn, Suy xuất Lợi suất Tương lai & Xử lý Trailing NaN

1. **Trích xuất & Ánh xạ nhãn (`_extract_selected_label`, `_apply_mapping`):**
   - Cột nhãn mục tiêu hỗ trợ kiểu số, `Boolean` (ép sang `float64`), hoặc chuỗi (`String`/`Categorical`/`Enum` đọc về mảng `object`).
   - Bộ khóa đại diện cho giá trị khuyết: `_NULL_MAPPING_KEYS = ("NaN", "nan", "NAN", "", "None", "null", "NULL")`.
   - **Bảo toàn Trailing NaN:** Tính `n_trailing` ở cuối chuỗi nhãn và `keep_end = size - n_trailing`. Các giá trị null ở giữa chuỗi (`i < keep_end`) được điền bằng giá trị ứng với null-key đầu tiên tìm thấy trong `mapping`; các giá trị null ở đuôi (`i >= keep_end`) **luôn giữ nguyên là `NaN`** để bước kiểm tra và cắt đuôi `horizon_h` hoạt động chính xác.
   - Với nhãn kiểu số: chỉ chấp nhận `mapping` chỉ chứa các khóa thuộc `_NULL_MAPPING_KEYS` (dùng để điền mid-series `NaN`); nếu có khóa khác -> `InvalidDataError`.
   - Với nhãn kiểu chuỗi: mọi giá trị không null xuất hiện trong cột bắt buộc phải có mặt trong `mapping` (nếu thiếu -> `InvalidDataError`).
2. **Suy xuất Lợi suất Tương lai (`_derive_forward_returns`):**
   - Chỉ chạy khi `cfg.features is not None` và `selected is not None`.
   - Với mỗi cặp `(h, col_name)` trong `cfg.features.ic_horizons` mà `col_name` chưa có trong `label_arrays` và `col_name != selected`: sử dụng cột `cfg.features.price_col` (mặc định `"Close"`) từ `x64` để tính:
     $$\text{fwd\_ret}_h[t] = \begin{cases} \dfrac{\text{price}[t + h]}{\text{price}[t]} - 1, & \text{nếu } t < N - h \text{ và } \text{price}[t + h] > 0 \text{ và } \text{price}[t] > 0 \\ \text{NaN}, & \text{ngược lại} \end{cases}$$
   - Nếu `price_col` không tồn tại trong `feature_cols` -> `InvalidDataError`.
3. **Kiểm tra, Cắt Trailing NaN & Khử `±Inf -> NaN` (v1.9):**
   - Tính số `NaN` liên tiếp ở cuối mảng (`_trailing_nan`) cho mọi cột trong `label_arrays` (gồm `selected`, các cột nhãn phụ và các cột `fwd_ret_h` vừa suy xuất).
   - Nếu `max_trailing > horizon_h` -> ném `InvalidDataError` yêu cầu đặt `horizon_h >= max_trailing`.
   - Cắt bỏ `n_drop = trailing[selected]` dòng cuối của `x32`, `timestamps`, `y_raw`, và `labels_aux` (`keep = n_joined - n_drop`; nếu `keep <= 0` -> `InvalidDataError`). Toàn bộ `labels_aux` được ép về `np.float32`.
   - **Khử `±Inf -> NaN` ngay tại Ingestion:** Đếm `n_inf = int(np.isinf(x32).sum())` **trước** khi thay thế để giữ nguyên thống kê dữ liệu thô trong `IngestionReport`, sau đó (nếu `n_inf > 0`) thay toàn bộ `±Inf` thành `np.nan` ngay trên `x32` (`np.where(np.isinf(x32), np.nan, x32).astype(np.float32, copy=False)`). Trường `n_nan = int(np.isnan(x32).sum())` được đếm **sau** bước thay thế này để phản ánh chính xác tổng số ô khuyết đi vào Phase `02_features`. Do đó `Dataset.X` xuất ra từ Phase `01_data` luôn sạch `±Inf`.

### 4.3. Suy luận Bài toán (`infer_task_type`)

Hàm `infer_task_type(y)` trong `src/quantautoml/data/task_inference.py`:

- `y is None` $\implies$ `TaskType.UNSUPERVISED`, `classes = None`, `y = None`.
- Mảng rỗng $\implies$ `InvalidDataError`.
- Với nhãn chuỗi (`dtype.kind in "USO"`): phần tử `None` bị coi là khuyết (`missing`); các giá trị còn lại ép về `str`.
- Với nhãn số: `np.isnan` bị coi là khuyết; nếu tồn tại `±Inf` $\implies$ `InvalidDataError`.
- Tập lớp duy nhất `classes = np.unique(present)` với `n_classes = classes.size`:
  - `n_classes < 2` $\implies$ `InvalidDataError` (chỉ có 1 lớp).
  - `n_classes > MAX_CLASSES (10)` $\implies$ `InvalidDataError` (không hỗ trợ nhãn hồi quy liên tục).
  - Nếu nhãn số và `n_classes > 2` nhưng không phải toàn số nguyên (`classes == np.round(classes)`) $\implies$ `InvalidDataError`.
- Mã hóa kết quả `codes` (`np.int32`): khởi tạo bằng `UNLABELED = -1`, sau đó gán `codes[~missing] = np.searchsorted(classes, present)` trong khoảng `0..K-1`.
- `n_classes == 2` $\implies$ `TaskType.BINARY_CLASSIFICATION`; `3 <= n_classes <= 10` $\implies$ `TaskType.MULTICLASS_CLASSIFICATION`.

### 4.4. Phân chia Chuỗi thời gian Thích ứng (`AdaptiveTimeSeriesSplitter`)

Các hằng số trong `src/quantautoml/data/splitter.py`:
- `MIN_ROWS = 500`
- `STATIC_MIN_ROWS = 10_000`
- `OOF_N_FOLDS = 5`
- `DEFAULT_STATIC_RATIOS = (60, 10, 10, 10, 10)`

Quy trình chia (`split(dataset, horizon_h)`):
1. Kiểm tra `horizon_h >= 1` và `n >= MIN_ROWS (500)` (nếu vi phạm -> `InvalidDataError`).
2. **Chọn chế độ phân chia:**
   - $N \ge 10{,}000 \implies$ `SplitMode.STATIC_5WAY`, sử dụng kế hoạch tích lũy xây dựng từ `static_ratios` cho 5 phân đoạn `("train", "cal_a", "cal_b", "val", "oos")`.
   - $500 \le N < 10{,}000 \implies$ `SplitMode.OOF_ASSISTED`, sử dụng kế hoạch cố định `_OOF_PLAN = (("train", 80), ("val", 90), ("oos", 100))` (`cal_a = cal_b = None`).
3. **Tính ranh giới & Purging:**
   - Với phân đoạn thứ $i$ có tỷ lệ tích lũy `cum_pct`:
     $$\text{cut}_i = \left\lfloor \frac{N \cdot \text{cum\_pct} + 50}{100} \right\rfloor, \quad \text{start}_i = \begin{cases} 0, & i = 0 \\ \text{cut}_{i-1} + h, & i > 0 \end{cases}$$
   - Nếu $\text{cut}_i - \text{start}_i \le 0$ $\implies$ `InvalidDataError`.
   - Khoảng đệm bị loại bỏ đúng bằng `horizon_h` dòng tại đầu mỗi phân đoạn sau `train`, đảm bảo nhãn hướng tương lai $h$ nến của phân đoạn trước không thể chạm vào phân đoạn sau.
4. **Sinh Expanding Walk-Forward OOF Folds (chỉ khi `OOF_ASSISTED`):**
   - Chia đoạn `train` có độ dài `train_end` thành `n_blocks = OOF_N_FOLDS + 1 = 6` khối với biên:
     $$\text{edges}_j = \left\lfloor \frac{2 \cdot \text{train\_end} \cdot j + 6}{12} \right\rfloor, \quad j = 0, 1, \dots, 6$$
   - Fold $k \in \{0, 1, 2, 3, 4\}$: tập train nội bộ là `[0, edges[k+1])`, tập validation nội bộ là `[edges[k+1] + h, edges[k+2])`. Nếu tập validation rỗng -> `InvalidDataError`.
5. **Kiểm định hậu phân chia (`verify_split`):** Tự động chạy ở cuối `split()` và ném `DataLeakageError` nếu bất kỳ bất biến thời gian / purging nào bị vi phạm.

---

## 5. Data Contracts & Artifacts

### 5.1. Data Contracts trong bộ nhớ (`src/quantautoml/common/types.py`)

- `TaskType(str, Enum)`: `BINARY_CLASSIFICATION`, `MULTICLASS_CLASSIFICATION`, `UNSUPERVISED`.
- `SplitMode(str, Enum)`: `STATIC_5WAY`, `OOF_ASSISTED`.
- `IngestionReport`: lưu toàn bộ thống kê nạp (`n_feature_rows`, `n_label_rows`, `n_joined_rows`, `n_unmatched_dropped`, `n_trailing_label_nan_dropped`, `source_timezone`, `naive_utc_assumed`, `n_features`, `n_nan`, `n_inf`, `t_min`, `t_max`, `label_nan_counts`, `max_trailing_nan`, `horizon_h`, `timestamp_precision_normalized`, `timestamp_original_time_unit`, `bool_columns_cast`, `string_columns_encoded`, `mid_nan_count`, `date_from`, `date_to`).
- `Dataset`: `X: NDArray[float32]`, `y: NDArray[int32] | None`, `labels_aux: dict[str, NDArray[float32]]`, `timestamps: NDArray[datetime64]`, `feature_names: tuple[str, ...]`, `selected_label: str | None`, `report: IngestionReport`, `task_type: TaskType | None`, `classes_: NDArray[generic] | None`.
- `Segment`: `X: NDArray[float32]`, `y: NDArray[int32] | None`, `labels_aux: dict[str, NDArray[float32]]`, `timestamps: NDArray[datetime64]`, `index: NDArray[int64]`.
- `SegmentSummary`: `name`, `n_rows`, `t_start`, `t_end`, `rows_dropped_before`, `class_counts: dict[str, int] | None`.
- `SplitReport`: `mode`, `n_rows`, `horizon_h`, `segments: tuple[SegmentSummary, ...]`, `oof_fold_sizes: tuple[tuple[int, int], ...] | None`, `warnings: tuple[str, ...]` (cảnh báo khi có lớp bị khuyết trong phân đoạn: `"class {c} missing in {name}"`).
- `SplitResult`: `mode`, `train`, `val`, `oos`, `cal_a`, `cal_b`, `oof_folds`, `report`.

### 5.2. Artifacts xuất ra đĩa (`src/quantautoml/pipeline.py`)

Khi chạy `run_pipeline(config, out_dir)`, Giai đoạn 1 ghi các tệp sau dưới `runs/<run>/`:

| Đường dẫn Artifact | Nội dung |
| :--- | :--- |
| `config.toml` | Bản sao cấu hình của lượt chạy để tái lập (snapshot). |
| `00_run_manifest.json` | Danh mục tổng hợp trạng thái và đường dẫn artifact của các phase. |
| `01_data/01_ingestion_report.json` | Kết quả `dataset.report.to_dict()`. |
| `01_data/02_task.json` | `{"task_type": str, "classes": list \| null, "feature_names": list[str]}`. |
| `01_data/03_split_report.json` | Kết quả `split.report.to_dict()`. |
| `01_data/segments/{train,val,oos}.npz` (và `{cal_a,cal_b}.npz` nếu `STATIC_5WAY`) | Tệp nén NumPy chứa `X` (chưa qua phễu lọc, `float32`), `timestamps`, `index`, và `y` (nếu có nhãn). *(Không lưu `labels_aux` trong `.npz`.)* |

---

## 6. Invariants, Hard Gates & Exceptions

| Quy tắc / Ngoại lệ | Điều kiện kiểm tra trong mã nguồn | Hành vi khi vi phạm |
| :--- | :--- | :--- |
| **RULE-1 (Zero Look-Ahead Leakage)** | Không xáo trộn dữ liệu (`shuffle=False`). `verify_split()` kiểm tra: (1) chỉ số `index` và `timestamps` tăng nghiêm ngặt trong mọi phân đoạn; (2) khoảng trống giữa mọi cặp phân đoạn kế tiếp thỏa `b.index[0] - a.index[-1] - 1 == horizon_h` và `a.timestamps[-1] < b.timestamps[0]`; (3) mọi fold OOF nằm gọn trong `train` và có đúng khoảng đệm `horizon_h`; (4) tính nhất quán giữa `mode` với `cal_a`/`cal_b`/`oof_folds`. | Ném `DataLeakageError` và dừng pipeline ngay lập tức. |
| **Float32 & Finite-or-NaN Contract** | Mọi giá trị hữu hạn trong `x64` phải giữ nguyên tính hữu hạn sau khi ép sang `np.float32`; `±Inf` được đếm vào `n_inf` rồi thay bằng `np.nan` ngay trong `DataIngestion.load()` (trước khi đếm `n_nan`); `labels_aux` cũng được ép `np.float32`. | Ném `InvalidDataError("feature values overflow float32 on cast")` nếu tràn số khi ép kiểu. |
| **Min Features Gate #1 (`stages/data.py`)** | Khi `cfg.features is not None`, kiểm tra `dataset.X.shape[1] >= cfg.features.min_features` ngay sau `DataIngestion.load()` trước khi split. | Ném `FeatureSelectionError` và dừng pipeline sớm. |
| **Trailing-NaN vs Horizon Gate** | `max_trailing_nan <= cfg.split.horizon_h` trên toàn bộ cột nhãn và `ic_horizons`. | Ném `InvalidDataError` yêu cầu nâng `horizon_h`. |
| **Timestamp Alignment Gate** | Không có null, không trùng lặp, tăng nghiêm ngặt; tỷ lệ khớp inner-join $\ge$ `min_match_ratio`. | Ném `TimestampAlignmentError`. |
| **Data & Label Contract Gate** | Định dạng tệp hợp lệ, không trống sau cắt ngày, không trùng tên cột giữa features và labels, nhãn có `2 <= n_classes <= 10`, multiclass phải là số nguyên, `mapping` đầy đủ. | Ném `InvalidDataError`. |

---

## 7. Bản đồ mã nguồn & Kiểm thử (Source & Test Map)

### Mã nguồn
- [`src/quantautoml/common/config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/config.py) — `DataConfig`, `LabelsConfig`, `SplitConfig`, `PipelineConfig`, `parse_iso_bound`, `load_config`
- [`src/quantautoml/common/types.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/types.py) — `TaskType`, `SplitMode`, `IngestionReport`, `Segment`, `SegmentSummary`, `SplitReport`, `Dataset`, `SplitResult`
- [`src/quantautoml/common/exceptions.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/common/exceptions.py) — `QuantAutoMLError`, `InvalidDataError`, `TimestampAlignmentError`, `DataLeakageError`
- [`src/quantautoml/data/ingestion.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/data/ingestion.py) — `DataIngestion`
- [`src/quantautoml/data/task_inference.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/data/task_inference.py) — `infer_task_type`, `TaskInference`, `MAX_CLASSES`, `UNLABELED`
- [`src/quantautoml/data/splitter.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/data/splitter.py) — `AdaptiveTimeSeriesSplitter`, `verify_split`, `_build_static_plan`, `_oof_folds`
- [`src/quantautoml/pipeline.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/src/quantautoml/pipeline.py) — Điều phối Phase `01_data` và ghi artifacts
- [`scripts/generate_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/scripts/generate_config.py) — Trình sinh tệp `config.toml` (mặc định `static_ratios = [75, 5, 5, 5, 10]`, `horizon_h = 52`)

### Kiểm thử
- **Unit tests:**
  - [`tests/unit/test_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_config.py)
  - [`tests/unit/test_types.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_types.py)
  - [`tests/unit/test_ingestion.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_ingestion.py)
  - [`tests/unit/test_task_inference.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_task_inference.py)
  - [`tests/unit/test_splitter.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_splitter.py)
  - [`tests/unit/test_generate_config.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_generate_config.py)
  - [`tests/unit/test_pipeline.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/unit/test_pipeline.py)
- **Integration tests:**
  - [`tests/integration/test_zero_leakage.py`](file:///mnt/Shares/GIT/the-new-algo/quantautoml/tests/integration/test_zero_leakage.py)
