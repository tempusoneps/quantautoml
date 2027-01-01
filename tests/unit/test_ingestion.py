from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quantautoml.common.config import DataConfig, PipelineConfig, SplitConfig
from quantautoml.common.exceptions import InvalidDataError, TimestampAlignmentError
from quantautoml.common.types import TaskType
from quantautoml.data.ingestion import DataIngestion


def _load(cfg):
    return DataIngestion(cfg).load()


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_loads_parquet_and_csv(make_frames, build_config, fmt: str) -> None:
    f, l = make_frames(n=100)
    ds = _load(build_config(f, l, fmt=fmt))
    assert ds.X.dtype == np.float32
    assert ds.feature_names == ("f0", "f1", "f2")
    assert ds.timestamps.dtype == np.dtype("datetime64[us]")
    assert ds.y is not None and ds.y.dtype == np.int32
    assert ds.task_type is TaskType.BINARY_CLASSIFICATION
    assert ds.selected_label == "y_dir"
    assert set(ds.labels_aux) == {"fwd_ret_1", "fwd_ret_5", "fwd_ret_21"}
    assert all(v.dtype == np.float32 for v in ds.labels_aux.values())


def test_timezone_aware_timestamps_are_converted_to_utc(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    local = lambda df: df.with_columns(
        pl.col("timestamp").dt.convert_time_zone("Asia/Bangkok")
    )
    ds = _load(build_config(local(f), local(l)))
    expected = (
        f["timestamp"].dt.replace_time_zone(None).to_numpy().astype("datetime64[us]")
    )
    np.testing.assert_array_equal(ds.timestamps[:100 - 5], expected[: 100 - 5])
    assert "Asia/Bangkok" in ds.report.source_timezone
    assert ds.report.naive_utc_assumed is False


def test_naive_timestamps_are_assumed_utc_and_flagged(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    naive = lambda df: df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))
    ds = _load(build_config(naive(f), naive(l)))
    assert ds.report.naive_utc_assumed is True
    assert ds.timestamps[0] == np.datetime64("2024-01-01T00:00:00", "us")


def test_duplicate_timestamps_are_rejected(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    f = pl.concat([f, f.head(1)]).sort("timestamp")
    with pytest.raises(TimestampAlignmentError):
        _load(build_config(f, l))


def test_shuffled_timestamps_are_rejected_not_sorted(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    with pytest.raises(TimestampAlignmentError):
        _load(build_config(f.sample(fraction=1.0, shuffle=True, seed=1), l))


def test_inner_join_drops_unmatched_rows_and_reports_them(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    l = l.filter(~pl.col("timestamp").is_in(f["timestamp"][10:13].to_list()))
    ds = _load(build_config(f, l))
    assert ds.report.n_feature_rows == 100
    assert ds.report.n_label_rows == 97
    assert ds.report.n_joined_rows == 97
    assert ds.report.n_unmatched_dropped == 3


def test_low_match_ratio_is_rejected(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    shifted = l.with_columns(pl.col("timestamp") + timedelta(minutes=30))
    shifted = pl.concat([shifted.head(10), l.tail(90).with_columns(pl.col("timestamp") + timedelta(days=100))])
    with pytest.raises(TimestampAlignmentError):
        _load(build_config(f, shifted.sort("timestamp"), min_match_ratio=0.95))


def test_non_numeric_feature_is_rejected(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    f = f.with_columns(pl.lit(date(2024, 1, 1)).alias("bad"))
    with pytest.raises(InvalidDataError, match="bad"):
        _load(build_config(f, l))


def test_non_numeric_label_column_is_rejected(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    l = l.with_columns(pl.lit("x").alias("regime"))
    with pytest.raises(InvalidDataError, match="regime"):
        _load(build_config(f, l))


def test_float32_overflow_is_rejected(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    f = f.with_columns(
        pl.when(pl.int_range(pl.len()) == 7).then(1e39).otherwise(pl.col("f0")).alias("f0")
    )
    with pytest.raises(InvalidDataError, match="float32"):
        _load(build_config(f, l))


def test_nan_and_inf_in_features_are_sanitized_and_counted(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    f = f.with_columns(
        pl.when(pl.int_range(pl.len()) == 3).then(float("nan"))
        .when(pl.int_range(pl.len()) == 4).then(float("inf"))
        .otherwise(pl.col("f1")).alias("f1")
    )
    ds = _load(build_config(f, l))
    assert np.isnan(ds.X[3, 1]) and np.isnan(ds.X[4, 1])
    assert not np.isinf(ds.X).any()
    assert ds.report.n_nan == 2 and ds.report.n_inf == 1


def test_ingestion_converts_inf_to_nan_and_logs_n_inf(tmp_path: Path) -> None:
    ts = [f"2024-01-01T00:{i:02d}:00Z" for i in range(6)]
    df = pl.DataFrame(
        {
            "timestamp": ts,
            "num": [1.0, float("inf"), float("-inf"), 4.0, 5.0, 6.0],
            "flag": [True, False, None, True, False, True],
            "txt": ["a", "b", None, "a", "b", "a"],
        }
    ).with_columns(pl.col("timestamp").str.to_datetime(time_zone="UTC"))
    fp = tmp_path / "f.parquet"
    df.write_parquet(fp)
    cfg = PipelineConfig(data=DataConfig(features_path=fp), split=SplitConfig(horizon_h=1))
    ds = DataIngestion(cfg).load()
    assert ds.report.n_inf == 2
    assert not np.isinf(ds.X).any()
    assert np.isnan(ds.X[1, 0]) and np.isnan(ds.X[2, 0])
    assert ds.report.n_nan == int(np.isnan(ds.X).sum())
    assert ds.report.bool_columns_cast == ["flag"]
    assert "txt" in ds.report.string_columns_encoded


def test_label_columns_must_not_collide_with_feature_columns(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    f = f.with_columns(pl.col("f0").alias("fwd_ret_1"))
    with pytest.raises(InvalidDataError, match="fwd_ret_1"):
        _load(build_config(f, l))


def test_selected_label_missing_lists_available_columns(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    with pytest.raises(InvalidDataError, match="y_dir"):
        _load(build_config(f, l, selected="nope"))


def test_trailing_nan_of_selected_label_is_dropped_and_reported(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    ds = _load(build_config(f, l))
    assert ds.X.shape[0] == 95 and ds.timestamps.shape[0] == 95
    assert ds.y is not None and ds.y.shape[0] == 95
    assert ds.report.n_trailing_label_nan_dropped == 5
    assert ds.report.n_joined_rows == 100
    assert all(v.shape[0] == 95 for v in ds.labels_aux.values())
    assert ds.timestamps[-1] == np.datetime64("2024-01-01T00:00:00", "us") + np.timedelta64(94, "h")


def test_nan_in_middle_of_selected_label_becomes_minus_one(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    l = l.with_columns(
        pl.when(pl.int_range(pl.len()).is_in([20, 21])).then(None).otherwise(pl.col("y_dir")).alias("y_dir")
    )
    ds = _load(build_config(f, l))
    assert ds.X.shape[0] == 95  # rows kept: series stays contiguous
    assert ds.y is not None and ds.y[20] == -1 and ds.y[21] == -1
    assert ds.report.mid_nan_count == 2
    assert ds.classes_ is not None and ds.classes_.tolist() == [0.0, 1.0]
    assert ds.task_type is TaskType.BINARY_CLASSIFICATION


def test_timestamp_precision_is_normalized_to_microseconds(make_frames, build_config) -> None:
    f, l = make_frames(n=100)  # features: ns ; labels: us
    l = l.with_columns(pl.col("timestamp").dt.cast_time_unit("us"))
    ds = _load(build_config(f, l))
    assert ds.timestamps.dtype == np.dtype("datetime64[us]")
    assert ds.report.timestamp_precision_normalized is True
    assert "ns" in ds.report.timestamp_original_time_unit


def test_matching_us_timestamps_are_not_flagged(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    us = lambda df: df.with_columns(pl.col("timestamp").dt.cast_time_unit("us"))
    ds = _load(build_config(us(f), us(l)))
    assert ds.report.timestamp_precision_normalized is False
    assert ds.report.timestamp_original_time_unit == "us"


def test_boolean_features_are_cast_to_float32(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    f = f.with_columns((pl.int_range(pl.len()) % 2 == 0).alias("is_even"))
    ds = _load(build_config(f, l))
    j = ds.feature_names.index("is_even")
    assert ds.X.dtype == np.float32
    assert ds.X[:4, j].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert ds.report.bool_columns_cast == ["is_even"]


def test_string_features_are_ordinal_encoded_alphabetically(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    cycle = pl.Series("trend", ["up", "down", "flat", None] * 25)
    f = f.with_columns(cycle)
    ds = _load(build_config(f, l))
    j = ds.feature_names.index("trend")
    assert ds.report.string_columns_encoded == {"trend": {"down": 0, "flat": 1, "up": 2}}
    assert ds.X[0, j] == 2.0 and ds.X[1, j] == 0.0 and ds.X[2, j] == 1.0
    assert np.isnan(ds.X[3, j])


def test_string_multiclass_selected_label(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    cycle = pl.Series("direction", ["None", "Short", "Long"] * 33 + ["None"])
    l = l.with_columns(cycle)
    ds = _load(build_config(f, l, selected="direction"))
    assert ds.task_type is TaskType.MULTICLASS_CLASSIFICATION
    assert ds.classes_ is not None and ds.classes_.tolist() == ["Long", "None", "Short"]
    assert ds.y is not None and ds.y[:3].tolist() == [1, 2, 0]


def test_string_selected_label_with_mid_nulls(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    vals = ["a", "b", "c"] * 33 + ["a"]
    vals[10] = None
    l = l.with_columns(pl.Series("direction", vals))
    ds = _load(build_config(f, l, selected="direction"))
    assert ds.y is not None and ds.y[10] == -1
    assert ds.report.mid_nan_count == 1


def test_auxiliary_labels_keep_their_nan(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    ds = _load(build_config(f, l))
    # fwd_ret_21 has 21 trailing NaN; 5 rows were dropped, 16 remain
    assert int(np.isnan(ds.labels_aux["fwd_ret_21"]).sum()) == 16
    assert ds.report.label_nan_counts["fwd_ret_21"] == 21
    assert ds.report.max_trailing_nan == 21


def test_horizon_smaller_than_trailing_nan_is_rejected(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    with pytest.raises(InvalidDataError, match="horizon_h"):
        _load(build_config(f, l, horizon_h=5))


def test_without_labels_dataset_is_unsupervised(make_frames, build_config) -> None:
    f, _ = make_frames(n=100)
    ds = _load(build_config(f, None))
    assert ds.y is None and ds.labels_aux == {}
    assert ds.task_type is TaskType.UNSUPERVISED
    assert ds.X.shape == (100, 3)


def test_multiclass_selected_label(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    l = l.with_columns((pl.int_range(pl.len()) % 3).cast(pl.Float64).alias("regime3"))
    ds = _load(build_config(f, l, selected="regime3"))
    assert ds.task_type is TaskType.MULTICLASS_CLASSIFICATION
    assert ds.classes_ is not None and ds.classes_.tolist() == [0.0, 1.0, 2.0]


def test_report_describes_the_load(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    ds = _load(build_config(f, l))
    r = ds.report
    assert r.n_features == 3 and r.horizon_h == 21
    assert r.t_min.startswith("2024-01-01T00:00:00")
    assert r.t_max.startswith("2024-01-04T22:00:00")  # row 94 -> +94h
    assert r.n_unmatched_dropped == 0
    assert ds.report.to_dict()["n_joined_rows"] == 100


def test_ignore_other_columns_keeps_only_selected_label(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    l = l.with_columns(pl.lit("x").alias("regime"))  # non-numeric aux column
    ds = _load(build_config(f, l, ignore_other_columns=True))
    assert ds.labels_aux == {}
    assert ds.selected_label == "y_dir"
    assert set(ds.report.label_nan_counts) == {"y_dir"}


def test_ignore_other_columns_does_not_let_aux_trailing_nan_set_the_horizon(
    make_frames, build_config
) -> None:
    f, l = make_frames(n=100)  # fwd_ret_21 has 21 trailing NaN, y_dir only 5
    with pytest.raises(InvalidDataError, match="horizon_h"):
        _load(build_config(f, l, horizon_h=5))
    ds = _load(build_config(f, l, horizon_h=5, ignore_other_columns=True))
    assert ds.X.shape[0] == 95


def test_ignore_other_columns_encodes_string_selected_label(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    names = ["No - None", "No - Sideway", "Yes - Buy", "Yes - Sell"]
    allow = [None if i == 7 else names[i % 4] for i in range(100)]
    allow[-5:] = [None] * 5
    l = l.with_columns(pl.Series("allow_entry", allow), pl.lit("x").alias("regime"))
    ds = _load(build_config(f, l, selected="allow_entry", ignore_other_columns=True))
    assert ds.task_type is TaskType.MULTICLASS_CLASSIFICATION
    assert ds.y is not None and ds.y.dtype == np.int32 and ds.y[7] == -1
    assert ds.labels_aux == {}


_FWD = {"ic_horizons": {1: "fwd_ret_1", 5: "fwd_ret_5"}, "target_horizon": 5}


def _with_close(f: pl.DataFrame) -> pl.DataFrame:
    close = 100.0 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, f.height)))
    return f.with_columns(pl.Series("Close", close))


def test_missing_forward_returns_are_derived_from_close(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    f = _with_close(f)
    l = l.select(["timestamp", "y_dir"])  # no fwd_ret_* in the labels file
    ds = _load(build_config(f, l, ignore_other_columns=True, features_cfg=_FWD))
    assert set(ds.labels_aux) == {"fwd_ret_1", "fwd_ret_5"}
    close = f["Close"].to_numpy()
    np.testing.assert_allclose(ds.labels_aux["fwd_ret_5"], close[5:] / close[:95] - 1, rtol=1e-4)
    assert ds.labels_aux["fwd_ret_5"].dtype == np.float32
    assert np.isnan(ds.labels_aux["fwd_ret_1"]).sum() == 0
    assert all(v.shape[0] == ds.X.shape[0] for v in ds.labels_aux.values())


def test_existing_forward_return_columns_are_not_overwritten(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    f = _with_close(f)
    ds = _load(build_config(f, l, features_cfg=_FWD))
    expected = l["fwd_ret_5"].to_numpy()[:95]
    np.testing.assert_allclose(ds.labels_aux["fwd_ret_5"], expected, equal_nan=True, rtol=1e-5)


def test_derived_forward_returns_still_respect_horizon_h(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    f = _with_close(f)
    l = l.select(["timestamp", "y_dir"])
    with pytest.raises(InvalidDataError, match="horizon_h"):
        _load(build_config(
            f, l, horizon_h=5, ignore_other_columns=True,  # y_dir trails 5 NaN, fwd_ret_10 trails 10
            features_cfg={"ic_horizons": {1: "fwd_ret_1", 10: "fwd_ret_10"}, "target_horizon": 10},
        ))


def test_derivation_without_price_column_is_rejected(make_frames, build_config) -> None:
    f, l = make_frames(n=100)  # no Close column
    l = l.select(["timestamp", "y_dir"])
    with pytest.raises(InvalidDataError, match="Close"):
        _load(build_config(f, l, ignore_other_columns=True, features_cfg=_FWD))


_DIR = {"Yes - Buy": 1, "Yes - Sell": -1, "No - None": 0, "No - Sideway": 0}


def _allow_entry_frames(make_frames, n: int = 100):
    f, l = make_frames(n=n)
    names = ["No - None", "No - Sideway", "Yes - Buy", "Yes - Sell"]
    allow = [names[i % 4] for i in range(n)]
    allow[7] = None
    allow[-5:] = [None] * 5
    return f, l.with_columns(pl.Series("allow_entry", allow)), allow


def test_mapping_converts_text_label_to_directional_classes(make_frames, build_config) -> None:
    f, l, allow = _allow_entry_frames(make_frames)
    ds = _load(build_config(f, l, selected="allow_entry", ignore_other_columns=True, mapping=_DIR))
    assert ds.task_type is TaskType.MULTICLASS_CLASSIFICATION
    assert ds.classes_ is not None and ds.classes_.tolist() == [-1.0, 0.0, 1.0]  # many-to-one merged
    assert ds.y is not None and ds.y.dtype == np.int32
    # codes keep the numeric order Short < flat < Long, so E[code] - 1 = P(Long) - P(Short)
    expect = {"Yes - Sell": 0, "No - None": 1, "No - Sideway": 1, "Yes - Buy": 2}
    assert all(ds.y[i] == expect[allow[i]] for i in range(95) if allow[i] is not None)
    assert ds.y[7] == -1 and ds.report.mid_nan_count == 1


def test_mapping_rejects_unmapped_label_value(make_frames, build_config) -> None:
    f, l, _ = _allow_entry_frames(make_frames)
    partial = {"Yes - Buy": 1, "Yes - Sell": -1}
    with pytest.raises(InvalidDataError, match="No - None"):
        _load(build_config(f, l, selected="allow_entry", ignore_other_columns=True, mapping=partial))


def test_mapping_on_numeric_label_is_rejected(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    with pytest.raises(InvalidDataError, match="mapping"):
        _load(build_config(f, l, mapping={"1": 1}))


def test_without_mapping_text_labels_keep_alphabetical_codes(make_frames, build_config) -> None:
    f, l, _ = _allow_entry_frames(make_frames)
    ds = _load(build_config(f, l, selected="allow_entry", ignore_other_columns=True))
    assert ds.classes_ is not None and ds.classes_.tolist()[0] == "No - None"


@pytest.mark.parametrize("null_key", ["NaN", "nan", "", "None", "null"])
def test_mapping_allows_mapping_mid_nan_on_numeric_label(
    make_frames, build_config, null_key: str
) -> None:
    """When selected label is numeric (e.g. tb_label in {-1, 0, 1} with mid-series NaN),
    [labels.mapping] with NaN = 0 must map mid-series NaN to 0 while preserving trailing NaN drop.
    """
    f, l = make_frames(n=100)
    tb = [float((i % 3) - 1) for i in range(100)]
    tb[12] = float("nan")
    tb[25] = float("nan")
    tb[-5:] = [float("nan")] * 5
    l = l.with_columns(pl.Series("tb_label", tb, dtype=pl.Float64))

    ds = _load(
        build_config(
            f,
            l,
            selected="tb_label",
            ignore_other_columns=True,
            mapping={null_key: 0},
        )
    )
    assert ds.X.shape[0] == 95  # 5 trailing NaNs dropped
    assert ds.report.n_trailing_label_nan_dropped == 5
    assert ds.report.mid_nan_count == 0
    assert ds.classes_ is not None and ds.classes_.tolist() == [-1.0, 0.0, 1.0]
    assert ds.y is not None
    assert ds.y[12] == 1 and ds.y[25] == 1  # mapped to 0.0 -> class index 1
    assert not np.any(ds.y == -1)


@pytest.mark.parametrize("null_key", ["NaN", "nan", "", "None", "null"])
def test_mapping_allows_mapping_mid_nan_to_number_while_preserving_trailing_nan_drop(
    make_frames, build_config, null_key: str
) -> None:

    """When [labels.mapping] includes a null/NaN key (e.g. NaN = 0), mid-series nulls
    are mapped to that class value (mid_nan_count == 0, no -1 code), while trailing
    nulls at the end of the series are still dropped as forward-looking horizon NaN.
    """
    f, l, allow = _allow_entry_frames(make_frames)
    mapping_with_nan = {**_DIR, null_key: 0}
    ds = _load(
        build_config(
            f,
            l,
            selected="allow_entry",
            ignore_other_columns=True,
            mapping=mapping_with_nan,
        )
    )
    assert ds.X.shape[0] == 95  # 5 trailing nulls still dropped
    assert ds.report.n_trailing_label_nan_dropped == 5
    assert ds.report.mid_nan_count == 0
    assert ds.classes_ is not None and ds.classes_.tolist() == [-1.0, 0.0, 1.0]
    assert ds.y is not None
    # Row 7 was None mid-series -> mapped to 0.0 -> class index 1 (flat)
    assert ds.y[7] == 1
    assert not np.any(ds.y == -1)


def test_ingestion_slices_date_from_and_date_to_inclusive(make_frames, build_config) -> None:
    # 100 hourly bars starting 2024-01-01T00:00:00 -> 2024-01-05T03:00:00
    f, l = make_frames(n=100)
    # Remove trailing NaNs on labels so exact slice length is transparent
    l = l.with_columns(pl.col("y_dir").fill_null(0).alias("y_dir"))
    base = build_config(f, l, horizon_h=21)
    cfg = base.model_copy(
        update={
            "data": base.data.model_copy(
                update={"date_from": "2024-01-02", "date_to": "2024-01-03"}
            )
        }
    )
    ds = _load(cfg)
    # 2024-01-02T00:00:00 .. 2024-01-03T23:00:00 inclusive = 48 hourly bars
    assert ds.X.shape[0] == 48
    assert ds.timestamps[0] == np.datetime64("2024-01-02T00:00:00", "us")
    assert ds.timestamps[-1] == np.datetime64("2024-01-03T23:00:00", "us")
    assert ds.report.date_from == "2024-01-02"
    assert ds.report.date_to == "2024-01-03"


def test_ingestion_supports_one_sided_date_bounds(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    l = l.with_columns(pl.col("y_dir").fill_nan(0).fill_null(0).alias("y_dir"))
    base = build_config(f, l, horizon_h=21)

    ds_from = _load(
        base.model_copy(update={"data": base.data.model_copy(update={"date_from": "2024-01-04T00:00:00Z"})})
    )
    assert ds_from.timestamps[0] == np.datetime64("2024-01-04T00:00:00", "us")
    assert ds_from.X.shape[0] == 28  # 24h on Jan 4 + 4h on Jan 5 (00..03)

    ds_to = _load(
        base.model_copy(update={"data": base.data.model_copy(update={"date_to": "2024-01-01T11:00:00"})})
    )
    assert ds_to.timestamps[-1] == np.datetime64("2024-01-01T11:00:00", "us")
    assert ds_to.X.shape[0] == 12


def test_ingestion_date_slice_happens_before_encoding_join_and_fwd_ret(
    make_frames, build_config
) -> None:
    from quantautoml.common.config import FeaturesConfig

    f, l = make_frames(n=100)
    # Add a string category & extreme Close value strictly outside [2024-01-02, 2024-01-03]
    ts = f["timestamp"]
    in_window = (ts >= pl.datetime(2024, 1, 2, time_zone="UTC")) & (
        ts < pl.datetime(2024, 1, 4, time_zone="UTC")
    )
    f = f.with_columns(
        pl.when(in_window).then(pl.lit("in_cat")).otherwise(pl.lit("out_cat")).alias("cat"),
        pl.when(in_window).then(100.0).otherwise(999999.0).alias("Close"),
    )
    # Drop all labels outside the window — min_match_ratio must still pass inside window
    l = l.filter(in_window).with_columns(pl.col("y_dir").fill_null(0).alias("y_dir"))

    base = build_config(f, l, selected="y_dir", ignore_other_columns=True, horizon_h=5)
    cfg = base.model_copy(
        update={
            "data": base.data.model_copy(
                update={"date_from": "2024-01-02", "date_to": "2024-01-03", "min_match_ratio": 1.0}
            ),
            "features": FeaturesConfig(ic_horizons={1: "fwd_ret_1"}, target_horizon=1),
        }
    )
    ds = _load(cfg)
    assert ds.X.shape[0] == 48
    # Out-of-range string category must never enter the ordinal map
    assert ds.report.string_columns_encoded["cat"] == {"in_cat": 0}
    # Forward return at last bar of slice must be NaN (cannot look past date_to into Close=999999)
    assert np.isnan(ds.labels_aux["fwd_ret_1"][-1])


def test_ingestion_empty_after_date_slice_raises(make_frames, build_config) -> None:
    f, l = make_frames(n=100)
    base = build_config(f, l)
    cfg = base.model_copy(
        update={
            "data": base.data.model_copy(
                update={"date_from": "2025-01-01", "date_to": "2025-01-10"}
            )
        }
    )
    with pytest.raises(InvalidDataError, match="date_from|date_to|no rows"):
        _load(cfg)


