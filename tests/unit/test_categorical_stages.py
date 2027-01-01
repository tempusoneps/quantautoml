"""Unit tests for categorical branch feature selection stages F1_cat and F4_cat."""

from __future__ import annotations

import numpy as np

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.types import TaskType
from quantautoml.features.base.filter import FitContext
from quantautoml.features.categorical import CategoricalDedupFilter, CategoricalTriageFilter


def test_f1_cat_preserves_sparse_event_remaps_to_0_k_and_maps_unseen_to_nan() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, cat_max_nan_ratio=0.9999)
    # col0: sparse 1-valued event (75% NaN -> 2 effective states -> KEEP)
    # col1: values [10, 20, NaN] -> remapped to [0, 1, NaN]
    # col2: constant [5, 5, ..., 5] (1 effective state -> DROP)
    # col3: all NaN -> DROP
    X_train = np.array(
        [
            [np.nan, 10.0, 5.0, np.nan],
            [np.nan, 20.0, 5.0, np.nan],
            [np.nan, np.nan, 5.0, np.nan],
            [7.0, 10.0, 5.0, np.nan],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 1, 0, 1], dtype=np.int32)
    ctx = FitContext(("sparse", "codes", "const", "all_nan"), {}, TaskType.BINARY_CLASSIFICATION)
    f1 = CategoricalTriageFilter(cfg).fit(X_train, y, ctx)
    assert f1.output_names_ == ("sparse", "codes")
    assert list(f1.keep_idx_) == [0, 1]
    assert f1.vocab_ == {0: (7.0,), 1: (10.0, 20.0)}
    assert f1.report_ is not None
    assert f1.report_.stage == "f1_cat"
    assert f1.report_.n_in == 4 and f1.report_.n_out == 2
    assert set(f1.report_.dropped) == {"const", "all_nan"}

    Xt = f1.transform(X_train)
    assert Xt.dtype == np.float32
    assert np.isnan(Xt[0, 0]) and Xt[3, 0] == 0.0
    assert Xt[0, 1] == 0.0 and Xt[1, 1] == 1.0 and np.isnan(Xt[2, 1])

    # Unseen category and +-Inf in OOS map to NaN
    X_oos = np.array(
        [[99.0, 30.0, 5.0, np.nan], [7.0, 20.0, 5.0, np.nan], [np.inf, -np.inf, 5.0, np.nan]],
        dtype=np.float32,
    )
    Xo = f1.transform(X_oos)
    assert np.isnan(Xo[0, 0]) and np.isnan(Xo[0, 1])
    assert Xo[1, 0] == 0.0 and Xo[1, 1] == 1.0
    assert np.isnan(Xo[2, 0]) and np.isnan(Xo[2, 1])


def test_f1_cat_drops_excluded_patterns_and_excessive_nan_ratio() -> None:
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        exclude_patterns=["tmp_"],
        cat_max_nan_ratio=0.5,
    )
    X = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.0, np.nan, 2.0],
            [np.nan, np.nan, 1.0],
            [np.nan, np.nan, 2.0],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 1, 0, 1], dtype=np.int32)
    ctx = FitContext(("tmp_flag", "too_nan", "ok"), {}, TaskType.BINARY_CLASSIFICATION)
    f1 = CategoricalTriageFilter(cfg).fit(X, y, ctx)
    assert f1.output_names_ == ("ok",)
    assert f1.vocab_ == {2: (1.0, 2.0)}
    assert f1.report_ is not None
    assert set(f1.report_.dropped) == {"tmp_flag", "too_nan"}


def test_f1_cat_handles_empty_columns_and_zero_rows() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1)
    X_empty = np.empty((4, 0), dtype=np.float32)
    y = np.array([0, 1, 0, 1], dtype=np.int32)
    ctx_empty = FitContext((), {}, TaskType.BINARY_CLASSIFICATION)
    f1 = CategoricalTriageFilter(cfg).fit(X_empty, y, ctx_empty)
    assert f1.output_names_ == ()
    assert list(f1.keep_idx_) == []
    assert f1.vocab_ == {}
    assert f1.report_ is not None
    assert f1.report_.notes == ("skipped: no features left",)
    out_empty = f1.transform(np.empty((0, 0), dtype=np.float32))
    assert out_empty.shape == (0, 0) and out_empty.dtype == np.float32

    X_zero_rows = np.empty((0, 2), dtype=np.float32)
    ctx_two = FitContext(("a", "b"), {}, TaskType.BINARY_CLASSIFICATION)
    f1_zero = CategoricalTriageFilter(cfg).fit(X_zero_rows, np.empty(0, dtype=np.int32), ctx_two)
    assert f1_zero.output_names_ == ()
    assert f1_zero.vocab_ == {}
    assert f1_zero.report_ is not None and f1_zero.report_.n_out == 0
    assert f1_zero.transform(X_zero_rows).shape == (0, 0)


def test_f4_cat_dedup_drops_duplicate_via_su_and_keeps_sparse_signal() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, cat_su_threshold=0.85)
    a = np.array([0.0, 0.0, 1.0, 1.0, np.nan, np.nan] * 10, dtype=np.float32)
    b = np.array([1.0, 1.0, 0.0, 0.0, np.nan, np.nan] * 10, dtype=np.float32)  # exact relabeling of a
    c = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0] * 10, dtype=np.float32)
    X = np.column_stack([a, b, c])
    y = np.array([0, 0, 1, 1, 1, 1] * 10, dtype=np.int32)
    ctx = FitContext(("a", "b", "c"), {}, TaskType.BINARY_CLASSIFICATION)
    f4 = CategoricalDedupFilter(cfg).fit(X, y, ctx)
    assert f4.output_names_ == ("a", "c")
    assert list(f4.keep_idx_) == [0, 2]
    assert set(f4.mi_scores_) == {"a", "b", "c"}
    assert f4.report_ is not None
    assert f4.report_.stage == "f4_cat_dedup"
    assert "b" in f4.report_.dropped
    Xt = f4.transform(X)
    assert Xt.dtype == np.float32 and Xt.shape == (60, 2)


def test_f4_cat_dedup_handles_empty_columns_and_ignored_labels() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1)
    f4_empty = CategoricalDedupFilter(cfg).fit(
        np.empty((4, 0), dtype=np.float32),
        np.array([0, 1, 0, 1], dtype=np.int32),
        FitContext((), {}, TaskType.BINARY_CLASSIFICATION),
    )
    assert f4_empty.output_names_ == ()
    assert f4_empty.mi_scores_ == {}
    assert f4_empty.report_ is not None
    assert f4_empty.report_.notes == ("skipped: no features left",)

    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    y_ignored = np.full(4, -1, dtype=np.int32)
    f4_ign = CategoricalDedupFilter(cfg).fit(
        X, y_ignored, FitContext(("x", "y"), {}, TaskType.BINARY_CLASSIFICATION)
    )
    assert f4_ign.output_names_ == ("x", "y")
    assert f4_ign.mi_scores_ == {"x": 0.0, "y": 0.0}
