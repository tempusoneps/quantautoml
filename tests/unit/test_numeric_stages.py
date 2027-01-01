"""Unit tests for v1.9 numeric branch stages F1_num, F2_num, and F3_num."""

from __future__ import annotations

import numpy as np
import pytest

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import TaskType
from quantautoml.features.base.filter import FitContext
from quantautoml.features.numeric import (
    NumericICIRFilter,
    NumericQualityFilter,
    NumericTriageFilter,
)


def test_f1_num_nan_ratio_exclude_and_winsorize() -> None:
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        num_max_nan_ratio=0.5,
        exclude_patterns=["drop_me"],
        winsorize_quantiles=(0.1, 0.9),
    )
    X = np.array(
        [
            [1.0, np.nan, 10.0],
            [2.0, np.nan, 20.0],
            [3.0, np.nan, 30.0],
            [1000.0, 1.0, 40.0],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 1, 0, 1], dtype=np.int32)
    ctx = FitContext(("good", "too_nan", "drop_me_col"), {}, TaskType.BINARY_CLASSIFICATION)
    f1 = NumericTriageFilter(cfg).fit(X, y, ctx)
    assert f1.name == "f1_num"
    assert f1.output_names_ == ("good",)
    assert list(f1.keep_idx_) == [0]
    assert 0 in f1.clip_bounds_
    lo, hi = f1.clip_bounds_[0]
    assert lo < hi < 1000.0
    Xt = f1.transform(X)
    assert Xt.dtype == np.float32 and Xt.shape == (4, 1)
    assert Xt[3, 0] < 1000.0
    assert f1.report_ is not None
    assert f1.report_.stage == "f1_num"
    assert f1.report_.n_in == 3 and f1.report_.n_out == 1
    assert set(f1.report_.dropped) == {"too_nan", "drop_me_col"}


def test_f1_num_preserves_nan_and_keys_clip_bounds_by_input_idx() -> None:
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        num_max_nan_ratio=0.6,
        winsorize_quantiles=(0.1, 0.9),
    )
    X = np.array(
        [
            [np.nan, 1.0],
            [np.nan, 2.0],
            [np.nan, 3.0],
            [np.nan, np.nan],
            [1.0, 1000.0],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    ctx = FitContext(("all_high_nan", "kept"), {}, TaskType.BINARY_CLASSIFICATION)
    f1 = NumericTriageFilter(cfg).fit(X, y, ctx)
    assert f1.output_names_ == ("kept",)
    assert list(f1.keep_idx_) == [1]
    assert list(f1.clip_bounds_) == [1]
    Xt = f1.transform(X)
    assert np.isnan(Xt[3, 0])
    assert Xt[4, 0] < 1000.0
    assert not any(name.startswith("is_nan_") for name in f1.output_names_)


def test_f1_num_empty_input() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1)
    X = np.empty((5, 0), dtype=np.float32)
    y = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    ctx = FitContext((), {}, TaskType.BINARY_CLASSIFICATION)
    f1 = NumericTriageFilter(cfg).fit(X, y, ctx)
    assert f1.output_names_ == ()
    assert f1.transform(X).shape == (5, 0)
    assert f1.report_ is not None and f1.report_.n_in == 0 and f1.report_.n_out == 0
    assert "skipped: no features left" in f1.report_.notes


def test_f2_num_drops_constant_near_constant_and_random_walk() -> None:
    rng = np.random.default_rng(0)
    n = 120
    const = np.ones(n, dtype=np.float32)
    near_const = np.zeros(n, dtype=np.float32)
    near_const[0] = 1.0
    rw = np.cumsum(np.full(n, 0.5, dtype=np.float32) + rng.normal(0, 0.05, n).astype(np.float32))
    stat = rng.normal(0, 1, n).astype(np.float32)
    X = np.column_stack([const, near_const, rw, stat])
    y = (stat > 0).astype(np.int32)
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        rolling_window=20,
        max_top_freq_ratio=0.98,
    )
    ctx = FitContext(("const", "near_const", "rw", "stat"), {}, TaskType.BINARY_CLASSIFICATION)
    f2 = NumericQualityFilter(cfg).fit(X, y, ctx)
    assert f2.name == "f2_num"
    assert f2.output_names_ == ("stat",)
    assert list(f2.keep_idx_) == [3]
    assert set(f2.variance_metrics_) == {"const", "near_const", "rw", "stat"}
    assert "rw" in f2.stationarity_metrics_ and "stat" in f2.stationarity_metrics_
    Xt = f2.transform(X)
    assert Xt.dtype == np.float32 and Xt.shape == (n, 1)


def test_f2_num_opt_in_gates_and_validation() -> None:
    rng = np.random.default_rng(1)
    n = 80
    step = np.repeat(np.arange(8, dtype=np.float32), 10)
    time_proxy = np.linspace(0.0, 10.0, n, dtype=np.float32) + rng.normal(0, 0.1, n).astype(
        np.float32
    )
    stat = rng.normal(0, 1, n).astype(np.float32)
    X = np.column_stack([step, time_proxy, stat])
    y = (stat > 0).astype(np.int32)
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        rolling_window=10,
        max_temporal_drift=None,
        max_adjacent_equal_ratio=0.5,
        max_temporal_eta2=0.5,
    )
    ctx = FitContext(("step", "time_proxy", "stat"), {}, TaskType.BINARY_CLASSIFICATION)
    f2 = NumericQualityFilter(cfg).fit(X, y, ctx)
    assert f2.output_names_ == ("stat",)

    bad_cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, rolling_window=200)
    with pytest.raises(InvalidDataError):
        NumericQualityFilter(bad_cfg).fit(X, y, ctx)

    X_empty = np.empty((5, 0), dtype=np.float32)
    y_empty = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    f2_empty = NumericQualityFilter(bad_cfg).fit(
        X_empty, y_empty, FitContext((), {}, TaskType.BINARY_CLASSIFICATION)
    )
    assert f2_empty.output_names_ == ()
    assert f2_empty.report_ is not None
    assert "skipped: no features left" in f2_empty.report_.notes


def test_f2_num_peak_var_ratio_drops_spike_and_matches_nan_reference() -> None:
    from quantautoml.features.numeric.quality import _peak_var_ratio

    rng = np.random.default_rng(42)
    n, w = 80, 10
    stat = rng.normal(0, 1, n).astype(np.float32)
    spike = rng.normal(0, 0.1, n).astype(np.float32)
    spike[30:40] = np.array([10.0, -10.0] * 5, dtype=np.float32)
    with_nan = stat.copy()
    with_nan[5:14] = np.nan  # leaves a window with only 1 valid value
    all_nan = np.full(n, np.nan, dtype=np.float32)
    X = np.column_stack([stat, spike, with_nan, all_nan])

    actual = _peak_var_ratio(X, w)
    expected = np.zeros(X.shape[1], dtype=np.float64)
    for j in range(X.shape[1]):
        col = X[:, j].astype(np.float64)
        valid = col[~np.isnan(col)]
        if valid.size == 0 or np.var(valid) <= 0.0:
            continue
        rvs = []
        for i in range(n - w + 1):
            win = col[i : i + w]
            win_v = win[~np.isnan(win)]
            if win_v.size >= 2:
                rvs.append(float(np.var(win_v)))
        if rvs:
            expected[j] = float(np.percentile(rvs, 90.0) / np.var(valid))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert actual[1] > 3.5 and actual[0] < 3.0

    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        rolling_window=w,
        max_temporal_drift=None,
        max_peak_var_ratio=3.5,
    )
    y = (stat > 0).astype(np.int32)
    ctx = FitContext(("stat", "spike", "with_nan", "all_nan"), {}, TaskType.BINARY_CLASSIFICATION)
    f2 = NumericQualityFilter(cfg).fit(X, y, ctx)
    assert "stat" in f2.output_names_
    assert "spike" not in f2.output_names_
    assert "peak_var_ratio" in f2.report_.dropped["spike"]


def test_f3_num_keeps_stable_icir_and_drops_noise() -> None:
    rng = np.random.default_rng(7)
    n = 300
    fwd1 = rng.normal(0, 1, n).astype(np.float32)
    fwd5 = (0.7 * fwd1 + rng.normal(0, 0.7, n)).astype(np.float32)
    sig = (fwd1 + rng.normal(0, 0.5, n)).astype(np.float32)
    noise = rng.normal(0, 1, n).astype(np.float32)
    X = np.column_stack([sig, noise])
    y = (fwd1 > 0).astype(np.int32)
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1", 5: "fwd_5"},
        target_horizon=1,
        rolling_window=30,
        icir_min=0.3,
    )
    ctx = FitContext(
        ("sig", "noise"),
        {"fwd_1": fwd1, "fwd_5": fwd5},
        TaskType.BINARY_CLASSIFICATION,
    )
    f3 = NumericICIRFilter(cfg).fit(X, y, ctx)
    assert f3.name == "f3_num"
    assert f3.output_names_ == ("sig",)
    assert list(f3.keep_idx_) == [0]
    assert "sig" in f3.icir_ and abs(f3.icir_["sig"]) > 0.3
    assert "sig" in f3.rank_ic_ and abs(f3.rank_ic_["sig"]) > 0.5
    assert "sig" in f3.p_values_ and f3.p_values_["sig"] < 0.05
    assert "noise" in f3.icir_ and "noise" in f3.rank_ic_ and "noise" in f3.p_values_
    assert f3.transform(X).shape == (n, 1)


def test_f3_num_sign_flip_non_monotonic_and_validation() -> None:
    rng = np.random.default_rng(11)
    n = 300
    fwd1 = rng.normal(0, 1, n).astype(np.float32)
    fwd5 = rng.normal(0, 1, n).astype(np.float32)
    sig_flip = (0.8 * fwd1 - 0.8 * fwd5 + rng.normal(0, 0.2, n)).astype(np.float32)
    sig_grow = (0.4 * fwd1 + 1.2 * fwd5 + rng.normal(0, 0.2, n)).astype(np.float32)
    sig_ok = (fwd1 + 0.3 * fwd5 + rng.normal(0, 0.3, n)).astype(np.float32)
    X = np.column_stack([sig_flip, sig_grow, sig_ok])
    y = (fwd1 > 0).astype(np.int32)
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1", 5: "fwd_5"},
        target_horizon=1,
        rolling_window=30,
        icir_min=0.3,
        monotonic_tolerance=0.05,
        min_ic_sign_consistency=0.75,
    )
    ctx = FitContext(
        ("flip", "grow", "ok"),
        {"fwd_1": fwd1, "fwd_5": fwd5},
        TaskType.BINARY_CLASSIFICATION,
    )
    f3 = NumericICIRFilter(cfg).fit(X, y, ctx)
    assert f3.output_names_ == ("ok",)
    assert f3.report_ is not None
    assert "sign" in f3.report_.dropped["flip"]
    assert "monotonic" in f3.report_.dropped["grow"]

    with pytest.raises(InvalidDataError):
        NumericICIRFilter(cfg).fit(
            X, y, FitContext(("flip", "grow", "ok"), {"fwd_1": fwd1}, TaskType.BINARY_CLASSIFICATION)
        )

    short_cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, rolling_window=200)
    with pytest.raises(InvalidDataError):
        NumericICIRFilter(short_cfg).fit(
            X, y, FitContext(("flip", "grow", "ok"), {"fwd_1": fwd1}, TaskType.BINARY_CLASSIFICATION)
        )

    X_empty = np.empty((5, 0), dtype=np.float32)
    y_empty = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    f3_empty = NumericICIRFilter(short_cfg).fit(
        X_empty, y_empty, FitContext((), {}, TaskType.BINARY_CLASSIFICATION)
    )
    assert f3_empty.output_names_ == ()
    assert f3_empty.report_ is not None
    assert "skipped: no features left" in f3_empty.report_.notes
