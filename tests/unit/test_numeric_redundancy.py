"""Unit tests for v1.9 numeric branch F4_num (Spearman, dCor, IC-behavior clustering)."""

from __future__ import annotations

import numpy as np
import pytest

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import TaskType
from quantautoml.features.base.filter import FitContext
from quantautoml.features.numeric import (
    DCorCollinearityFilter,
    ICBehaviorClusterFilter,
    SpearmanCollinearityFilter,
    fast_dcor,
    ic_behavior_distance,
)


def test_f4_num_spearman_drops_monotonic_duplicate_keeping_higher_icir() -> None:
    rng = np.random.default_rng(1)
    n = 120
    x1 = rng.normal(0, 1, n).astype(np.float32)
    x2 = (np.exp(0.3 * x1)).astype(np.float32)  # strictly monotonic clone
    x3 = rng.normal(0, 1, n).astype(np.float32)
    X = np.column_stack([x1, x2, x3])
    y = (x1 > 0).astype(np.int32)
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        rolling_window=20,
        spearman_threshold=0.90,
    )
    ctx = FitContext(
        ("x1", "x2", "x3"),
        {"fwd_1": x1},
        TaskType.BINARY_CLASSIFICATION,
        icir_scores={"x1": 2.0, "x2": 1.0, "x3": 0.5},
    )
    f = SpearmanCollinearityFilter(cfg).fit(X, y, ctx)
    assert f.output_names_ == ("x1", "x3")
    assert "x2" in f.report_.dropped


def test_f4_num_dcor_drops_nonlinear_u_shape_duplicate() -> None:
    rng = np.random.default_rng(2)
    n = 160
    x1 = rng.normal(0, 1, n).astype(np.float32)
    x2 = (x1**2).astype(np.float32)  # zero Spearman, high dCor
    X = np.column_stack([x1, x2])
    y = (x1 > 0).astype(np.int32)
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        rolling_window=20,
        dcor_threshold=0.40,
    )
    ctx = FitContext(
        ("x1", "x2"),
        {"fwd_1": x1},
        TaskType.BINARY_CLASSIFICATION,
        icir_scores={"x1": 2.0, "x2": 0.1},
    )
    f = DCorCollinearityFilter(cfg).fit(X, y, ctx)
    assert f.output_names_ == ("x1",)


def test_f4_num_cluster_keeps_top_50_percent_ceil_per_cluster() -> None:
    rng = np.random.default_rng(3)
    n = 240
    fwd = rng.normal(0, 1, n).astype(np.float32)
    # Vary signal sign/strength per 20-bar window so a, b, c share rolling-IC behavior.
    regime = np.repeat(
        np.array([1.0, 0.5, -1.0, 0.2, 1.0, -0.8, 0.0, 0.9, -0.5, 1.0, -1.0, 0.4], dtype=np.float32),
        20,
    )
    shared = (regime * fwd).astype(np.float32)
    a = (shared + rng.normal(0, 0.1, n)).astype(np.float32)
    b = (shared + rng.normal(0, 0.2, n)).astype(np.float32)
    c = (shared + rng.normal(0, 0.3, n)).astype(np.float32)
    d = rng.normal(0, 1, n).astype(np.float32)  # singleton cluster -> 1 kept
    X = np.column_stack([a, b, c, d])
    y = (shared > 0).astype(np.int32)
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        rolling_window=20,
        cluster_distance=0.40,
        cluster_keep_ratio=0.50,
    )
    ctx = FitContext(("a", "b", "c", "d"), {"fwd_1": fwd}, TaskType.BINARY_CLASSIFICATION)
    f = ICBehaviorClusterFilter(cfg).fit(X, y, ctx)
    assert sorted(len(members) for members in f.clusters_.values()) == [1, 3]
    kept_abc = [name for name in f.output_names_ if name in ("a", "b", "c")]
    assert len(kept_abc) == 2
    assert "d" in f.output_names_
    assert f.report_ is not None
    assert len(f.report_.dropped) == 1
    assert f.transform(X).shape == (n, 3)


def test_f4_num_spearman_nan_fallback_and_original_order() -> None:
    rng = np.random.default_rng(4)
    n = 80
    base = rng.normal(0, 1, n).astype(np.float32)
    dup_nan = (2.0 * base).astype(np.float32)
    dup_nan[:5] = np.nan
    other = rng.normal(0, 1, n).astype(np.float32)
    X = np.column_stack([dup_nan, other, base])
    y = (base > 0).astype(np.int32)
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        rolling_window=20,
        spearman_threshold=0.90,
    )
    ctx = FitContext(
        ("dup_nan", "other", "base"),
        {"fwd_1": base},
        TaskType.BINARY_CLASSIFICATION,
        icir_scores={"dup_nan": 0.5, "other": 0.1, "base": 2.0},
        rank_ic_scores={"dup_nan": 0.9, "other": 0.0, "base": 1.0},
    )
    f = SpearmanCollinearityFilter(cfg).fit(X, y, ctx)
    assert f.output_names_ == ("other", "base")
    assert "dup_nan" in f.report_.dropped
    out = f.transform(X)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, X[:, [1, 2]])


def test_f4_num_empty_and_single_feature_edge_cases() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, rolling_window=20)
    X0 = np.empty((40, 0), dtype=np.float32)
    y0 = np.zeros(40, dtype=np.int32)
    ctx0 = FitContext((), {}, TaskType.BINARY_CLASSIFICATION)

    for cls, stage in (
        (SpearmanCollinearityFilter, "f4_num_spearman"),
        (DCorCollinearityFilter, "f4_num_dcor"),
        (ICBehaviorClusterFilter, "f4_num_cluster"),
    ):
        f0 = cls(cfg).fit(X0, y0, ctx0)
        assert f0.output_names_ == ()
        assert f0.report_ is not None
        assert f0.report_.stage == stage
        assert f0.report_.n_in == 0 and f0.report_.n_out == 0
        assert f0.report_.notes == ("skipped: no features left",)
        assert f0.transform(X0).shape == (40, 0)

    X1 = np.arange(40, dtype=np.float32).reshape(40, 1)
    ctx1 = FitContext(("only",), {}, TaskType.BINARY_CLASSIFICATION)
    for cls in (SpearmanCollinearityFilter, DCorCollinearityFilter, ICBehaviorClusterFilter):
        f1 = cls(cfg).fit(X1, y0, ctx1)
        assert f1.output_names_ == ("only",)
        out = f1.transform(X1)
        assert out.dtype == np.float32
        np.testing.assert_array_equal(out, X1)


def test_f4_num_helpers_and_missing_labels_guard() -> None:
    assert fast_dcor(np.array([1.0, 2.0, 3.0], dtype=np.float32), np.array([1.0, 2.0, 3.0], dtype=np.float32)) == 0.0
    assert fast_dcor(np.ones(10, dtype=np.float32), np.arange(10, dtype=np.float32)) == 0.0
    roll = np.array([[0.1, 0.2], [0.2, 0.4], [0.3, 0.6]], dtype=np.float64)
    dist = ic_behavior_distance(roll)
    assert dist.shape == (2, 2)
    np.testing.assert_allclose(dist, np.zeros((2, 2)), atol=1e-12)

    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, rolling_window=10)
    X = np.arange(60, dtype=np.float32).reshape(30, 2)
    y = np.zeros(30, dtype=np.int32)
    ctx = FitContext(("a", "b"), {}, TaskType.BINARY_CLASSIFICATION)
    with pytest.raises(InvalidDataError):
        SpearmanCollinearityFilter(cfg).fit(X, y, ctx)
