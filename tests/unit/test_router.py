"""Unit tests for F0 TypeRouter."""

from __future__ import annotations

import numpy as np
import pytest

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import FeatureSelectionError, InvalidDataError
from quantautoml.common.types import TaskType
from quantautoml.features.base.filter import FitContext
from quantautoml.features.base.router import TypeRouter


def test_type_router_splits_bool_string_low_unique_int_vs_float() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, cat_max_unique=5)
    X = np.array(
        [
            [0.1, 0.0, 1.0, 10.0, 1.0, np.nan],
            [0.2, 1.0, 2.0, 20.0, 2.0, np.nan],
            [0.3, 0.0, 0.0, 10.0, 3.0, np.nan],
            [0.4, 1.0, 1.0, 30.0, 4.0, np.nan],
            [0.5, 0.0, 2.0, 10.0, 5.0, np.nan],
            [0.6, 1.0, 0.0, 20.0, 6.0, np.nan],
        ],
        dtype=np.float32,
    )
    ctx = FitContext(
        feature_names=("cont", "is_flag", "regime_str", "low_int", "high_int", "all_nan"),
        labels_aux={},
        task_type=TaskType.BINARY_CLASSIFICATION,
        bool_columns=("is_flag",),
        string_columns=("regime_str",),
    )
    router = TypeRouter(cfg).fit(X, ctx)
    assert router.cat_names_ == ("is_flag", "regime_str", "low_int")
    assert router.num_names_ == ("cont", "high_int", "all_nan")
    X_num, X_cat = router.split(X)
    assert X_num.shape == (6, 3) and X_cat.shape == (6, 3)
    assert X_num.dtype == np.float32 and X_cat.dtype == np.float32
    assert router.report_.stage == "f0_router"
    assert router.report_.n_in == 6 and router.report_.n_out == 6
    assert router.report_.dropped == {}
    assert router.report_.notes == ("numeric=3", "categorical=3")


def test_type_router_edge_cases_and_validation() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, cat_max_unique=2)
    router = TypeRouter(cfg)
    X_empty_cols = np.empty((3, 0), dtype=np.float32)
    with pytest.raises(FeatureSelectionError):
        router.split(X_empty_cols)

    ctx = FitContext(
        feature_names=("a",),
        labels_aux={},
        task_type=TaskType.BINARY_CLASSIFICATION,
    )
    with pytest.raises(InvalidDataError):
        router.fit(np.zeros((3, 1), dtype=np.float64), ctx)
    with pytest.raises(InvalidDataError):
        router.fit(np.zeros(3, dtype=np.float32), ctx)
    with pytest.raises(InvalidDataError):
        router.fit(np.zeros((3, 2), dtype=np.float32), ctx)

    # All-numeric input leaves empty categorical matrix with shape (N, 0)
    X_num_only = np.array([[0.1], [0.2], [0.3]], dtype=np.float32)
    router.fit(X_num_only, ctx)
    X_num, X_cat = router.split(X_num_only)
    assert X_num.shape == (3, 1) and X_cat.shape == (3, 0)
    assert X_cat.dtype == np.float32

    with pytest.raises(FeatureSelectionError):
        router.split(np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(FeatureSelectionError):
        router.split(X_num_only.astype(np.float64))


def test_type_router_near_integer_float32_routes_to_numeric() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, cat_max_unique=5)
    X = np.array(
        [
            [1.0000005, 10.0],
            [2.0000005, 20.0],
            [1.0000005, 10.0],
            [2.0000005, 20.0],
        ],
        dtype=np.float32,
    )
    ctx = FitContext(
        feature_names=("near_int", "exact_int"),
        labels_aux={},
        task_type=TaskType.BINARY_CLASSIFICATION,
    )
    router = TypeRouter(cfg).fit(X, ctx)
    assert router.num_names_ == ("near_int",)
    assert router.cat_names_ == ("exact_int",)
