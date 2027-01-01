"""Unit tests for v1.9 merged branch stages F5 and F6."""

from __future__ import annotations

import numpy as np
import pytest

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import TaskType
from quantautoml.features.base.filter import FitContext
from quantautoml.features.merged import (
    CrossBranchSUFilter,
    JMIFeatureSelector,
    RegimeSynergyFilter,
    label_regimes,
)


def test_f5_cross_su_drops_cross_branch_duplicate_only() -> None:
    rng = np.random.default_rng(10)
    n = 120
    # num_a & cat_dup are exact proxies; num_b is independent noise
    cat_dup = rng.integers(0, 3, size=n).astype(np.float32)
    num_a = (cat_dup * 10.0).astype(np.float32)
    num_b = rng.normal(0, 1, n).astype(np.float32)
    X = np.column_stack([num_a, num_b, cat_dup])
    y = (cat_dup > 0).astype(np.int32)
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, cross_su_threshold=0.85)
    ctx = FitContext(
        ("num_a", "num_b", "cat_dup"),
        {},
        TaskType.BINARY_CLASSIFICATION,
        is_categorical=(False, False, True),
    )
    f = CrossBranchSUFilter(cfg).fit(X, y, ctx)
    assert len([c for c in f.output_names_ if c in ("num_a", "cat_dup")]) == 1
    assert "num_b" in f.output_names_
    Xt = f.transform(X)
    assert Xt.dtype == np.float32
    assert Xt.shape == (n, len(f.output_names_))


def test_f5_cross_su_single_branch_passthrough() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    y = np.array([0, 1, 0], dtype=np.int32)
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1)
    ctx = FitContext(
        ("a", "b"),
        {},
        TaskType.BINARY_CLASSIFICATION,
        is_categorical=(False, False),
    )
    f = CrossBranchSUFilter(cfg).fit(X, y, ctx)
    assert f.output_names_ == ("a", "b")
    assert f.report_ is not None
    assert f.report_.stage == "f5_cross_su"
    assert "single branch active" in f.report_.notes


def test_f5_regime_synergy_protects_cross_type_xor_pair() -> None:
    rng = np.random.default_rng(11)
    n = 600
    ret_h1 = rng.normal(0, 0.01, n).astype(np.float32)
    num_x = rng.normal(0, 1, n).astype(np.float32)
    cat_x = rng.integers(0, 2, size=n).astype(np.float32)
    noise = rng.normal(0, 1, n).astype(np.float32)
    # Pure XOR between num_x > 0 and cat_x == 1 -> univariate MI ~ 0, cross-type synergy high
    y = ((num_x > 0).astype(np.int32) ^ cat_x.astype(np.int32)).astype(np.int32)
    X = np.column_stack([num_x, noise, cat_x])
    cfg = FeaturesConfig(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        rolling_window=20,
        mi_floor=0.0,
        synergy_delta=0.01,
        synergy_top_k_per_branch=10,
    )
    ctx = FitContext(
        ("num_x", "noise", "cat_x"),
        {"fwd_1": ret_h1},
        TaskType.BINARY_CLASSIFICATION,
        is_categorical=(False, False, True),
    )
    f = RegimeSynergyFilter(cfg).fit(X, y, ctx)
    assert "num_x" in f.output_names_ and "cat_x" in f.output_names_
    assert ("num_x", "cat_x") in f.synergy_pairs_
    assert f.report_ is not None
    assert f.report_.stage == "f5_regime_synergy"


def test_f5_regime_synergy_skips_when_h1_missing() -> None:
    X = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0]], dtype=np.float32)
    y = np.array([0, 1, 0], dtype=np.int32)
    cfg = FeaturesConfig(ic_horizons={5: "fwd_5"}, target_horizon=5)
    ctx = FitContext(
        ("a", "b"),
        {"fwd_5": np.array([0.1, -0.1, 0.2], dtype=np.float32)},
        TaskType.BINARY_CLASSIFICATION,
        is_categorical=(False, True),
    )
    f = RegimeSynergyFilter(cfg).fit(X, y, ctx)
    assert f.output_names_ == ("a", "b")
    assert f.report_ is not None
    assert "skipped: h=1 missing from ic_horizons/labels_aux" in f.report_.notes


def test_label_regimes_is_strictly_causal() -> None:
    rng = np.random.default_rng(7)
    ret = rng.normal(0.0, 0.01, 60).astype(np.float32)
    lab1 = label_regimes(ret, window=5, band=0.5)
    assert lab1.dtype == np.int8
    ret_mod = ret.copy()
    ret_mod[30:] = 10.0
    lab2 = label_regimes(ret_mod, window=5, band=0.5)
    assert np.array_equal(lab1[:31], lab2[:31])
    with pytest.raises(InvalidDataError):
        label_regimes(ret, window=0)
    with pytest.raises(InvalidDataError):
        label_regimes(ret, window=5, band=-0.1)


def test_f6_jmi_selects_max_features_and_is_cardinality_fair() -> None:
    rng = np.random.default_rng(12)
    n = 300
    sig_bool = rng.integers(0, 2, size=n).astype(np.float32)
    sig_num = (sig_bool + rng.normal(0, 0.2, n)).astype(np.float32)
    noise_hi_card = rng.integers(0, 25, size=n).astype(np.float32)
    noise_num = rng.normal(0, 1, n).astype(np.float32)
    X = np.column_stack([sig_num, noise_num, sig_bool, noise_hi_card])
    y = sig_bool.astype(np.int32)
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, min_features=1, max_features=2)
    ctx = FitContext(
        ("sig_num", "noise_num", "sig_bool", "noise_hi_card"),
        {},
        TaskType.BINARY_CLASSIFICATION,
        is_categorical=(False, False, True, True),
    )
    f = JMIFeatureSelector(cfg).fit(X, y, ctx)
    assert len(f.output_names_) == 2
    assert "sig_bool" in f.output_names_ and "sig_num" in f.output_names_
    assert "noise_hi_card" not in f.output_names_
    assert len(f.selected_order_) == 2
    assert f.output_names_ == ("sig_num", "sig_bool")
    Xt = f.transform(X)
    assert Xt.dtype == np.float32
    assert Xt.shape == (n, 2)


def test_merged_stages_empty_and_is_categorical_validation() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, min_features=1, max_features=2)
    X_empty = np.empty((10, 0), dtype=np.float32)
    y = np.array([0, 1] * 5, dtype=np.int32)
    ctx_empty = FitContext((), {}, TaskType.BINARY_CLASSIFICATION)

    for cls in (CrossBranchSUFilter, RegimeSynergyFilter, JMIFeatureSelector):
        f = cls(cfg).fit(X_empty, y, ctx_empty)
        assert f.output_names_ == ()
        assert f.report_ is not None
        assert "skipped: no features left" in f.report_.notes
        assert f.transform(X_empty).shape == (10, 0)

    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    y_short = np.array([0, 1, -1], dtype=np.int32)
    ctx_bad = FitContext(
        ("a", "b"),
        {},
        TaskType.BINARY_CLASSIFICATION,
        is_categorical=(True,),
    )
    for cls in (CrossBranchSUFilter, RegimeSynergyFilter, JMIFeatureSelector):
        with pytest.raises(InvalidDataError):
            cls(cfg).fit(X, y_short, ctx_bad)

    ctx_default = FitContext(("a", "b"), {}, TaskType.BINARY_CLASSIFICATION)
    assert JMIFeatureSelector(cfg).fit(X, y_short, ctx_default).output_names_ == ("a", "b")
