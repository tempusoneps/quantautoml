"""Fast contract tests for automated Train-only feature hygiene gates (RULE-1, RULE-5)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.types import TaskType
from quantautoml.features.base import FitContext, StationarityFilter
from quantautoml.features.funnel_8.dual_gbdt import DualHeadGBDTFilter
from quantautoml.features.funnel_8.ic_stability import ICStabilityFilter


def _make_ctx(names: tuple[str, ...], *, fwd_ret: np.ndarray | None = None) -> FitContext:
    aux = {} if fwd_ret is None else {"fwd_ret_5": fwd_ret.astype(np.float32)}
    return FitContext(
        feature_names=names,
        labels_aux=aux,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        n_classes=5,
    )


def test_features_config_auto_hygiene_defaults_and_validation() -> None:
    cfg = FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5)
    assert cfg.max_adjacent_equal_ratio is None
    assert cfg.max_unconditional_drift is None
    assert cfg.max_temporal_eta2 is None
    assert cfg.temporal_eta2_blocks == 8
    assert cfg.dual_direction_max_temporal_eta2 is None
    assert cfg.min_ic_sign_consistency is None

    valid = FeaturesConfig(
        mode="dual_gbdt",
        ic_horizons={5: "fwd_ret_5"},
        target_horizon=5,
        dual_direction_use_f3=True,
        max_adjacent_equal_ratio=0.85,
        max_unconditional_drift=1.20,
        max_temporal_eta2=0.25,
        temporal_eta2_blocks=8,
        dual_direction_max_temporal_eta2=0.12,
        min_ic_sign_consistency=0.75,
    )
    assert valid.max_adjacent_equal_ratio == pytest.approx(0.85)

    with pytest.raises(ValidationError):
        FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5, max_adjacent_equal_ratio=1.0)
    with pytest.raises(ValidationError):
        FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5, max_unconditional_drift=0.0)
    with pytest.raises(ValidationError):
        FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5, max_temporal_eta2=1.0)
    with pytest.raises(ValidationError):
        FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5, min_ic_sign_consistency=0.0)


def test_stationarity_filter_auto_gates_toggle_independently() -> None:
    rng = np.random.default_rng(42)
    n = 400
    clean = rng.normal(0.0, 1.0, size=n)
    # 1. Step-function / day-ID feature (constant in blocks of 25 bars -> adj_eq ~ 0.96)
    step_feat = np.repeat(np.arange(n // 25, dtype=np.float64) % 5, 25)
    # 2. Unconditional mean-shift feature with low lag-1 autocorr (not caught by AND unit-root gate)
    uncond_drift = rng.normal(0.0, 0.5, size=n) + np.repeat([0.0, 0.0, 0.0, 4.0], n // 4)
    # 3. Time-proxy feature with moderate drift but high ANOVA eta^2 across 8 blocks
    time_proxy = rng.normal(0.0, 0.5, size=n) + np.repeat(np.linspace(-1.0, 1.0, 8), n // 8)

    X = np.column_stack([clean, step_feat, uncond_drift, time_proxy]).astype(np.float32)
    y = np.zeros(n, dtype=np.int32)
    names = ("clean", "step_feat", "uncond_drift", "time_proxy")
    ctx = _make_ctx(names)

    # All new gates OFF -> keeps all 4 (unit-root AND gate doesn't trigger on low-rho1 cols)
    cfg_off = FeaturesConfig(
        ic_horizons={5: "fwd_ret_5"},
        target_horizon=5,
        max_temporal_drift=1.5,
        max_lag1_autocorr=0.995,
    )
    f_off = StationarityFilter(cfg_off).fit(X, y, ctx)
    assert f_off.output_names_ == names

    # Enable step-function gate only
    cfg_step = cfg_off.model_copy(update={"max_adjacent_equal_ratio": 0.85})
    f_step = StationarityFilter(cfg_step).fit(X, y, ctx)
    assert "step_feat" not in f_step.output_names_
    assert "clean" in f_step.output_names_
    assert "adjacent_equal_ratio" in f_step.report_.dropped["step_feat"]  # type: ignore[union-attr]

    # Enable unconditional drift gate only
    cfg_drift = cfg_off.model_copy(update={"max_unconditional_drift": 1.2})
    f_drift = StationarityFilter(cfg_drift).fit(X, y, ctx)
    assert "uncond_drift" not in f_drift.output_names_
    assert "clean" in f_drift.output_names_

    # Enable temporal eta^2 gate only
    cfg_eta = cfg_off.model_copy(update={"max_temporal_eta2": 0.25, "temporal_eta2_blocks": 8})
    f_eta = StationarityFilter(cfg_eta).fit(X, y, ctx)
    assert "time_proxy" not in f_eta.output_names_
    assert "clean" in f_eta.output_names_
    assert "temporal_eta2" in f_eta.report_.dropped["time_proxy"]  # type: ignore[union-attr]


def test_ic_stability_min_ic_sign_consistency_gate() -> None:
    rng = np.random.default_rng(7)
    n = 400
    fwd = rng.normal(0.0, 0.01, size=n)
    # Consistent signal across all 4 blocks
    consistent = fwd * 5.0 + rng.normal(0.0, 0.01, size=n)
    # Regime-flipping signal: strongly positive in blocks 0-1, negative in blocks 2-3 (mean still > 0)
    flipping = np.empty(n, dtype=np.float64)
    flipping[:200] = fwd[:200] * 10.0 + rng.normal(0.0, 0.01, size=200)
    flipping[200:] = -fwd[200:] * 3.0 + rng.normal(0.0, 0.01, size=200)

    X = np.column_stack([consistent, flipping]).astype(np.float32)
    y = np.zeros(n, dtype=np.int32)
    ctx = _make_ctx(("consistent", "flipping"), fwd_ret=fwd)

    cfg = FeaturesConfig(
        ic_horizons={5: "fwd_ret_5"},
        target_horizon=5,
        rolling_window=20,
        icir_min=0.1,
        fdr_alpha=0.05,
        regime_max_features=0,
        stationarity_blocks=4,
        min_ic_sign_consistency=0.75,
    )
    f3 = ICStabilityFilter(cfg).fit(X, y, ctx)
    assert "consistent" in f3.output_names_
    assert "flipping" not in f3.output_names_
    assert "block_sign_consistency" in f3.report_.dropped["flipping"]  # type: ignore[union-attr]


def test_dual_head_direction_max_temporal_eta2_preserves_regime_vol() -> None:
    rng = np.random.default_rng(13)
    n = 240
    # 5-class synthetic target with regime tied to slow_vol and direction tied to dir_clean
    slow_vol = np.repeat(np.linspace(0.5, 2.5, 8), n // 8) + rng.normal(0.0, 0.1, size=n)
    dir_clean = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.0, size=n)
    # Encoded 5-class target {0, 1, 2, 3, 4} (mid=2 is neutral; -1 is reserved for UNLABELED)
    y = np.full(n, 2, dtype=np.int32)
    high_vol = slow_vol > 1.5
    y[high_vol & (dir_clean > 0.0)] = 4
    y[high_vol & (dir_clean <= 0.0)] = 0
    y[~high_vol & (dir_clean > 0.5)] = 3
    y[~high_vol & (dir_clean < -0.5)] = 1

    X = np.column_stack([slow_vol, dir_clean, noise]).astype(np.float32)
    ctx = _make_ctx(("slow_vol", "dir_clean", "noise"))
    cfg = FeaturesConfig(
        mode="dual_gbdt",
        gbdt_mix_models=["lightgbm"],
        gbdt_mix_n_estimators=15,
        gbdt_mix_max_depth=3,
        dual_regime_max_features=2,
        dual_direction_max_features=2,
        dual_direction_use_f3=False,
        dual_direction_max_temporal_eta2=0.15,
        temporal_eta2_blocks=8,
    )
    f_dual = DualHeadGBDTFilter(cfg).fit(X, y, ctx)
    assert f_dual.regime_features_ is not None
    assert f_dual.direction_features_ is not None
    # slow_vol stays eligible for Regime head, but is excluded from Direction head by eta2 gate
    assert "slow_vol" in f_dual.regime_features_
    assert "slow_vol" not in f_dual.direction_features_
    assert "dir_clean" in f_dual.direction_features_
