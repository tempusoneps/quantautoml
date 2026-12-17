"""Fast schema and interface contract tests for dual_gbdt + dual-head Optuna architecture."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from quantautoml.common.config import FeaturesConfig, ModelsConfig


def test_dual_gbdt_features_config_defaults_and_validation() -> None:
    cfg = FeaturesConfig(
        mode="dual_gbdt",
        dual_regime_max_features=20,
        dual_direction_max_features=18,
        dual_direction_use_f3=False,
        dual_regime_balance_power=0.5,
        dual_direction_tier_power=1.0,
    )
    assert cfg.mode == "dual_gbdt"
    assert cfg.dual_regime_max_features == 20
    assert cfg.dual_direction_max_features == 18
    assert cfg.dual_direction_use_f3 is False

    # When dual_direction_use_f3=True, ic_horizons + target_horizon are required
    with pytest.raises(ValidationError):
        FeaturesConfig(mode="dual_gbdt", dual_direction_use_f3=True)

    # Invalid bounds rejected
    with pytest.raises(ValidationError):
        FeaturesConfig(mode="dual_gbdt", dual_regime_max_features=0)


def test_dual_head_models_config_defaults_and_validation() -> None:
    cfg = ModelsConfig(
        tuning_objective="dual_head",
        regime_tuning_trials=30,
        regime_complexity_penalty=0.02,
        direction_logloss_weight=0.25,
        tournament_logloss_weight=0.25,
    )
    assert cfg.tuning_objective == "dual_head"
    assert cfg.regime_tuning_trials == 30
    assert cfg.regime_complexity_penalty == 0.02

    default_cfg = ModelsConfig()
    assert default_cfg.tuning_objective == "ic_sharpe"

    with pytest.raises(ValidationError):
        ModelsConfig(tuning_objective="invalid_obj")  # type: ignore[arg-type]
