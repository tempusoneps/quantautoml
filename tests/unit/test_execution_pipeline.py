"""Fast contract tests for modular ExecutionPipeline, stages, Cal-prior centering, and negative exit_multiplier."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import ExecutionConfig
from quantautoml.execution.contracts import PolicyArtifact
from quantautoml.execution.policies import CostAwareDeadzonePolicy


def test_execution_config_modular_fields_and_negative_exit_multiplier() -> None:
    default_cfg = ExecutionConfig()
    assert default_cfg.pipeline_preset == "standard"
    assert default_cfg.edge_cal_center is False

    cfg = ExecutionConfig(
        pipeline_preset="pure_proba",
        edge_cal_center=True,
        exit_multiplier_grid=[-1.0, 0.0, 0.5],
    )
    assert cfg.pipeline_preset == "pure_proba"
    assert cfg.edge_cal_center is True
    assert cfg.exit_multiplier_grid == [-1.0, 0.0, 0.5]

    with pytest.raises(ValidationError):
        ExecutionConfig(pipeline_preset="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExecutionConfig(exit_multiplier_grid=[float("nan")])


def test_policy_artifact_optional_modular_fields_defaults() -> None:
    art = PolicyArtifact(
        policy_name="cost_aware_deadzone",
        classes=[-1.0, 0.0, 1.0],
        class_means_bps=[-20.0, 0.0, 20.0],
        edge_horizon=5,
        policy_params={"cost_multiplier": 3.0, "exit_multiplier": -1.0},
        rebalance_delta=0.0,
        vol_target_annual=None,
        vol_lookback=10,
        periods_per_year=12000.0,
        min_confidence=0.0,
        execution_price="next_open",
        fitted_on_segments=["cal_a"],
        selected_on_segment="val",
    )
    assert art.edge_bias_bps == 0.0
    assert art.pipeline_preset == "standard"
    assert art.stages == []


def test_cost_aware_deadzone_allows_negative_exit_multiplier_reversal_hysteresis() -> None:
    pol = CostAwareDeadzonePolicy(cost_multiplier=3.0, exit_multiplier=-1.0)
    # cost_bps=2.5 -> enter_thr=+7.5, exit_thr=-2.5
    edges = np.array([8.0, 1.0, -1.0, -2.5, -8.0, 0.0, 2.5], dtype=np.float64)
    scores = np.zeros(len(edges), dtype=np.float32)
    w = pol.generate(scores, edges, cost_bps=2.5)
    # Holds Long across 1.0 and -1.0; exits at -2.5; enters Short at -8.0; holds across 0.0; exits at +2.5
    np.testing.assert_allclose(w, [1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0])

    with pytest.raises(ValueError):
        CostAwareDeadzonePolicy(cost_multiplier=3.0, exit_multiplier=-3.5)
