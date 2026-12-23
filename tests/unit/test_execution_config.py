"""Unit tests for ExecutionConfig and ExecutionError."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from quantautoml.common.config import ExecutionConfig, PipelineConfig, load_config
from quantautoml.common.exceptions import ExecutionError, QuantAutoMLError


def test_execution_error_inherits_from_base() -> None:
    err = ExecutionError("bad policy")
    assert isinstance(err, QuantAutoMLError)
    assert str(err) == "bad policy"


def test_execution_config_defaults() -> None:
    cfg = ExecutionConfig()
    assert cfg.enabled is True
    assert cfg.mode == "select"
    assert cfg.candidates == [
        "risk_adjusted_ev",
        "cost_aware_deadzone",
        "neutral_cross",
        "continuous_vol_target",
    ]
    assert cfg.ev_z_enter_grid == [0.03, 0.06, 0.10, 0.15]
    assert cfg.ev_z_exit_grid == [0.0, 0.02, 0.05]
    assert cfg.session_bar_minutes == 5
    assert cfg.edge_horizon == 21
    assert cfg.execution_price == "next_open"
    assert cfg.hurdle_ratio == pytest.approx(0.05)


def test_execution_config_rejects_unknown_candidate() -> None:
    with pytest.raises(ValidationError, match="Unknown execution policy"):
        ExecutionConfig(candidates=["cost_aware_deadzone", "magic_policy"])


def test_execution_config_rejects_empty_candidates() -> None:
    with pytest.raises(ValidationError, match="cannot be empty"):
        ExecutionConfig(candidates=[])


def test_execution_config_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ExecutionConfig(nonexistent_field=123)  # type: ignore[call-arg]


def test_execution_config_rejects_nonpositive_grids() -> None:
    with pytest.raises(ValidationError):
        ExecutionConfig(cost_multiplier_grid=[0.0, 2.0])
    with pytest.raises(ValidationError):
        ExecutionConfig(rebalance_delta_grid=[-0.1])
    with pytest.raises(ValidationError):
        ExecutionConfig(min_trades_per_day=0.0)
    with pytest.raises(ValidationError):
        ExecutionConfig(meta_label_prune_quantiles=[])
    with pytest.raises(ValidationError):
        ExecutionConfig(meta_label_prune_quantiles=[0.0, 1.0])


def test_execution_config_accepts_automl_trade_floor_and_prune_quantiles() -> None:
    cfg = ExecutionConfig(
        min_trades_per_day=0.6,
        meta_label_prune_quantiles=[0.0, 0.2, 0.35, 0.5],
        auto_debias=True,
        edge_center_window=500,
    )
    assert cfg.min_trades_per_day == pytest.approx(0.6)
    assert cfg.meta_label_prune_quantiles == [0.0, 0.2, 0.35, 0.5]
    assert cfg.edge_center_window == 500


def test_pipeline_config_accepts_optional_execution_section(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
[data]
features_path = "f.parquet"
labels_path = "l.csv"

[labels]
selected = "tb5_label"

[split]
horizon_h = 52

[execution]
enabled = true
mode = "select"
candidates = ["cost_aware_deadzone", "neutral_cross"]
edge_horizon = 21
execution_price = "next_open"
""",
        encoding="utf-8",
    )
    loaded = load_config(cfg_path)
    assert isinstance(loaded, PipelineConfig)
    assert loaded.execution is not None
    assert loaded.execution.edge_horizon == 21
    assert loaded.execution.candidates == ["cost_aware_deadzone", "neutral_cross"]
