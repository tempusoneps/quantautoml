"""Unit tests for EnsembleConfig and ensemble-related exceptions."""

from pathlib import Path
import pytest
from pydantic import ValidationError

from quantautoml.common.config import EnsembleConfig, load_config
from quantautoml.common.exceptions import (
    CalibrationError,
    EnsembleError,
    OptimizationConvergenceError,
    QuantAutoMLError,
)


def test_ensemble_exceptions_hierarchy() -> None:
    assert issubclass(EnsembleError, QuantAutoMLError)
    assert issubclass(OptimizationConvergenceError, EnsembleError)
    assert issubclass(CalibrationError, EnsembleError)


def test_ensemble_config_defaults() -> None:
    cfg = EnsembleConfig()
    assert cfg.hurdle_ratio == 0.05
    assert cfg.max_ece_threshold == 0.05
    assert cfg.min_temperature == 0.01
    assert cfg.ic_window is None
    assert cfg.random_state == 42
    assert cfg.tune_class_multipliers is True
    assert cfg.max_accuracy_drop == 0.02


def test_ensemble_config_custom_valid() -> None:
    cfg = EnsembleConfig(
        hurdle_ratio=0.08,
        max_ece_threshold=0.03,
        min_temperature=0.85,
        tune_class_multipliers=False,
        max_accuracy_drop=0.05,
        random_state=123,
    )
    assert cfg.hurdle_ratio == 0.08
    assert cfg.max_ece_threshold == 0.03
    assert cfg.min_temperature == 0.85
    assert cfg.tune_class_multipliers is False
    assert cfg.max_accuracy_drop == 0.05
    assert cfg.random_state == 123


def test_ensemble_config_removed_slsqp_bootstrap_fields_rejected() -> None:
    for field, val in (
        ("min_weight", 0.05),
        ("max_weight", 0.60),
        ("n_bootstrap", 200),
        ("bootstrap_sample_ratio", 0.80),
        ("bootstrap_block_size", 20),
        ("shrinkage_factor", 0.10),
    ):
        with pytest.raises(ValidationError):
            EnsembleConfig(**{field: val})  # type: ignore[arg-type]


def test_ensemble_config_invalid_values() -> None:
    with pytest.raises(ValidationError):
        EnsembleConfig(hurdle_ratio=-0.05)
    with pytest.raises(ValidationError):
        EnsembleConfig(max_ece_threshold=0.0)
    with pytest.raises(ValidationError):
        EnsembleConfig(min_temperature=1.5)


def test_pipeline_config_with_ensemble(tmp_path: Path) -> None:
    toml_content = """
    [data]
    features_path = "features.parquet"
    labels_path = "labels.parquet"

    [labels]
    selected = "label_h5"

    [split]
    horizon_h = 5

    [ensemble]
    hurdle_ratio = 0.05
    max_ece_threshold = 0.04
    """
    config_file = tmp_path / "config.toml"
    config_file.write_text(toml_content)

    cfg = load_config(config_file)
    assert cfg.ensemble is not None
    assert isinstance(cfg.ensemble, EnsembleConfig)
    assert cfg.ensemble.hurdle_ratio == 0.05
    assert cfg.ensemble.max_ece_threshold == 0.04


def test_ensemble_config_ic_window_default_and_custom(tmp_path: Path) -> None:
    assert EnsembleConfig().ic_window is None
    assert EnsembleConfig(ic_window=500).ic_window == 500
    toml_content = """
    [data]
    features_path = "features.parquet"
    labels_path = "labels.parquet"

    [labels]
    selected = "label_h5"

    [split]
    horizon_h = 5

    [ensemble]
    ic_window = 300
    """
    cfg_file = tmp_path / "cfg_icw.toml"
    cfg_file.write_text(toml_content, encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg.ensemble is not None and cfg.ensemble.ic_window == 300


@pytest.mark.parametrize("w", [19, 0, -5])
def test_ensemble_config_ic_window_below_20_rejected(w: int) -> None:
    with pytest.raises(ValidationError):
        EnsembleConfig(ic_window=w)
