import pydantic
import pytest

from quantautoml.common.config import ModelsConfig, load_config
from quantautoml.common.exceptions import ModelError, QuantAutoMLError, TournamentError, TuningError


def test_model_exceptions_hierarchy() -> None:
    assert issubclass(ModelError, QuantAutoMLError)
    assert issubclass(TournamentError, ModelError)
    assert issubclass(TuningError, ModelError)


_MODELS_TOML = (
    "\n[models]\n"
    'model = "lightgbm"\n'
    "tuning_trials = 30\n"
    "n_wf_folds = 5\n"
    "complexity_penalty = 0.05\n"
    "random_state = 42\n"
)


def test_models_section_parses_defaults(write_toml, valid_toml: str) -> None:
    cfg = load_config(write_toml(valid_toml + "\n[models]\n"))
    assert cfg.models is not None
    assert cfg.models.model is None
    assert cfg.models.enabled_models == ["catboost"]
    assert cfg.models.tuning_trials == 30
    assert cfg.models.regime_tuning_trials == 25
    assert cfg.models.n_wf_folds == 5
    assert cfg.models.complexity_penalty == 0.25
    assert cfg.models.random_state == 42


def test_models_section_parses_single_model_selector(write_toml, valid_toml: str) -> None:
    cfg = load_config(write_toml(valid_toml + _MODELS_TOML))
    assert cfg.models is not None
    assert cfg.models.model == "lightgbm"
    assert cfg.models.enabled_models == ["lightgbm"]


@pytest.mark.parametrize("model_name", ["catboost", "lightgbm", "xgboost"])
def test_models_single_model_choice(model_name: str) -> None:
    cfg = ModelsConfig(model=model_name)  # type: ignore[arg-type]
    assert cfg.enabled_models == [model_name]


def test_models_conflict_between_model_and_enabled_models_rejected() -> None:
    with pytest.raises(pydantic.ValidationError):
        ModelsConfig(model="catboost", enabled_models=["lightgbm"])


def test_models_missing_is_none(write_toml, valid_toml: str) -> None:
    cfg = load_config(write_toml(valid_toml))
    assert cfg.models is None


@pytest.mark.parametrize("trials", [0, -1])
def test_invalid_trials_rejected(trials: int) -> None:
    with pytest.raises(pydantic.ValidationError):
        ModelsConfig(tuning_trials=trials)


def test_removed_tournament_and_refit_fields_rejected() -> None:
    with pytest.raises(pydantic.ValidationError):
        ModelsConfig(tournament_trials=10)  # type: ignore[call-arg]
    with pytest.raises(pydantic.ValidationError):
        ModelsConfig(diversity_threshold=0.88)  # type: ignore[call-arg]
    with pytest.raises(pydantic.ValidationError):
        ModelsConfig(refit_on_train_cal=True)  # type: ignore[call-arg]


def test_invalid_enabled_models_rejected() -> None:
    with pytest.raises(pydantic.ValidationError):
        ModelsConfig(enabled_models=["random_forest"])

    with pytest.raises(pydantic.ValidationError):
        ModelsConfig(enabled_models=[])


def test_models_config_ic_window_default_and_custom(write_toml, valid_toml: str) -> None:
    assert ModelsConfig().ic_window is None
    assert ModelsConfig(ic_window=500).ic_window == 500
    cfg = load_config(write_toml(valid_toml + "\n[models]\nic_window = 250\n"))
    assert cfg.models is not None and cfg.models.ic_window == 250


@pytest.mark.parametrize("w", [19, 0, -5])
def test_models_config_ic_window_below_20_rejected(w: int) -> None:
    with pytest.raises(pydantic.ValidationError):
        ModelsConfig(ic_window=w)
