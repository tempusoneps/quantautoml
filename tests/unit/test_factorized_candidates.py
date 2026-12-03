"""Unit tests for Task 3: FactorizedGBDCandidate & GBDT sample_weight support."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import ModelsConfig
from quantautoml.common.types import TaskType
from quantautoml.models.candidates import LightGBMCandidate, create_candidate
from quantautoml.models.factorized import FactorizedGBDCandidate


def _make_5class_skewed(n: int = 800, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    vol = np.abs(X[:, 0])
    direction = X[:, 1]
    u = rng.uniform(0.0, 1.0, size=n)
    p_pos = 1.0 / (1.0 + np.exp(-1.5 * direction))
    is_pos = rng.uniform(0.0, 1.0, size=n) < p_pos
    y = np.empty(n, dtype=np.int32)
    for i in range(n):
        p_tail = 0.04 + 0.16 * min(float(vol[i]), 2.0)
        p_sl = 0.28
        if u[i] < p_tail:
            y[i] = 4 if is_pos[i] else 0
        elif u[i] < p_tail + p_sl:
            y[i] = 2
        else:
            y[i] = 3 if is_pos[i] else 1
    return X, y


def test_models_config_factorized_defaults_and_validation() -> None:
    cfg = ModelsConfig()
    assert cfg.multiclass_mode == "factorized"
    assert cfg.regime_balance_power == pytest.approx(0.5)
    assert cfg.direction_tier_power == pytest.approx(1.0)
    with pytest.raises(ValidationError):
        ModelsConfig(multiclass_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ModelsConfig(regime_balance_power=1.5)
    with pytest.raises(ValidationError):
        ModelsConfig(direction_tier_power=2.5)


def test_create_candidate_defaults_flat_and_opts_into_factorized() -> None:
    flat = create_candidate("lightgbm", TaskType.MULTICLASS_CLASSIFICATION)
    assert isinstance(flat, LightGBMCandidate)
    fac = create_candidate(
        "lightgbm",
        TaskType.MULTICLASS_CLASSIFICATION,
        multiclass_mode="factorized",
        regime_balance_power=0.5,
        direction_tier_power=1.0,
    )
    assert isinstance(fac, FactorizedGBDCandidate)


@pytest.mark.parametrize("model_name", ["lightgbm", "xgboost", "catboost"])
def test_factorized_5class_fit_predict_and_bayes_prior_recovery(model_name: str) -> None:
    X, y = _make_5class_skewed(n=800, seed=7)
    cand = create_candidate(
        model_name,
        TaskType.MULTICLASS_CLASSIFICATION,
        params={"n_estimators": 20, "learning_rate": 0.05},
        random_state=42,
        multiclass_mode="factorized",
        regime_balance_power=0.5,
        direction_tier_power=1.0,
    )
    assert isinstance(cand, FactorizedGBDCandidate)
    cand.fit(X, y)
    assert cand.is_factorized_ is True
    assert cand.regime_head_ is not None and cand.direction_head_ is not None
    assert cand.regime_states_ == [0, 1, 2]

    probs = cand.predict_proba(X)
    scores = cand.predict(X)
    assert probs.shape == (len(X), 5) and probs.dtype == np.float32
    assert scores.shape == (len(X),) and scores.dtype == np.float32
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X), dtype=np.float32), atol=1e-5)

    # Bayes prior-shift inversion recovers empirical regime priors (z=0,1,2) closely
    emp_z0 = float(np.mean(y == 2))
    emp_z2 = float(np.mean((y == 0) | (y == 4)))
    pred_z0 = float(np.mean(probs[:, 2]))
    pred_z2 = float(np.mean(probs[:, 0] + probs[:, 4]))
    assert abs(pred_z0 - emp_z0) < 0.08
    assert abs(pred_z2 - emp_z2) < 0.08


@pytest.mark.parametrize("model_name", ["lightgbm", "xgboost", "catboost"])
def test_factorized_3class_uses_binary_regime_head(model_name: str) -> None:
    X, y5 = _make_5class_skewed(n=400, seed=13)
    y3 = np.where(y5 == 2, 1, np.where(y5 < 2, 0, 2)).astype(np.int32)
    cand = create_candidate(
        model_name,
        TaskType.MULTICLASS_CLASSIFICATION,
        params={"n_estimators": 15, "learning_rate": 0.05},
        random_state=42,
        multiclass_mode="factorized",
    )
    assert isinstance(cand, FactorizedGBDCandidate)
    cand.fit(X, y3)
    assert cand.is_factorized_ is True
    assert cand.regime_head_ is not None
    assert cand.regime_head_.task_type == TaskType.BINARY_CLASSIFICATION
    probs = cand.predict_proba(X)
    assert probs.shape == (len(X), 3) and probs.dtype == np.float32
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X), dtype=np.float32), atol=1e-5)


def test_factorized_fallback_on_even_classes_binary_and_unlabeled_filtering() -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(size=(240, 4)).astype(np.float32)

    # Even C=4 -> fallback to flat
    y4 = rng.integers(0, 4, size=240, dtype=np.int32)
    c4 = FactorizedGBDCandidate(
        "lightgbm", TaskType.MULTICLASS_CLASSIFICATION, params={"n_estimators": 10}
    ).fit(X, y4)
    assert c4.is_factorized_ is False
    assert c4.predict_proba(X).shape == (240, 4)

    # UNLABELED = -1 rows filtered out before encoding 5 classes
    X5, y5 = _make_5class_skewed(n=300, seed=29)
    y5_unlab = y5.copy()
    y5_unlab[::15] = -1
    c5 = FactorizedGBDCandidate(
        "lightgbm", TaskType.MULTICLASS_CLASSIFICATION, params={"n_estimators": 10}
    ).fit(X5, y5_unlab)
    assert c5.is_factorized_ is True
    assert c5.classes_ is not None and len(c5.classes_) == 5
    assert c5.predict_proba(X5).shape == (300, 5)
