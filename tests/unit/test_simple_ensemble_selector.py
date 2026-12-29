"""Fast unit contract tests for SimpleEnsembleSelector (Phase 04)."""

from __future__ import annotations

import numpy as np
import pytest

from quantautoml.common.config import EnsembleConfig
from quantautoml.ensemble import EnsembleWeightsResult, SimpleEnsembleSelector


def test_simple_ensemble_selector_single_model_contract() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=80).astype(np.int32)
    preds = rng.uniform(0.1, 0.9, size=(80, 1)).astype(np.float32)

    res = SimpleEnsembleSelector(EnsembleConfig()).fit(preds, y)
    assert isinstance(res, EnsembleWeightsResult)
    assert res.weights == [1.0]
    assert res.is_ensemble_accepted is True
    assert res.hurdle_ratio_achieved == 0.0
    assert res.fallback_reason is None
    assert len(res.single_model_scores) == 1


def test_simple_ensemble_selector_equal_weights_vs_fallback_contract() -> None:
    n = 120
    t = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    y = (t > 0.0).astype(np.int32)
    # Two complementary signals whose average is cleaner than either individual model
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.8, size=n).astype(np.float32)
    preds = np.column_stack([t + noise, t - noise]).astype(np.float32)

    accepted = SimpleEnsembleSelector(EnsembleConfig(hurdle_ratio=0.05)).fit(
        preds, y, single_model_scores=[0.40, 0.35]
    )
    assert accepted.is_ensemble_accepted is True
    assert accepted.weights == pytest.approx([0.5, 0.5])
    assert accepted.fallback_reason is None

    rejected = SimpleEnsembleSelector(EnsembleConfig(hurdle_ratio=10.0)).fit(
        preds, y, single_model_scores=[0.40, 0.35]
    )
    assert rejected.is_ensemble_accepted is False
    assert rejected.weights == [1.0, 0.0]
    assert rejected.fallback_reason is not None


def test_simple_ensemble_selector_rejects_invalid_inputs() -> None:
    selector = SimpleEnsembleSelector(EnsembleConfig())
    with pytest.raises(ValueError):
        selector.fit(np.ones(10, dtype=np.float32), np.ones(10, dtype=np.int32))
    with pytest.raises(ValueError):
        selector.fit(np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=np.int32))
    with pytest.raises(ValueError):
        selector.fit(np.ones((10, 2), dtype=np.float32), np.ones(9, dtype=np.int32))
