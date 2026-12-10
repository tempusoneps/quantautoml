"""BootstrapShrinkageEngine accepts an injected weight optimizer; default stays SmoothSLSQP."""

from __future__ import annotations

import numpy as np
import pytest

from quantautoml.common.config import EnsembleConfig
from quantautoml.ensemble.bootstrap import BootstrapShrinkageEngine
from quantautoml.ensemble.slsqp import SmoothSLSQPOptimizer


def _data(n: int = 500, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y = rng.standard_normal(n).astype(np.float32)
    preds = np.column_stack(
        [(y + s * rng.standard_normal(n)).astype(np.float32) for s in (0.3, 0.6, 0.9)[:k]]
    )
    return preds, y


class _FixedOptimizer:
    def __init__(self) -> None:
        self.calls = 0

    def optimize(self, predictions: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        self.calls += 1
        k = predictions.shape[1]
        return np.full(k, 1.0 / k, dtype=np.float32)


def test_bootstrap_engine_uses_injected_optimizer() -> None:
    preds, y = _data()
    opt = _FixedOptimizer()
    engine = BootstrapShrinkageEngine(EnsembleConfig(n_bootstrap=10), optimizer_factory=lambda cfg: opt)
    res = engine.fit(preds, y)
    assert opt.calls == 10
    assert sum(res.weights) == pytest.approx(1.0)


def test_bootstrap_engine_default_optimizer_is_smooth_slsqp(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    orig = SmoothSLSQPOptimizer.optimize

    def spy(self: SmoothSLSQPOptimizer, predictions: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        calls.append(1)
        return orig(self, predictions, y_true)

    monkeypatch.setattr(SmoothSLSQPOptimizer, "optimize", spy)
    preds, y = _data()
    BootstrapShrinkageEngine(EnsembleConfig(n_bootstrap=10)).fit(preds, y)
    assert len(calls) >= 10
