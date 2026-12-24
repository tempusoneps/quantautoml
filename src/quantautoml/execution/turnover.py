"""Stage 3: Turnover control via causal No-Trade Band."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


class NoTradeBandController:
    """Suppresses micro-churn: keeps ``w_{t-1}`` unless ``|w_target - w_{t-1}| >= delta``."""

    def __init__(self, delta: float = 0.0) -> None:
        if delta < 0.0 or delta > 2.0:
            raise ValueError("delta must be in [0, 2]")
        self.delta = float(delta)
        self._prev: float = 0.0

    def reset(self) -> None:
        self._prev = 0.0

    def step(self, target_weight: float) -> float:
        if not math.isfinite(target_weight):
            self._prev = 0.0
            return 0.0
        if self.delta == 0.0 or abs(target_weight - self._prev) >= self.delta:
            self._prev = -1.0 if target_weight < -1.0 else (1.0 if target_weight > 1.0 else float(target_weight))
        return self._prev

    def apply(self, raw_weights: NDArray[np.float64]) -> NDArray[np.float64]:
        self.reset()
        out = np.empty(len(raw_weights), dtype=np.float64)
        for t, w in enumerate(raw_weights):
            out[t] = self.step(float(w))
        return out
