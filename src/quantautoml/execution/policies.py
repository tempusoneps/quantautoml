"""Stage 2: Pluggable Predict-to-Order position policies (strictly causal, batch + streaming)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class BaseOrderPolicy(ABC):
    """Stateful causal policy turning (score_t, edge_bps_t, cost_bps) -> target weight in [-1, 1]."""

    name: str
    complexity: float = 1.0

    @abstractmethod
    def reset(self) -> None:
        """Reset internal streaming state."""

    @abstractmethod
    def step(
        self,
        *,
        score_t: float,
        edge_bps_t: float,
        cost_bps: float,
        std_bps_t: float = 0.0,
        tau_rem: float = 1.0,
    ) -> float:
        """Advance one bar causally and return raw target weight in ``[-1.0, +1.0]``."""

    @abstractmethod
    def params_dict(self) -> dict[str, float | int | str | bool | None]:
        """Serializable parameters for PolicyArtifact."""

    def generate(
        self,
        scores: NDArray[np.float32],
        edge_bps: NDArray[np.float64],
        cost_bps: float,
        *,
        std_bps: NDArray[np.float64] | None = None,
        tau_rem: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Generate full series using the exact same causal state machine as ``step()``."""
        self.reset()
        n = len(scores)
        out = np.empty(n, dtype=np.float64)
        for t in range(n):
            out[t] = self.step(
                score_t=float(scores[t]),
                edge_bps_t=float(edge_bps[t]),
                cost_bps=cost_bps,
                std_bps_t=0.0 if std_bps is None else float(std_bps[t]),
                tau_rem=1.0 if tau_rem is None else float(tau_rem[t]),
            )
        return out


class CostAwareDeadzonePolicy(BaseOrderPolicy):
    """Probability-native deadzone policy: zero warm-up, enters only when |edge| > k * cost.

    Holds position until edge crosses ``exit_multiplier * cost`` (0.0 = neutral cross),
    or flips directly when the opposite entry threshold is crossed.
    """

    name = "cost_aware_deadzone"
    complexity = 1.0

    def __init__(self, cost_multiplier: float = 2.5, exit_multiplier: float = 0.0) -> None:
        if cost_multiplier <= 0.0:
            raise ValueError("cost_multiplier must be > 0")
        if exit_multiplier < -cost_multiplier or exit_multiplier > cost_multiplier:
            raise ValueError("require -cost_multiplier <= exit_multiplier <= cost_multiplier")
        self.cost_multiplier = float(cost_multiplier)
        self.exit_multiplier = float(exit_multiplier)
        self._state: float = 0.0

    def reset(self) -> None:
        self._state = 0.0

    def step(
        self,
        *,
        score_t: float,
        edge_bps_t: float,
        cost_bps: float,
        std_bps_t: float = 0.0,
        tau_rem: float = 1.0,
    ) -> float:
        if not math.isfinite(edge_bps_t):
            self._state = 0.0
            return 0.0
        enter_thr = self.cost_multiplier * max(cost_bps, 0.5)
        exit_thr = self.exit_multiplier * max(cost_bps, 0.5)
        if self._state == 1.0 and edge_bps_t <= exit_thr:
            self._state = 0.0
        elif self._state == -1.0 and edge_bps_t >= -exit_thr:
            self._state = 0.0
        if self._state == 0.0:
            if edge_bps_t >= enter_thr:
                self._state = 1.0
            elif edge_bps_t <= -enter_thr:
                self._state = -1.0
        return self._state

    def params_dict(self) -> dict[str, float | int | str | bool | None]:
        return {
            "cost_multiplier": self.cost_multiplier,
            "exit_multiplier": self.exit_multiplier,
        }


class ContinuousConvictionPolicy(BaseOrderPolicy):
    """Maps expected edge linearly to continuous conviction weight ``clip(edge / scale, -1, 1)``."""

    name = "continuous_vol_target"
    complexity = 2.0

    def __init__(self, edge_scale_bps: float = 15.0, deadzone_bps: float = 0.0) -> None:
        if edge_scale_bps <= 0.0:
            raise ValueError("edge_scale_bps must be > 0")
        if deadzone_bps < 0.0:
            raise ValueError("deadzone_bps must be >= 0")
        self.edge_scale_bps = float(edge_scale_bps)
        self.deadzone_bps = float(deadzone_bps)

    def reset(self) -> None:
        return None

    def step(
        self,
        *,
        score_t: float,
        edge_bps_t: float,
        cost_bps: float,
        std_bps_t: float = 0.0,
        tau_rem: float = 1.0,
    ) -> float:
        if not math.isfinite(edge_bps_t) or abs(edge_bps_t) <= self.deadzone_bps:
            return 0.0
        w = edge_bps_t / self.edge_scale_bps
        return -1.0 if w < -1.0 else (1.0 if w > 1.0 else float(w))

    def params_dict(self) -> dict[str, float | int | str | bool | None]:
        return {
            "edge_scale_bps": self.edge_scale_bps,
            "deadzone_bps": self.deadzone_bps,
        }
