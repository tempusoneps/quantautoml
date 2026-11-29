"""Stage 2: Pluggable Predict-to-Order position policies (strictly causal, batch + streaming)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right, insort
from collections import deque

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
    def step(self, *, score_t: float, edge_bps_t: float, cost_bps: float) -> float:
        """Advance one bar causally and return raw target weight in ``[-1.0, +1.0]``."""

    @abstractmethod
    def params_dict(self) -> dict[str, float | int | str | bool | None]:
        """Serializable parameters for PolicyArtifact."""

    def generate(
        self,
        scores: NDArray[np.float32],
        edge_bps: NDArray[np.float64],
        cost_bps: float,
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
        if exit_multiplier < 0.0 or exit_multiplier > cost_multiplier:
            raise ValueError("require 0 <= exit_multiplier <= cost_multiplier")
        self.cost_multiplier = float(cost_multiplier)
        self.exit_multiplier = float(exit_multiplier)
        self._state: float = 0.0

    def reset(self) -> None:
        self._state = 0.0

    def step(self, *, score_t: float, edge_bps_t: float, cost_bps: float) -> float:
        if not np.isfinite(edge_bps_t):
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


class NeutralCrossHysteresisPolicy(BaseOrderPolicy):
    """Causal rolling-percentile hysteresis that ALLOWS ``exit_pct >= 0.5`` (neutral cross / flip).

    Fixes the legacy ``HysteresisBuffer`` limitation where ``exit_pct < 0.5`` forced premature
    exits while the signal was still bullish.
    """

    name = "neutral_cross"
    complexity = 1.5

    def __init__(
        self,
        enter_pct: float = 0.15,
        exit_pct: float = 0.50,
        rank_window: int = 500,
    ) -> None:
        if not (0.0 < enter_pct < 0.5):
            raise ValueError("enter_pct must be in (0, 0.5)")
        if not (enter_pct <= exit_pct <= 0.85):
            raise ValueError("exit_pct must be in [enter_pct, 0.85]")
        if rank_window < 2:
            raise ValueError("rank_window must be >= 2")
        self.enter_pct = float(enter_pct)
        self.exit_pct = float(exit_pct)
        self.rank_window = int(rank_window)
        self._buf: deque[float] = deque()
        self._sorted: list[float] = []
        self._state: float = 0.0

    def reset(self) -> None:
        self._buf.clear()
        self._sorted.clear()
        self._state = 0.0

    def step(self, *, score_t: float, edge_bps_t: float, cost_bps: float) -> float:
        if len(self._buf) == self.rank_window:
            old = self._buf.popleft()
            if np.isfinite(old):
                idx = bisect_left(self._sorted, old)
                if idx < len(self._sorted) and self._sorted[idx] == old:
                    self._sorted.pop(idx)
        self._buf.append(score_t)
        if np.isfinite(score_t):
            insort(self._sorted, score_t)

        if not np.isfinite(score_t) or len(self._buf) < self.rank_window:
            self._state = 0.0
            return 0.0
        n_fin = len(self._sorted)
        if n_fin < 2:
            self._state = 0.0
            return 0.0
        less = bisect_left(self._sorted, score_t)
        equal = bisect_right(self._sorted, score_t) - less
        pct = (less + 0.5 * (equal - 1)) / (n_fin - 1)
        enter_long, hold_long = 1.0 - self.enter_pct, 1.0 - self.exit_pct
        enter_short, hold_short = self.enter_pct, self.exit_pct
        if self._state == 1.0 and pct < hold_long:
            self._state = 0.0
        elif self._state == -1.0 and pct > hold_short:
            self._state = 0.0
        if self._state == 0.0:
            if pct >= enter_long:
                self._state = 1.0
            elif pct <= enter_short:
                self._state = -1.0
        return self._state

    def params_dict(self) -> dict[str, float | int | str | bool | None]:
        return {
            "enter_pct": self.enter_pct,
            "exit_pct": self.exit_pct,
            "rank_window": self.rank_window,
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

    def step(self, *, score_t: float, edge_bps_t: float, cost_bps: float) -> float:
        if not np.isfinite(edge_bps_t) or abs(edge_bps_t) <= self.deadzone_bps:
            return 0.0
        w = edge_bps_t / self.edge_scale_bps
        return float(np.clip(w, -1.0, 1.0))

    def params_dict(self) -> dict[str, float | int | str | bool | None]:
        return {
            "edge_scale_bps": self.edge_scale_bps,
            "deadzone_bps": self.deadzone_bps,
        }
