"""Stage 2: Pluggable Predict-to-Order position policies (strictly causal, batch + streaming)."""

from __future__ import annotations

import math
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

    def step(
        self,
        *,
        score_t: float,
        edge_bps_t: float,
        cost_bps: float,
        std_bps_t: float = 0.0,
        tau_rem: float = 1.0,
    ) -> float:
        if len(self._buf) == self.rank_window:
            old = self._buf.popleft()
            if math.isfinite(old):
                idx = bisect_left(self._sorted, old)
                if idx < len(self._sorted) and self._sorted[idx] == old:
                    self._sorted.pop(idx)
        self._buf.append(score_t)
        if math.isfinite(score_t):
            insort(self._sorted, score_t)

        if not math.isfinite(score_t) or len(self._buf) < self.rank_window:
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


class RiskAdjustedEVPolicy(BaseOrderPolicy):
    """Session-aware risk-adjusted expected-value hysteresis policy (diffusion scaling).

    Scales expected drift linearly with remaining session fraction ``tau_rem`` and
    risk standard deviation by ``sqrt(tau_rem)``, comparing net-of-cost EV/risk ratio
    against ``z_enter`` for new entries and gross EV/risk ratio against ``z_exit`` for holds.
    """

    name = "risk_adjusted_ev"
    complexity = 1.25

    def __init__(self, z_enter: float = 0.06, z_exit: float = 0.0) -> None:
        if not math.isfinite(z_enter) or z_enter <= 0.0:
            raise ValueError("z_enter must be finite and > 0")
        if not math.isfinite(z_exit) or z_exit < 0.0 or z_exit >= z_enter:
            raise ValueError("require 0 <= z_exit < z_enter")
        self.z_enter = float(z_enter)
        self.z_exit = float(z_exit)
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
        if (
            not math.isfinite(edge_bps_t)
            or not math.isfinite(std_bps_t)
            or not math.isfinite(tau_rem)
            or tau_rem <= 0.0
        ):
            self._state = 0.0
            return 0.0
        edge_rem = float(tau_rem) * float(edge_bps_t)
        std_rem = math.sqrt(float(tau_rem)) * float(std_bps_t)
        if not math.isfinite(edge_rem) or not math.isfinite(std_rem) or std_rem <= 1e-6:
            self._state = 0.0
            return 0.0

        c_rt = 2.0 * max(float(cost_bps), 0.5)
        hold_ratio = edge_rem / std_rem
        if self._state == 1.0 and hold_ratio <= self.z_exit:
            self._state = 0.0
        elif self._state == -1.0 and -hold_ratio <= self.z_exit:
            self._state = 0.0

        if self._state == 0.0:
            z_long = (edge_rem - c_rt) / std_rem
            z_short = (-edge_rem - c_rt) / std_rem
            if z_long >= self.z_enter:
                self._state = 1.0
            elif z_short >= self.z_enter:
                self._state = -1.0
        return self._state

    def params_dict(self) -> dict[str, float | int | str | bool | None]:
        return {
            "z_enter": self.z_enter,
            "z_exit": self.z_exit,
        }
