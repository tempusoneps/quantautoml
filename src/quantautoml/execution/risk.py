"""Stage 4: Causal risk overlays (volatility targeting & entropy confidence gating)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque

import numpy as np


class BaseRiskOverlay(ABC):
    """Causal per-bar risk filter/scaler applied to target weight."""

    @abstractmethod
    def reset(self) -> None:
        """Reset streaming state."""

    @abstractmethod
    def step(
        self,
        *,
        weight: float,
        prev_weight: float,
        close_t: float,
        confidence_t: float,
    ) -> float:
        """Return risk-adjusted target weight in ``[-1.0, +1.0]``."""


class VolatilityTargetOverlay(BaseRiskOverlay):
    """Scales down position during high-volatility stress regimes using causal rolling std."""

    def __init__(
        self,
        vol_target_annual: float | None = 0.15,
        lookback: int = 42,
        periods_per_year: float = 12000.0,
    ) -> None:
        if vol_target_annual is not None and vol_target_annual <= 0.0:
            raise ValueError("vol_target_annual must be > 0 or None")
        if lookback < 2:
            raise ValueError("lookback must be >= 2")
        self.vol_target_annual = vol_target_annual
        self.lookback = int(lookback)
        self.periods_per_year = float(periods_per_year)
        self._sqrt_ppy = float(np.sqrt(self.periods_per_year))
        self._prev_close: float | None = None
        self._rets: deque[float] = deque()
        self._sum: float = 0.0
        self._sum_sq: float = 0.0
        self._last_ann_vol: float = 0.0

    @property
    def last_ann_vol(self) -> float:
        """Latest causal annualized realized volatility (``0.0`` during warmup)."""
        return self._last_ann_vol

    def reset(self) -> None:
        self._prev_close = None
        self._rets.clear()
        self._sum = 0.0
        self._sum_sq = 0.0
        self._last_ann_vol = 0.0

    def step(
        self,
        *,
        weight: float,
        prev_weight: float,
        close_t: float,
        confidence_t: float,
    ) -> float:
        if self._prev_close is not None and self._prev_close > 0.0 and np.isfinite(close_t):
            r = close_t / self._prev_close - 1.0
            if len(self._rets) == self.lookback:
                old = self._rets.popleft()
                self._sum -= old
                self._sum_sq -= old * old
            self._rets.append(r)
            self._sum += r
            self._sum_sq += r * r
        self._prev_close = close_t

        if len(self._rets) < self.lookback:
            self._last_ann_vol = 0.0
            return float(np.clip(weight, -1.0, 1.0))
        n = float(len(self._rets))
        var = max(0.0, (self._sum_sq - (self._sum * self._sum) / n) / (n - 1.0))
        ann_vol = float(np.sqrt(var)) * self._sqrt_ppy
        self._last_ann_vol = ann_vol if np.isfinite(ann_vol) else 0.0
        if self.vol_target_annual is None or not np.isfinite(ann_vol) or ann_vol <= 1e-12:
            return float(np.clip(weight, -1.0, 1.0))
        scale = min(1.0, self.vol_target_annual / ann_vol)
        return float(np.clip(weight * scale, -1.0, 1.0))


class EntropyGateOverlay(BaseRiskOverlay):
    """Blocks new entries (when flat) if normalized probability confidence < ``min_confidence``."""

    def __init__(self, min_confidence: float = 0.0) -> None:
        if not (0.0 <= min_confidence < 1.0):
            raise ValueError("min_confidence must be in [0, 1)")
        self.min_confidence = float(min_confidence)

    def reset(self) -> None:
        return None

    def step(
        self,
        *,
        weight: float,
        prev_weight: float,
        close_t: float,
        confidence_t: float,
    ) -> float:
        if self.min_confidence <= 0.0:
            return weight
        if prev_weight == 0.0 and weight != 0.0 and confidence_t < self.min_confidence:
            return 0.0
        return weight
