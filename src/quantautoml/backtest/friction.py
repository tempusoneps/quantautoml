"""Friction cost model: R_net = R_gross - 2 * Turnover * (fee + slippage) = R_gross - |dw| * one_way_cost."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class FrictionCostModel:
    """One-way (per-side) taker fee + slippage in basis points.

    ``turnover(positions)`` returns standard one-way portfolio turnover
    ``0.5 * |w_t - w_{t-1}|`` (so opening 0 -> +1 is 0.5, closing +1 -> 0 is 0.5,
    and a full round-trip sums to 1.0). Because ``fee_bps`` and ``slippage_bps``
    are per-side (matching ``realworld.commission``), each leg pays
    ``|w_t - w_{t-1}| * (fee_bps + slippage_bps) / 1e4 == 2 * turnover * one_way_cost``.

    The position before the first bar is flat (0), so entering on bar 0 pays its cost.
    """

    def __init__(self, fee_bps: float, slippage_bps: float) -> None:
        if fee_bps < 0 or slippage_bps < 0:
            raise ValueError("fee_bps and slippage_bps must be >= 0")
        self.fee_bps = float(fee_bps)
        self.slippage_bps = float(slippage_bps)

    def turnover(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        prev = np.concatenate(([0.0], positions[:-1]))
        return 0.5 * np.abs(positions - prev)

    def net_returns(
        self, gross: NDArray[np.float64], positions: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if gross.shape != positions.shape:
            raise ValueError(f"length mismatch: gross {gross.shape} vs positions {positions.shape}")
        one_way_cost = (self.fee_bps + self.slippage_bps) / 1e4
        return gross - 2.0 * self.turnover(positions) * one_way_cost
