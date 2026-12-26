"""Data contracts for the independent Predict-to-Order execution step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class ExecutionContext:
    """Strictly causal market + prediction bundle fed into an order engine."""

    proba: NDArray[np.float32]  # [N, C] calibrated probabilities
    scores: NDArray[np.float32]  # [N] continuous ranking scores
    classes: tuple[float, ...]
    open_px: NDArray[np.float64]
    high_px: NDArray[np.float64]
    low_px: NDArray[np.float64]
    close_px: NDArray[np.float64]
    timestamps: NDArray[np.datetime64]
    cost_bps: float

    def __post_init__(self) -> None:
        n = len(self.close_px)
        if self.proba.ndim != 2 or self.proba.shape[0] != n:
            raise ValueError(f"proba must have shape ({n}, C), got {self.proba.shape}")
        if self.scores.shape != (n,):
            raise ValueError(f"scores must have shape ({n},), got {self.scores.shape}")
        if len(self.classes) != self.proba.shape[1]:
            raise ValueError(
                f"classes length ({len(self.classes)}) != proba columns ({self.proba.shape[1]})"
            )
        for name, arr in (
            ("open_px", self.open_px),
            ("high_px", self.high_px),
            ("low_px", self.low_px),
            ("timestamps", self.timestamps),
        ):
            if len(arr) != n:
                raise ValueError(f"{name} length ({len(arr)}) != close_px length ({n})")
        if self.cost_bps < 0.0:
            raise ValueError("cost_bps must be >= 0")


@dataclass(frozen=True)
class OrderPlan:
    """Target positions and diagnostics emitted by the execution engine."""

    target_weights: NDArray[np.float64]  # [N] in [-1.0, +1.0]
    edge_bps: NDArray[np.float64]  # [N] expected return edge in bps
    confidence: NDArray[np.float64]  # [N] normalized confidence in [0, 1]
    stop_loss: NDArray[np.float64] | None = None
    take_profit: NDArray[np.float64] | None = None


class ExecutionMetricsSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    gross_sharpe: float
    net_sharpe: float
    daily_gross_sharpe: float | None = None
    daily_net_sharpe: float | None = None
    sharpe_lcb: float | None = None
    deflated_sharpe_ratio: float | None = None
    n_days: int = 0
    gross_return_pct: float
    net_return_pct: float
    cost_drag_pct: float
    max_drawdown: float
    mean_turnover: float
    n_trades: int
    win_rate: float = 0.0
    avg_hold_bars: float
    active_ratio: float
    long_trades: int = 0
    short_trades: int = 0
    side_balance_ratio: float = 0.5
    long_net_return_pct: float = 0.0
    short_net_return_pct: float = 0.0
    long_net_sharpe: float = 0.0
    short_net_sharpe: float = 0.0
    ann_vol: float = 0.0


class PolicyArtifact(BaseModel):
    """Serializable, frozen policy contract exported to 06_execution/02_policy_artifact.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_name: str
    version: str = "1.0"
    classes: list[float]
    class_means_bps: list[float]
    class_vars_bps2: list[float] = Field(default_factory=list)
    edge_horizon: int
    policy_params: dict[str, float | int | str | bool | None]
    rebalance_delta: float
    vol_target_annual: float | None
    vol_lookback: int
    vol_lock_on_entry: bool = False
    periods_per_year: float
    min_confidence: float
    execution_price: Literal["close", "next_open"]
    session_flat_time: str | None = None
    session_bar_minutes: int = 5
    session_scaling: bool = True
    edge_center_window: int = 0
    edge_center_method: Literal["mean", "median"] = "mean"
    edge_center_min_warmup: int = 0
    edge_bias_bps: float = 0.0
    pipeline_preset: Literal["standard", "pure_proba"] = "standard"
    stages: list[dict[str, Any]] = Field(default_factory=list)
    fitted_on_segments: list[str]
    selected_on_segment: str
