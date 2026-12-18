"""Minimal, stage-agnostic core contracts for the modular ExecutionPipeline (Phase 06)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from quantautoml.execution.contracts import ExecutionContext

StageKind = Literal["edge", "signal", "regime", "policy", "risk", "turnover"]


@dataclass(frozen=True)
class BarInput:
    """Immutable raw observation at bar ``t``."""

    proba: NDArray[np.float64] | None
    score: float
    close: float
    cost_bps: float
    timestamp: np.datetime64 | None = None


@dataclass
class ExecutionState:
    """Minimal causal state flowing through the ExecutionPipeline.

    Stage-specific values (e.g. ``edge_bps``, ``std_bps``, ``confidence``, ``tau_rem``,
    ``forced_flat``) are exchanged exclusively through ``signals``.
    """

    bar: BarInput
    weight: float = 0.0
    prev_weight: float = 0.0
    signals: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class StageFitContext:
    """Calibration-only context passed to ``BaseExecutionStage.fit()`` (RULE-1 enforced)."""

    cal_segments: tuple[
        tuple[str, ExecutionContext, NDArray[np.int32] | NDArray[np.float32] | NDArray[np.float64]],
        ...,
    ]
    periods_per_year: float


class StageSpec(BaseModel):
    """Serializable specification of a configured execution stage."""

    model_config = ConfigDict(frozen=True)

    kind: StageKind
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class BaseExecutionStage(ABC):
    """Abstract base class for a strictly causal execution stage."""

    name: ClassVar[str]
    kind: ClassVar[StageKind]

    def fit(self, ctx: StageFitContext) -> Self:
        """Optionally fit stage parameters strictly on calibration segments."""
        _ = ctx
        return self

    @abstractmethod
    def reset(self) -> None:
        """Reset internal streaming state before a new pass."""

    @abstractmethod
    def step(self, state: ExecutionState) -> None:
        """Advance one bar causally, mutating ``state.weight`` and/or ``state.signals`` in place."""

    @abstractmethod
    def to_spec(self) -> StageSpec:
        """Serialize stage configuration to a frozen ``StageSpec``."""

    @classmethod
    def from_spec(cls, spec: StageSpec) -> Self:
        """Reconstruct a stage instance from a ``StageSpec``."""
        return cls(**spec.params)
