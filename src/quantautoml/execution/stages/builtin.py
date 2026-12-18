"""Built-in causal execution stage wrappers (DRY over existing execution components)."""

from __future__ import annotations

from collections import deque
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.exceptions import ExecutionError
from quantautoml.execution.edge import ExpectedReturnEdge, entropy_confidence
from quantautoml.execution.policies import (
    BaseOrderPolicy,
    ContinuousConvictionPolicy,
    CostAwareDeadzonePolicy,
    NeutralCrossHysteresisPolicy,
    RiskAdjustedEVPolicy,
)
from quantautoml.execution.risk import (
    EntropyGateOverlay,
    VolatilityTargetOverlay,
)
from quantautoml.execution.stages.base import (
    BaseExecutionStage,
    ExecutionState,
    StageFitContext,
    StageKind,
    StageSpec,
)
from quantautoml.execution.turnover import NoTradeBandController


def parse_hhmm(hhmm: str | None) -> int | None:
    """Parse ``'HH:MM'`` into minutes since midnight, or ``None`` if unset."""
    if hhmm is None:
        return None
    s = hhmm.strip()
    if len(s) != 5 or s[2] != ":" or not (s[:2].isdigit() and s[3:].isdigit()):
        raise ValueError("session_flat_time must be in 'HH:MM' format")
    return int(s[:2]) * 60 + int(s[3:])


def minute_of_day_from_ts(ts: np.datetime64 | None) -> int | None:
    """Extract minute of day ``[0, 1439]`` from a ``np.datetime64`` timestamp."""
    if ts is None or np.isnat(ts):
        return None
    return int(ts.astype("datetime64[m]").astype(np.int64) % 1440)


class EdgeEVStage(BaseExecutionStage):
    """Wraps ``ExpectedReturnEdge`` + ``entropy_confidence`` + session ``tau_rem``."""

    name: ClassVar[str] = "edge_ev"
    kind: ClassVar[StageKind] = "edge"

    def __init__(
        self,
        edge_estimator: ExpectedReturnEdge | None = None,
        *,
        horizon: int = 21,
        session_flat_time: str | None = None,
        session_bar_minutes: int = 5,
        session_scaling: bool = True,
    ) -> None:
        self.edge_estimator = (
            edge_estimator if edge_estimator is not None else ExpectedReturnEdge(horizon=horizon)
        )
        self.session_flat_time = session_flat_time
        self._flat_minutes = parse_hhmm(session_flat_time)
        self.session_bar_minutes = max(int(session_bar_minutes), 1)
        self.session_scaling = bool(session_scaling)

    @property
    def has_session_flat(self) -> bool:
        return self._flat_minutes is not None

    def _is_estimator_fitted(self) -> bool:
        try:
            _ = self.edge_estimator.class_means_bps
            return True
        except ExecutionError:
            return False

    def tau_rem(self, minute_of_day: int | None) -> float:
        """Remaining session horizon fraction in ``[0, 1]``."""
        if not self.session_scaling or self._flat_minutes is None or minute_of_day is None:
            return 1.0
        b_rem = max(
            0.0,
            float(self._flat_minutes - minute_of_day) / float(self.session_bar_minutes),
        )
        return min(1.0, b_rem / float(self.edge_estimator.horizon))

    def fit(self, ctx: StageFitContext) -> Self:
        if self._is_estimator_fitted():
            return self
        if not ctx.cal_segments:
            raise ExecutionError("EdgeEVStage.fit requires at least one calibration segment")
        y_all = np.concatenate([np.asarray(y_seg) for _, _, y_seg in ctx.cal_segments])
        close_all = np.concatenate([seg_ctx.close_px for _, seg_ctx, _ in ctx.cal_segments])
        classes = ctx.cal_segments[0][1].classes
        self.edge_estimator.fit(y=y_all, close_px=close_all, classes=classes)
        return self

    def reset(self) -> None:
        return None

    def step(self, state: ExecutionState) -> None:
        if state.bar.proba is not None:
            edge_t = self.edge_estimator.step(state.bar.proba)
            std_t = self.edge_estimator.step_std(state.bar.proba)
            conf_t = float(entropy_confidence(state.bar.proba)[0])
        else:
            edge_t = 0.0
            std_t = 0.0
            conf_t = 1.0
        mod = (
            minute_of_day_from_ts(state.bar.timestamp) if self._flat_minutes is not None else None
        )
        state.signals["edge_bps"] = edge_t
        state.signals["raw_edge_bps"] = edge_t
        state.signals["std_bps"] = std_t
        state.signals["confidence"] = conf_t
        state.signals["tau_rem"] = self.tau_rem(mod)

    def to_spec(self) -> StageSpec:
        params: dict[str, Any] = {
            "horizon": self.edge_estimator.horizon,
            "session_flat_time": self.session_flat_time,
            "session_bar_minutes": self.session_bar_minutes,
            "session_scaling": self.session_scaling,
        }
        if self._is_estimator_fitted():
            params["class_means_bps"] = list(self.edge_estimator.class_means_bps)
            params["class_vars_bps2"] = list(self.edge_estimator.class_vars_bps2)
        return StageSpec(kind=self.kind, name=self.name, params=params)

    @classmethod
    def from_spec(cls, spec: StageSpec) -> Self:
        p = spec.params
        horizon = int(p.get("horizon", 21))
        means = p.get("class_means_bps")
        if means is not None:
            edge_est = ExpectedReturnEdge.from_moments(
                means,
                p.get("class_vars_bps2"),
                horizon=horizon,
            )
        else:
            edge_est = ExpectedReturnEdge(horizon=horizon)
        return cls(
            edge_estimator=edge_est,
            horizon=horizon,
            session_flat_time=p.get("session_flat_time"),
            session_bar_minutes=int(p.get("session_bar_minutes", 5)),
            session_scaling=bool(p.get("session_scaling", True)),
        )


class EdgeCenterStage(BaseExecutionStage):
    """Subtracts static Cal-prior ``edge_bias_bps`` and/or causal rolling mean over ``window``."""

    name: ClassVar[str] = "edge_center"
    kind: ClassVar[StageKind] = "signal"

    def __init__(
        self,
        *,
        edge_bias_bps: float = 0.0,
        cal_center: bool = False,
        window: int = 0,
    ) -> None:
        self.edge_bias_bps = float(edge_bias_bps)
        self.cal_center = bool(cal_center)
        self.window = max(int(window), 0)
        self._buf: deque[float] = deque()
        self._sum: float = 0.0

    def fit(
        self,
        ctx: StageFitContext,
        *,
        cal_edges: NDArray[np.float64] | None = None,
    ) -> Self:
        _ = ctx
        if not self.cal_center:
            return self
        if cal_edges is not None:
            arr = np.asarray(cal_edges, dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            self.edge_bias_bps = float(np.mean(finite)) if finite.size > 0 else 0.0
        return self

    def reset(self) -> None:
        self._buf.clear()
        self._sum = 0.0

    def step(self, state: ExecutionState) -> None:
        raw_edge = state.signals.get("edge_bps", 0.0)
        state.signals.setdefault("raw_edge_bps", raw_edge)
        if not np.isfinite(raw_edge):
            state.signals["edge_bps"] = raw_edge
            return
        edge_t = float(raw_edge) - self.edge_bias_bps
        if self.window >= 2:
            centered = edge_t - (self._sum / float(len(self._buf))) if self._buf else edge_t
            if len(self._buf) == self.window:
                self._sum -= self._buf.popleft()
            self._buf.append(edge_t)
            self._sum += edge_t
            edge_t = float(centered)
        state.signals["edge_bps"] = edge_t

    def to_spec(self) -> StageSpec:
        return StageSpec(
            kind=self.kind,
            name=self.name,
            params={
                "edge_bias_bps": self.edge_bias_bps,
                "cal_center": self.cal_center,
                "window": self.window,
            },
        )

    @classmethod
    def from_spec(cls, spec: StageSpec) -> Self:
        p = spec.params
        return cls(
            edge_bias_bps=float(p.get("edge_bias_bps", 0.0)),
            cal_center=bool(p.get("cal_center", False)),
            window=int(p.get("window", 0)),
        )


def _build_policy_from_params(
    policy_name: str,
    policy_params: dict[str, float | int | str | bool | None],
) -> BaseOrderPolicy:
    if policy_name == "risk_adjusted_ev":
        return RiskAdjustedEVPolicy(
            z_enter=float(policy_params["z_enter"]),  # type: ignore[arg-type]
            z_exit=float(policy_params.get("z_exit", 0.0)),  # type: ignore[arg-type]
        )
    if policy_name == "cost_aware_deadzone":
        return CostAwareDeadzonePolicy(
            cost_multiplier=float(policy_params["cost_multiplier"]),  # type: ignore[arg-type]
            exit_multiplier=float(policy_params.get("exit_multiplier", 0.0)),  # type: ignore[arg-type]
        )
    if policy_name == "neutral_cross":
        return NeutralCrossHysteresisPolicy(
            enter_pct=float(policy_params["enter_pct"]),  # type: ignore[arg-type]
            exit_pct=float(policy_params["exit_pct"]),  # type: ignore[arg-type]
            rank_window=int(policy_params["rank_window"]),  # type: ignore[arg-type]
        )
    if policy_name == "continuous_vol_target":
        return ContinuousConvictionPolicy(
            edge_scale_bps=float(policy_params["edge_scale_bps"]),  # type: ignore[arg-type]
            deadzone_bps=float(policy_params.get("deadzone_bps", 0.0)),  # type: ignore[arg-type]
        )
    raise ExecutionError(f"Unsupported policy_name in StageSpec: {policy_name!r}")


class PolicyStage(BaseExecutionStage):
    """Wraps any ``BaseOrderPolicy`` into the stage pipeline."""

    name: ClassVar[str] = "policy"
    kind: ClassVar[StageKind] = "policy"

    def __init__(self, policy: BaseOrderPolicy) -> None:
        self.policy = policy

    def reset(self) -> None:
        self.policy.reset()

    def step(self, state: ExecutionState) -> None:
        state.weight = self.policy.step(
            score_t=state.bar.score,
            edge_bps_t=state.signals.get("edge_bps", 0.0),
            cost_bps=state.bar.cost_bps,
            std_bps_t=state.signals.get("std_bps", 0.0),
            tau_rem=state.signals.get("tau_rem", 1.0),
        )

    def to_spec(self) -> StageSpec:
        return StageSpec(
            kind=self.kind,
            name=self.name,
            params={
                "policy_name": self.policy.name,
                "policy_params": self.policy.params_dict(),
            },
        )

    @classmethod
    def from_spec(cls, spec: StageSpec) -> Self:
        policy_name = str(spec.params["policy_name"])
        policy_params = dict(spec.params.get("policy_params", {}))
        return cls(_build_policy_from_params(policy_name, policy_params))


class VolatilityTargetStage(BaseExecutionStage):
    """Wraps ``VolatilityTargetOverlay``."""

    name: ClassVar[str] = "vol_target"
    kind: ClassVar[StageKind] = "risk"

    def __init__(
        self,
        vol_target_annual: float | None = 0.15,
        lookback: int = 42,
        periods_per_year: float = 12000.0,
        *,
        overlay: VolatilityTargetOverlay | None = None,
    ) -> None:
        self.overlay = (
            overlay
            if overlay is not None
            else VolatilityTargetOverlay(
                vol_target_annual=vol_target_annual,
                lookback=lookback,
                periods_per_year=periods_per_year,
            )
        )

    def reset(self) -> None:
        self.overlay.reset()

    def step(self, state: ExecutionState) -> None:
        state.weight = self.overlay.step(
            weight=state.weight,
            prev_weight=state.prev_weight,
            close_t=state.bar.close,
            confidence_t=state.signals.get("confidence", 1.0),
        )

    def to_spec(self) -> StageSpec:
        return StageSpec(
            kind=self.kind,
            name=self.name,
            params={
                "vol_target_annual": self.overlay.vol_target_annual,
                "lookback": self.overlay.lookback,
                "periods_per_year": self.overlay.periods_per_year,
            },
        )

    @classmethod
    def from_spec(cls, spec: StageSpec) -> Self:
        p = spec.params
        vta = p.get("vol_target_annual")
        return cls(
            vol_target_annual=None if vta is None else float(vta),
            lookback=int(p.get("lookback", 42)),
            periods_per_year=float(p.get("periods_per_year", 12000.0)),
        )


class EntropyGateStage(BaseExecutionStage):
    """Wraps ``EntropyGateOverlay``."""

    name: ClassVar[str] = "entropy_gate"
    kind: ClassVar[StageKind] = "risk"

    def __init__(
        self,
        min_confidence: float = 0.0,
        *,
        overlay: EntropyGateOverlay | None = None,
    ) -> None:
        self.overlay = (
            overlay if overlay is not None else EntropyGateOverlay(min_confidence=min_confidence)
        )

    def reset(self) -> None:
        self.overlay.reset()

    def step(self, state: ExecutionState) -> None:
        state.weight = self.overlay.step(
            weight=state.weight,
            prev_weight=state.prev_weight,
            close_t=state.bar.close,
            confidence_t=state.signals.get("confidence", 1.0),
        )

    def to_spec(self) -> StageSpec:
        return StageSpec(
            kind=self.kind,
            name=self.name,
            params={"min_confidence": self.overlay.min_confidence},
        )

    @classmethod
    def from_spec(cls, spec: StageSpec) -> Self:
        return cls(min_confidence=float(spec.params.get("min_confidence", 0.0)))


class SessionFlatStage(BaseExecutionStage):
    """Forces flat weight (``0.0``) and marks ``signals['forced_flat'] = 1.0`` at/after cutoff."""

    name: ClassVar[str] = "session_flat"
    kind: ClassVar[StageKind] = "risk"

    def __init__(self, session_flat_time: str | None = None) -> None:
        self.session_flat_time = session_flat_time
        self._flat_minutes = parse_hhmm(session_flat_time)

    def reset(self) -> None:
        return None

    def step(self, state: ExecutionState) -> None:
        if self._flat_minutes is None:
            return
        mod = minute_of_day_from_ts(state.bar.timestamp)
        if mod is not None and mod >= self._flat_minutes:
            state.weight = 0.0
            state.signals["forced_flat"] = 1.0

    def to_spec(self) -> StageSpec:
        return StageSpec(
            kind=self.kind,
            name=self.name,
            params={"session_flat_time": self.session_flat_time},
        )

    @classmethod
    def from_spec(cls, spec: StageSpec) -> Self:
        return cls(session_flat_time=spec.params.get("session_flat_time"))


class NoTradeBandStage(BaseExecutionStage):
    """Wraps ``NoTradeBandController``, honoring ``signals['forced_flat']``."""

    name: ClassVar[str] = "no_trade_band"
    kind: ClassVar[StageKind] = "turnover"

    def __init__(
        self,
        delta: float = 0.0,
        *,
        controller: NoTradeBandController | None = None,
    ) -> None:
        self.controller = (
            controller if controller is not None else NoTradeBandController(delta=delta)
        )

    def reset(self) -> None:
        self.controller.reset()

    def step(self, state: ExecutionState) -> None:
        if state.signals.get("forced_flat", 0.0) >= 0.5:
            self.controller.reset()
            state.weight = 0.0
            return
        state.weight = self.controller.step(state.weight)

    def to_spec(self) -> StageSpec:
        return StageSpec(
            kind=self.kind,
            name=self.name,
            params={"delta": self.controller.delta},
        )

    @classmethod
    def from_spec(cls, spec: StageSpec) -> Self:
        return cls(delta=float(spec.params.get("delta", 0.0)))
