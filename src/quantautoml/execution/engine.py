"""Composed 4-stage Predict-to-Order engine with guaranteed Batch == Streaming parity."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from copy import deepcopy
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from quantautoml.execution.contracts import ExecutionContext, OrderPlan
from quantautoml.execution.edge import ExpectedReturnEdge, entropy_confidence
from quantautoml.execution.pipeline import ExecutionPipeline
from quantautoml.execution.policies import BaseOrderPolicy
from quantautoml.execution.risk import BaseRiskOverlay, VolatilityTargetOverlay
from quantautoml.execution.stages.meta_label import MetaLabelGateStage
from quantautoml.execution.turnover import NoTradeBandController


def _parse_hhmm(hhmm: str | None) -> int | None:
    if hhmm is None:
        return None
    s = hhmm.strip()
    if len(s) != 5 or s[2] != ":" or not (s[:2].isdigit() and s[3:].isdigit()):
        raise ValueError("session_flat_time must be in 'HH:MM' format")
    return int(s[:2]) * 60 + int(s[3:])


class StreamingOrderEngine:
    """Stateful bar-by-bar execution engine (guaranteed identical to batch)."""

    def __init__(
        self,
        *,
        edge_estimator: ExpectedReturnEdge,
        policy: BaseOrderPolicy,
        turnover_controller: NoTradeBandController,
        risk_overlays: Sequence[BaseRiskOverlay] = (),
        session_flat_time: str | None = None,
        session_bar_minutes: int = 5,
        session_scaling: bool = True,
        edge_center_window: int = 0,
        edge_bias_bps: float = 0.0,
        pipeline_preset: Literal["standard", "pure_proba"] = "standard",
        meta_label_stage: MetaLabelGateStage | None = None,
    ) -> None:
        if pipeline_preset not in ("standard", "pure_proba"):
            raise ValueError(f"Unsupported pipeline_preset: {pipeline_preset!r}")
        self._edge = edge_estimator
        self._policy = deepcopy(policy)
        self._turnover = deepcopy(turnover_controller)
        self._pipeline_preset: Literal["standard", "pure_proba"] = pipeline_preset
        self._vol_overlays = [
            deepcopy(ov)
            for ov in risk_overlays
            if isinstance(ov, VolatilityTargetOverlay) and pipeline_preset != "pure_proba"
        ]
        self._post_meta_overlays = [
            deepcopy(ov)
            for ov in risk_overlays
            if not isinstance(ov, VolatilityTargetOverlay)
        ]
        self._overlays = [*self._vol_overlays, *self._post_meta_overlays]
        self._meta_label_stage: MetaLabelGateStage | None = (
            deepcopy(meta_label_stage) if meta_label_stage is not None else None
        )
        self._flat_minutes = _parse_hhmm(session_flat_time)
        self._bar_minutes = max(int(session_bar_minutes), 1)
        self._session_scaling = bool(session_scaling)
        self._edge_center_window = max(int(edge_center_window), 0)
        self._edge_bias_bps: float = float(edge_bias_bps)
        self._edge_buf: deque[float] = deque()
        self._edge_sum: float = 0.0
        self._prev_weight: float = 0.0
        self.reset()

    def _tau_rem(self, minute_of_day: int | None) -> float:
        if not self._session_scaling or self._flat_minutes is None or minute_of_day is None:
            return 1.0
        b_rem = max(0.0, float(self._flat_minutes - minute_of_day) / float(self._bar_minutes))
        return min(1.0, b_rem / float(self._edge.horizon))

    def reset(self) -> None:
        self._policy.reset()
        self._turnover.reset()
        for ov in self._overlays:
            ov.reset()
        if self._meta_label_stage is not None:
            self._meta_label_stage.reset()
        self._edge_buf.clear()
        self._edge_sum = 0.0
        self._prev_weight = 0.0

    def _center_edge(self, edge_t: float) -> float:
        if not np.isfinite(edge_t):
            return edge_t
        shifted = float(edge_t) - self._edge_bias_bps
        if self._edge_center_window < 2:
            return shifted
        centered = (
            shifted - (self._edge_sum / float(len(self._edge_buf)))
            if self._edge_buf
            else shifted
        )
        if len(self._edge_buf) == self._edge_center_window:
            self._edge_sum -= self._edge_buf.popleft()
        self._edge_buf.append(shifted)
        self._edge_sum += shifted
        return float(centered)

    def step_precomputed(
        self,
        *,
        edge_t: float,
        conf_t: float,
        score_t: float,
        close_t: float,
        cost_bps: float,
        minute_of_day: int | None = None,
        std_t: float = 0.0,
        proba_t: NDArray[np.float32] | NDArray[np.float64] | None = None,
    ) -> float:
        tau_rem = self._tau_rem(minute_of_day)
        eff_edge = self._center_edge(edge_t)
        raw_w = self._policy.step(
            score_t=score_t,
            edge_bps_t=eff_edge,
            cost_bps=cost_bps,
            std_bps_t=std_t,
            tau_rem=tau_rem,
        )
        adj_w = raw_w
        realized_vol = 0.0
        for ov in self._vol_overlays:
            adj_w = ov.step(
                weight=adj_w,
                prev_weight=self._prev_weight,
                close_t=close_t,
                confidence_t=conf_t,
            )
            realized_vol = ov.last_ann_vol
        if self._meta_label_stage is not None and proba_t is not None and abs(adj_w) > 1e-12:
            side = 1.0 if adj_w > 0.0 else -1.0
            p_win = self._meta_label_stage.predict_p_win(
                proba=proba_t,
                edge_bps=eff_edge,
                std_bps=std_t,
                confidence=conf_t,
                cost_bps=cost_bps,
                side_sign=side,
                realized_vol=realized_vol,
            )
            adj_w = self._meta_label_stage.apply_gate(
                weight=adj_w,
                prev_weight=self._prev_weight,
                p_win=p_win,
            )
        for ov in self._post_meta_overlays:
            adj_w = ov.step(
                weight=adj_w,
                prev_weight=self._prev_weight,
                close_t=close_t,
                confidence_t=conf_t,
            )
        if (
            self._flat_minutes is not None
            and minute_of_day is not None
            and minute_of_day >= self._flat_minutes
        ):
            self._turnover.reset()
            self._prev_weight = 0.0
            return 0.0
        final_w = self._turnover.step(adj_w)
        self._prev_weight = final_w
        return final_w

    def step(
        self,
        *,
        proba_t: NDArray[np.float32] | NDArray[np.float64],
        score_t: float,
        close_t: float,
        cost_bps: float,
        timestamp_t: np.datetime64 | None = None,
    ) -> float:
        edge_t = self._edge.step(proba_t)
        std_t = self._edge.step_std(proba_t)
        conf_t = float(entropy_confidence(proba_t)[0])
        mod: int | None = None
        if timestamp_t is not None and self._flat_minutes is not None:
            mod = int(timestamp_t.astype("datetime64[m]").astype(np.int64) % 1440)
        return self.step_precomputed(
            edge_t=edge_t,
            conf_t=conf_t,
            score_t=score_t,
            close_t=close_t,
            cost_bps=cost_bps,
            minute_of_day=mod,
            std_t=std_t,
            proba_t=proba_t,
        )


class ComposedOrderEngine:
    """High-level 4-stage Predict-to-Order engine supporting batch & streaming execution."""

    def __init__(
        self,
        *,
        edge_estimator: ExpectedReturnEdge,
        policy: BaseOrderPolicy,
        turnover_controller: NoTradeBandController | None = None,
        risk_overlays: Sequence[BaseRiskOverlay] = (),
        session_flat_time: str | None = None,
        session_bar_minutes: int = 5,
        session_scaling: bool = True,
        edge_center_window: int = 0,
        edge_bias_bps: float = 0.0,
        pipeline_preset: Literal["standard", "pure_proba"] = "standard",
        meta_label_stage: MetaLabelGateStage | None = None,
    ) -> None:
        if pipeline_preset not in ("standard", "pure_proba"):
            raise ValueError(f"Unsupported pipeline_preset: {pipeline_preset!r}")
        self.edge_estimator = edge_estimator
        self.policy = policy
        self.turnover_controller = turnover_controller or NoTradeBandController(delta=0.0)
        self.pipeline_preset: Literal["standard", "pure_proba"] = pipeline_preset
        self.edge_bias_bps: float = float(edge_bias_bps)
        self.meta_label_stage: MetaLabelGateStage | None = (
            deepcopy(meta_label_stage) if meta_label_stage is not None else None
        )
        self.risk_overlays = tuple(
            ov
            for ov in risk_overlays
            if not (pipeline_preset == "pure_proba" and isinstance(ov, VolatilityTargetOverlay))
        )
        self.session_flat_time = session_flat_time
        self.session_bar_minutes = max(int(session_bar_minutes), 1)
        self.session_scaling = bool(session_scaling)
        self.edge_center_window = max(int(edge_center_window), 0)
        self.pipeline: ExecutionPipeline = ExecutionPipeline.from_preset(
            self.pipeline_preset,
            edge_estimator=self.edge_estimator,
            policy=self.policy,
            turnover_controller=self.turnover_controller,
            risk_overlays=self.risk_overlays,
            session_flat_time=self.session_flat_time,
            session_bar_minutes=self.session_bar_minutes,
            session_scaling=self.session_scaling,
            edge_bias_bps=self.edge_bias_bps,
            edge_center_window=self.edge_center_window,
            meta_label_stage=self.meta_label_stage,
        )

    def create_stream(self) -> StreamingOrderEngine:
        return StreamingOrderEngine(
            edge_estimator=self.edge_estimator,
            policy=self.policy,
            turnover_controller=self.turnover_controller,
            risk_overlays=self.risk_overlays,
            session_flat_time=self.session_flat_time,
            session_bar_minutes=self.session_bar_minutes,
            session_scaling=self.session_scaling,
            edge_center_window=self.edge_center_window,
            edge_bias_bps=self.edge_bias_bps,
            pipeline_preset=self.pipeline_preset,
            meta_label_stage=self.meta_label_stage,
        )

    def generate_batch(self, ctx: ExecutionContext) -> OrderPlan:
        return self.pipeline.generate_batch(ctx)
