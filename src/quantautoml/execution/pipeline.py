"""Composable, leakage-safe ExecutionPipeline with guaranteed Batch == Streaming parity."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import ClassVar, Literal, Self

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.exceptions import DataLeakageError
from quantautoml.execution.contracts import ExecutionContext, OrderPlan
from quantautoml.execution.edge import ExpectedReturnEdge, entropy_confidence
from quantautoml.execution.policies import BaseOrderPolicy, NeutralCrossHysteresisPolicy
from quantautoml.execution.risk import (
    BaseRiskOverlay,
    EntropyGateOverlay,
    VolatilityTargetOverlay,
)
from quantautoml.execution.stages.base import (
    BarInput,
    BaseExecutionStage,
    ExecutionState,
    StageFitContext,
    StageKind,
    StageSpec,
)
from quantautoml.execution.stages.builtin import (
    EdgeCenterStage,
    EdgeEVStage,
    EntropyGateStage,
    NoTradeBandStage,
    PolicyStage,
    SessionFlatStage,
    VolatilityTargetStage,
)
from quantautoml.execution.stages.meta_label import MetaLabelGateStage
from quantautoml.execution.stages.tree_kelly import BoostedTreeKellyStage
from quantautoml.execution.turnover import NoTradeBandController

_FORBIDDEN_FIT_SEGMENTS: tuple[str, ...] = ("val", "validation", "oos", "test")


def _is_forbidden_segment_name(seg_name: str) -> bool:
    norm = seg_name.strip().lower()
    return any(
        norm == tok or norm.startswith(f"{tok}_") or norm.startswith(f"{tok}-")
        for tok in _FORBIDDEN_FIT_SEGMENTS
    )


class _RiskOverlayAdapterStage(BaseExecutionStage):
    """Internal adapter wrapping arbitrary custom ``BaseRiskOverlay`` instances."""

    name: ClassVar[str] = "custom_risk_overlay"
    kind: ClassVar[StageKind] = "risk"

    def __init__(self, overlay: BaseRiskOverlay) -> None:
        self.overlay = overlay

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
            params={"overlay_class": type(self.overlay).__name__},
        )


class StreamingExecutionPipeline:
    """Stateful bar-by-bar execution pipeline (guaranteed identical to batch)."""

    def __init__(self, stages: Sequence[BaseExecutionStage]) -> None:
        self._stages: tuple[BaseExecutionStage, ...] = tuple(stages)
        self._prev_weight: float = 0.0
        self.reset()

    @property
    def stages(self) -> tuple[BaseExecutionStage, ...]:
        return self._stages

    @property
    def prev_weight(self) -> float:
        return self._prev_weight

    def reset(self) -> None:
        for stage in self._stages:
            stage.reset()
        self._prev_weight = 0.0

    def reset_position_state(self) -> None:
        """Reset active position/turnover state after warm-up while keeping rolling buffers."""
        for stage in self._stages:
            if isinstance(stage, PolicyStage):
                if hasattr(stage.policy, "_state"):
                    stage.policy._state = 0.0  # type: ignore[attr-defined]
            elif isinstance(stage, VolatilityTargetStage):
                stage.overlay.reset_position_state()
            elif isinstance(stage, NoTradeBandStage):
                stage.reset()
        self._prev_weight = 0.0

    def max_warmup_bars(self) -> int:
        """Maximum trailing bars needed to fully warm up causal rolling buffers."""
        max_k = 0
        for stage in self._stages:
            if isinstance(stage, EdgeCenterStage) and stage.window >= 2:
                max_k = max(max_k, stage.window)
            elif isinstance(stage, PolicyStage) and isinstance(
                stage.policy, NeutralCrossHysteresisPolicy
            ):
                max_k = max(max_k, stage.policy.rank_window)
            elif isinstance(stage, VolatilityTargetStage):
                max_k = max(max_k, stage.overlay.lookback + 1)
        return max_k

    def warmup(
        self,
        warmup_ctx: ExecutionContext,
        *,
        target_first_ts: np.datetime64 | None = None,
    ) -> None:
        """Warm up causal rolling buffers from a strictly preceding segment (RULE-1 enforced)."""
        if target_first_ts is not None and not np.isnat(target_first_ts):
            wu_ts = np.asarray(warmup_ctx.timestamps)
            valid_wu = wu_ts[~np.isnat(wu_ts)]
            if valid_wu.size > 0 and valid_wu[-1] >= target_first_ts:
                raise DataLeakageError(
                    "warmup_ctx must strictly precede target context chronologically (RULE-1)"
                )
        n_wu = len(warmup_ctx.close_px)
        max_k = self.max_warmup_bars()
        if n_wu == 0 or max_k == 0:
            return
        start = max(0, n_wu - max_k)
        proba64 = np.asarray(warmup_ctx.proba[start:], dtype=np.float64)
        scores_tail = warmup_ctx.scores[start:]
        close_tail = warmup_ctx.close_px[start:]
        ts_tail = warmup_ctx.timestamps[start:]
        n_tail = len(close_tail)
        if self._stages and type(self._stages[0]) is EdgeEVStage:
            edge_stage = self._stages[0]
            v_edge = edge_stage.edge_estimator.transform(proba64)
            v_std = edge_stage.edge_estimator.transform_std(proba64)
            v_conf = entropy_confidence(proba64)
            mods = (
                (ts_tail.astype("datetime64[m]").astype(np.int64) % 1440)
                if edge_stage.has_session_flat
                else None
            )
            for t in range(n_tail):
                ts_t = ts_tail[t]
                mod_t = None if mods is None or np.isnat(ts_t) else int(mods[t])
                e_t = float(v_edge[t])
                bar = BarInput(
                    proba=proba64[t],
                    score=float(scores_tail[t]),
                    close=float(close_tail[t]),
                    cost_bps=warmup_ctx.cost_bps,
                    timestamp=ts_t,
                )
                self.step_from(
                    bar,
                    initial_signals={
                        "edge_bps": e_t,
                        "raw_edge_bps": e_t,
                        "std_bps": float(v_std[t]),
                        "confidence": float(v_conf[t]),
                        "tau_rem": edge_stage.tau_rem(mod_t),
                    },
                    start_index=1,
                )
        else:
            for t in range(n_tail):
                bar = BarInput(
                    proba=proba64[t],
                    score=float(scores_tail[t]),
                    close=float(close_tail[t]),
                    cost_bps=warmup_ctx.cost_bps,
                    timestamp=ts_tail[t],
                )
                self.step(bar)
        self.reset_position_state()

    def step_from(
        self,
        bar: BarInput,
        *,
        initial_signals: dict[str, float] | None = None,
        start_index: int = 0,
    ) -> ExecutionState:
        """Advance one bar starting at ``start_index`` with optional precomputed signals."""
        state = ExecutionState(
            bar=bar,
            weight=0.0,
            prev_weight=self._prev_weight,
            signals={} if initial_signals is None else initial_signals,
        )
        for stage in self._stages[start_index:]:
            stage.step(state)
        self._prev_weight = state.weight
        return state

    def step(self, bar: BarInput) -> ExecutionState:
        """Advance one bar through every stage causally."""
        return self.step_from(bar)


class ExecutionPipeline:
    """Composable sequence of ``BaseExecutionStage`` components (Phase 06)."""

    def __init__(self, stages: Sequence[BaseExecutionStage]) -> None:
        self._stages: tuple[BaseExecutionStage, ...] = tuple(stages)

    @property
    def stages(self) -> tuple[BaseExecutionStage, ...]:
        return self._stages

    def fit(self, ctx: StageFitContext) -> Self:
        """Fit stages sequentially strictly on calibration segments (RULE-1 enforced)."""
        seen_ts: NDArray[np.int64] | None = None
        for seg_name, seg_ctx, _ in ctx.cal_segments:
            if _is_forbidden_segment_name(seg_name):
                raise DataLeakageError(
                    f"ExecutionPipeline.fit() forbids non-calibration segment {seg_name!r} (RULE-1)"
                )
            ts_arr = np.asarray(seg_ctx.timestamps).astype("datetime64[ns]")
            valid_ts = np.unique(ts_arr[~np.isnat(ts_arr)].astype(np.int64))
            if seen_ts is None:
                seen_ts = valid_ts
            elif valid_ts.size > 0 and seen_ts.size > 0:
                overlap = np.intersect1d(seen_ts, valid_ts, assume_unique=True)
                if overlap.size > 0:
                    raise DataLeakageError(
                        f"ExecutionPipeline.fit() detected {overlap.size} overlapping timestamp(s) "
                        f"in calibration segment {seg_name!r} (RULE-1)"
                    )
                seen_ts = np.union1d(seen_ts, valid_ts)
            elif valid_ts.size > 0:
                seen_ts = valid_ts

        fitted: list[BaseExecutionStage] = []
        last_edge_stage: EdgeEVStage | None = None
        for stage in self._stages:
            if isinstance(stage, EdgeCenterStage) and stage.cal_center:
                cal_edges = self._collect_cal_edges(ctx, fitted, last_edge_stage)
                stage.fit(ctx, cal_edges=cal_edges)
            elif isinstance(stage, MetaLabelGateStage):
                cal_upstream = self._collect_cal_upstream(ctx, fitted)
                stage.fit(ctx, cal_upstream=cal_upstream)
            else:
                stage.fit(ctx)
            if type(stage) is EdgeEVStage:
                last_edge_stage = stage
            fitted.append(stage)
        return self

    @staticmethod
    def _collect_cal_upstream(
        ctx: StageFitContext,
        upstream_stages: Sequence[BaseExecutionStage],
    ) -> list[
        tuple[
            ExecutionContext,
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
    ]:
        if not ctx.cal_segments or not upstream_stages:
            return []
        prefix = ExecutionPipeline(upstream_stages)
        out: list[
            tuple[
                ExecutionContext,
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
            ]
        ] = []
        for _, seg_ctx, _ in ctx.cal_segments:
            n = len(seg_ctx.close_px)
            edges = np.empty(n, dtype=np.float64)
            stds = np.empty(n, dtype=np.float64)
            confs = np.empty(n, dtype=np.float64)
            vols = np.empty(n, dtype=np.float64)
            past_rets = np.empty(n, dtype=np.float64)
            stream = prefix.create_stream()
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            for t in range(n):
                st = stream.step(
                    BarInput(
                        proba=proba64[t],
                        score=float(seg_ctx.scores[t]),
                        close=float(seg_ctx.close_px[t]),
                        cost_bps=seg_ctx.cost_bps,
                        timestamp=seg_ctx.timestamps[t],
                    )
                )
                edges[t] = st.signals.get("edge_bps", 0.0)
                stds[t] = st.signals.get("std_bps", 1.0)
                confs[t] = st.signals.get("confidence", 1.0)
                vols[t] = st.signals.get("realized_vol", 0.0)
                past_rets[t] = st.signals.get("past_ret_z", 0.0)
            out.append((seg_ctx, edges, stds, confs, vols, past_rets))
        return out

    @staticmethod
    def _collect_cal_edges(
        ctx: StageFitContext,
        upstream_stages: Sequence[BaseExecutionStage],
        last_edge_stage: EdgeEVStage | None,
    ) -> NDArray[np.float64] | None:
        if not ctx.cal_segments:
            return None
        if (
            last_edge_stage is not None
            and len(upstream_stages) == 1
            and upstream_stages[0] is last_edge_stage
        ):
            parts = [
                last_edge_stage.edge_estimator.transform(seg_ctx.proba)
                for _, seg_ctx, _ in ctx.cal_segments
            ]
            return np.concatenate(parts).astype(np.float64)
        if not upstream_stages:
            return None
        prefix = ExecutionPipeline(upstream_stages)
        edges_out: list[float] = []
        for _, seg_ctx, _ in ctx.cal_segments:
            stream = prefix.create_stream()
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            for t in range(len(seg_ctx.close_px)):
                st = stream.step(
                    BarInput(
                        proba=proba64[t],
                        score=float(seg_ctx.scores[t]),
                        close=float(seg_ctx.close_px[t]),
                        cost_bps=seg_ctx.cost_bps,
                        timestamp=seg_ctx.timestamps[t],
                    )
                )
                edges_out.append(st.signals.get("edge_bps", 0.0))
        return np.asarray(edges_out, dtype=np.float64)

    def create_stream(self) -> StreamingExecutionPipeline:
        """Create an isolated, reset streaming copy of this pipeline."""
        cloned = [deepcopy(stage) for stage in self._stages]
        return StreamingExecutionPipeline(cloned)

    def generate_batch(
        self,
        ctx: ExecutionContext,
        *,
        warmup_ctx: ExecutionContext | None = None,
    ) -> OrderPlan:
        """Run the pipeline over an ``ExecutionContext`` with exact streaming parity."""
        stream = self.create_stream()
        n = len(ctx.close_px)
        if warmup_ctx is not None:
            first_ts = ctx.timestamps[0] if n > 0 else None
            stream.warmup(warmup_ctx, target_first_ts=first_ts)
        weights = np.empty(n, dtype=np.float64)
        edge_bps = np.empty(n, dtype=np.float64)
        confidence = np.empty(n, dtype=np.float64)
        proba64 = np.asarray(ctx.proba, dtype=np.float64)

        if stream.stages and type(stream.stages[0]) is EdgeEVStage:
            edge_stage = stream.stages[0]
            v_edge = edge_stage.edge_estimator.transform(proba64)
            v_std = edge_stage.edge_estimator.transform_std(proba64)
            v_conf = entropy_confidence(proba64)
            mods = (
                (ctx.timestamps.astype("datetime64[m]").astype(np.int64) % 1440)
                if edge_stage.has_session_flat
                else None
            )
            for t in range(n):
                ts_t = ctx.timestamps[t]
                mod_t = None if mods is None or np.isnat(ts_t) else int(mods[t])
                e_t = float(v_edge[t])
                c_t = float(v_conf[t])
                bar = BarInput(
                    proba=proba64[t],
                    score=float(ctx.scores[t]),
                    close=float(ctx.close_px[t]),
                    cost_bps=ctx.cost_bps,
                    timestamp=ts_t,
                )
                state = stream.step_from(
                    bar,
                    initial_signals={
                        "edge_bps": e_t,
                        "raw_edge_bps": e_t,
                        "std_bps": float(v_std[t]),
                        "confidence": c_t,
                        "tau_rem": edge_stage.tau_rem(mod_t),
                    },
                    start_index=1,
                )
                weights[t] = state.weight
                edge_bps[t] = state.signals.get("raw_edge_bps", state.signals.get("edge_bps", 0.0))
                confidence[t] = state.signals.get("confidence", 1.0)
        else:
            for t in range(n):
                bar = BarInput(
                    proba=proba64[t],
                    score=float(ctx.scores[t]),
                    close=float(ctx.close_px[t]),
                    cost_bps=ctx.cost_bps,
                    timestamp=ctx.timestamps[t],
                )
                state = stream.step(bar)
                weights[t] = state.weight
                edge_bps[t] = state.signals.get("raw_edge_bps", state.signals.get("edge_bps", 0.0))
                confidence[t] = state.signals.get("confidence", 1.0)

        return OrderPlan(
            target_weights=weights,
            edge_bps=edge_bps,
            confidence=confidence,
        )

    def stage_specs(self) -> list[StageSpec]:
        """Return ordered serialized specs for every stage in the pipeline."""
        return [stage.to_spec() for stage in self._stages]

    @classmethod
    def from_preset(
        cls,
        preset: Literal["standard", "pure_proba"],
        *,
        edge_estimator: ExpectedReturnEdge,
        policy: BaseOrderPolicy,
        turnover_controller: NoTradeBandController | None = None,
        risk_overlays: Sequence[BaseRiskOverlay] = (),
        session_flat_time: str | None = None,
        session_bar_minutes: int = 5,
        session_scaling: bool = True,
        edge_bias_bps: float = 0.0,
        edge_cal_center: bool = False,
        edge_center_window: int = 0,
        edge_center_method: Literal["mean", "median"] = "mean",
        edge_center_min_warmup: int = 0,
        vol_target_annual: float | None = None,
        vol_lookback: int = 42,
        vol_lock_on_entry: bool = False,
        periods_per_year: float = 12000.0,
        min_confidence: float = 0.0,
        meta_label_stage: MetaLabelGateStage | BoostedTreeKellyStage | None = None,
    ) -> ExecutionPipeline:
        """Build a standard or ``pure_proba`` execution pipeline from high-level components."""
        if preset not in ("standard", "pure_proba"):
            raise ValueError(f"Unsupported pipeline preset: {preset!r}")

        stages: list[BaseExecutionStage] = [
            EdgeEVStage(
                edge_estimator=edge_estimator,
                session_flat_time=session_flat_time,
                session_bar_minutes=session_bar_minutes,
                session_scaling=session_scaling,
            )
        ]

        if edge_cal_center or edge_center_window >= 2 or edge_bias_bps != 0.0:
            stages.append(
                EdgeCenterStage(
                    edge_bias_bps=edge_bias_bps,
                    cal_center=edge_cal_center,
                    window=edge_center_window,
                    center_method=edge_center_method,
                    min_warmup=edge_center_min_warmup,
                )
            )

        stages.append(PolicyStage(policy))

        vol_stages: list[BaseExecutionStage] = []
        post_meta_risk_stages: list[BaseExecutionStage] = []
        has_vol_overlay = False
        has_entropy_overlay = False
        for ov in risk_overlays:
            if isinstance(ov, VolatilityTargetOverlay):
                has_vol_overlay = True
                if preset != "pure_proba":
                    vol_stages.append(VolatilityTargetStage(overlay=ov))
            elif isinstance(ov, EntropyGateOverlay):
                has_entropy_overlay = True
                post_meta_risk_stages.append(EntropyGateStage(overlay=ov))
            else:
                post_meta_risk_stages.append(_RiskOverlayAdapterStage(ov))

        if preset != "pure_proba" and vol_target_annual is not None and not has_vol_overlay:
            vol_stages.append(
                VolatilityTargetStage(
                    vol_target_annual=vol_target_annual,
                    lookback=vol_lookback,
                    periods_per_year=periods_per_year,
                    lock_on_entry=vol_lock_on_entry,
                )
            )
        stages.extend(vol_stages)

        if meta_label_stage is not None:
            stages.append(meta_label_stage)

        stages.extend(post_meta_risk_stages)
        if min_confidence > 0.0 and not has_entropy_overlay:
            stages.append(EntropyGateStage(min_confidence=min_confidence))

        if session_flat_time is not None:
            stages.append(SessionFlatStage(session_flat_time=session_flat_time))

        stages.append(
            NoTradeBandStage(controller=turnover_controller)
            if turnover_controller is not None
            else NoTradeBandStage(delta=0.0)
        )

        return cls(stages)
