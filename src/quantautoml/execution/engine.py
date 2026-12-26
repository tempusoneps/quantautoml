"""Composed 4-stage Predict-to-Order engine with guaranteed Batch == Streaming parity."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from collections.abc import Sequence
from copy import deepcopy
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.exceptions import DataLeakageError
from quantautoml.execution.contracts import ExecutionContext, OrderPlan
from quantautoml.execution.edge import ExpectedReturnEdge, entropy_confidence
from quantautoml.execution.pipeline import ExecutionPipeline
from quantautoml.execution.policies import BaseOrderPolicy, NeutralCrossHysteresisPolicy
from quantautoml.execution.risk import BaseRiskOverlay, VolatilityTargetOverlay
from quantautoml.execution.stages.meta_label import MetaLabelGateStage
from quantautoml.execution.stages.tree_kelly import BoostedTreeKellyStage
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
        edge_center_method: Literal["mean", "median"] = "mean",
        edge_center_min_warmup: int = 0,
        edge_bias_bps: float = 0.0,
        pipeline_preset: Literal["standard", "pure_proba"] = "standard",
        meta_label_stage: MetaLabelGateStage | BoostedTreeKellyStage | None = None,
    ) -> None:
        if pipeline_preset not in ("standard", "pure_proba"):
            raise ValueError(f"Unsupported pipeline_preset: {pipeline_preset!r}")
        if edge_center_method not in ("mean", "median"):
            raise ValueError(f"Unsupported edge_center_method: {edge_center_method!r}")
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
        self._meta_label_stage: MetaLabelGateStage | BoostedTreeKellyStage | None = (
            deepcopy(meta_label_stage) if meta_label_stage is not None else None
        )
        self._flat_minutes = _parse_hhmm(session_flat_time)
        self._bar_minutes = max(int(session_bar_minutes), 1)
        self._session_scaling = bool(session_scaling)
        self._edge_center_window = max(int(edge_center_window), 0)
        self._edge_center_method: Literal["mean", "median"] = edge_center_method
        self._edge_center_min_warmup = max(int(edge_center_min_warmup), 0)
        self._edge_bias_bps: float = float(edge_bias_bps)
        self._edge_buf: deque[float] = deque()
        self._edge_sorted: list[float] = []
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
        self._edge_sorted.clear()
        self._edge_sum = 0.0
        self._prev_weight = 0.0

    def reset_position_state(self) -> None:
        """Reset active position/turnover state after warm-up while keeping rolling buffers."""
        if hasattr(self._policy, "_state"):
            self._policy._state = 0.0  # type: ignore[attr-defined]
        for ov in self._vol_overlays:
            ov.reset_position_state()
        self._turnover.reset()
        self._prev_weight = 0.0

    def warmup(
        self,
        warmup_ctx: ExecutionContext,
        *,
        target_first_ts: np.datetime64 | None = None,
    ) -> None:
        """Warm up rolling causal buffers from a strictly preceding segment (RULE-1 enforced)."""
        if target_first_ts is not None and not np.isnat(target_first_ts):
            wu_ts = np.asarray(warmup_ctx.timestamps)
            valid_wu = wu_ts[~np.isnat(wu_ts)]
            if valid_wu.size > 0 and valid_wu[-1] >= target_first_ts:
                raise DataLeakageError(
                    "warmup_ctx must strictly precede target context chronologically (RULE-1)"
                )
        max_k = 0
        if self._edge_center_window >= 2:
            max_k = max(max_k, self._edge_center_window)
        if isinstance(self._policy, NeutralCrossHysteresisPolicy):
            max_k = max(max_k, self._policy.rank_window)
        for ov in self._vol_overlays:
            max_k = max(max_k, ov.lookback + 1)
        n_wu = len(warmup_ctx.close_px)
        if n_wu == 0 or max_k == 0:
            return
        start = max(0, n_wu - max_k)
        proba64 = np.asarray(warmup_ctx.proba[start:], dtype=np.float64)
        v_edge = self._edge.transform(proba64)
        v_std = self._edge.transform_std(proba64)
        v_conf = entropy_confidence(proba64)
        ts_tail = warmup_ctx.timestamps[start:]
        mods = (
            (ts_tail.astype("datetime64[m]").astype(np.int64) % 1440)
            if self._flat_minutes is not None
            else None
        )
        has_nat = bool(np.any(np.isnat(ts_tail))) if mods is not None else False
        scores_tail = warmup_ctx.scores[start:]
        close_tail = warmup_ctx.close_px[start:]
        cost_bps = warmup_ctx.cost_bps
        for i in range(len(close_tail)):
            mod_t = None if (mods is None or (has_nat and np.isnat(ts_tail[i]))) else int(mods[i])
            self.step_precomputed(
                edge_t=float(v_edge[i]),
                conf_t=float(v_conf[i]),
                score_t=float(scores_tail[i]),
                close_t=float(close_tail[i]),
                cost_bps=cost_bps,
                minute_of_day=mod_t,
                std_t=float(v_std[i]),
                proba_t=proba64[i],
            )
        self.reset_position_state()

    def _center_edge(self, edge_t: float) -> float:
        if not math.isfinite(edge_t):
            return edge_t
        shifted = float(edge_t) - self._edge_bias_bps
        if self._edge_center_window < 2:
            return shifted
        req = max(1, self._edge_center_min_warmup)
        if len(self._edge_buf) >= req:
            if self._edge_center_method == "median":
                m = len(self._edge_sorted)
                mid = m // 2
                center = (
                    self._edge_sorted[mid]
                    if (m % 2 == 1)
                    else 0.5 * (self._edge_sorted[mid - 1] + self._edge_sorted[mid])
                )
            else:
                center = self._edge_sum / float(len(self._edge_buf))
            centered = shifted - center
        else:
            centered = shifted
        if len(self._edge_buf) == self._edge_center_window:
            old = self._edge_buf.popleft()
            self._edge_sum -= old
            if self._edge_center_method == "median":
                idx = bisect_left(self._edge_sorted, old)
                if idx < len(self._edge_sorted) and self._edge_sorted[idx] == old:
                    self._edge_sorted.pop(idx)
        self._edge_buf.append(shifted)
        self._edge_sum += shifted
        if self._edge_center_method == "median":
            insort(self._edge_sorted, shifted)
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
        past_ret_z = 0.0
        for ov in self._vol_overlays:
            adj_w = ov.step(
                weight=adj_w,
                prev_weight=self._prev_weight,
                close_t=close_t,
                confidence_t=conf_t,
            )
            realized_vol = ov.last_ann_vol
            past_ret_z = ov.last_past_ret_z
        if (
            self._meta_label_stage is not None
            and self._meta_label_stage.threshold > 0.0
            and proba_t is not None
            and abs(adj_w) > 1e-12
        ):
            is_new_or_flip = abs(self._prev_weight) <= 1e-9 or (adj_w * self._prev_weight < 0.0)
            if is_new_or_flip:
                side = 1.0 if adj_w > 0.0 else -1.0
                if isinstance(self._meta_label_stage, BoostedTreeKellyStage):
                    p_win = self._meta_label_stage.predict_p_win(
                        proba=proba_t,
                        edge_bps=eff_edge,
                        std_bps=std_t,
                        confidence=conf_t,
                        cost_bps=cost_bps,
                        side_sign=side,
                        realized_vol=realized_vol,
                        past_ret_z=past_ret_z,
                        minute_of_day=minute_of_day,
                    )
                else:
                    p_win = self._meta_label_stage.predict_p_win(
                        proba=proba_t,
                        edge_bps=eff_edge,
                        std_bps=std_t,
                        confidence=conf_t,
                        cost_bps=cost_bps,
                        side_sign=side,
                        realized_vol=realized_vol,
                        past_ret_z=past_ret_z,
                    )
                adj_w = self._meta_label_stage.apply_gate(
                    weight=adj_w,
                    prev_weight=self._prev_weight,
                    p_win=p_win,
                )
            elif self._meta_label_stage.mode == "scale":
                capped = min(abs(self._prev_weight), abs(adj_w))
                adj_w = float(math.copysign(capped, adj_w))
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
        if timestamp_t is not None and (
            self._flat_minutes is not None
            or isinstance(self._meta_label_stage, BoostedTreeKellyStage)
        ):
            if not np.isnat(timestamp_t):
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
        edge_center_method: Literal["mean", "median"] = "mean",
        edge_center_min_warmup: int = 0,
        edge_bias_bps: float = 0.0,
        pipeline_preset: Literal["standard", "pure_proba"] = "standard",
        meta_label_stage: MetaLabelGateStage | BoostedTreeKellyStage | None = None,
    ) -> None:
        if pipeline_preset not in ("standard", "pure_proba"):
            raise ValueError(f"Unsupported pipeline_preset: {pipeline_preset!r}")
        if edge_center_method not in ("mean", "median"):
            raise ValueError(f"Unsupported edge_center_method: {edge_center_method!r}")
        self.edge_estimator = edge_estimator
        self.policy = policy
        self.turnover_controller = turnover_controller or NoTradeBandController(delta=0.0)
        self.pipeline_preset: Literal["standard", "pure_proba"] = pipeline_preset
        self.edge_bias_bps: float = float(edge_bias_bps)
        self.meta_label_stage: MetaLabelGateStage | BoostedTreeKellyStage | None = (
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
        self.edge_center_method: Literal["mean", "median"] = edge_center_method
        self.edge_center_min_warmup = max(int(edge_center_min_warmup), 0)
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
            edge_center_method=self.edge_center_method,
            edge_center_min_warmup=self.edge_center_min_warmup,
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
            edge_center_method=self.edge_center_method,
            edge_center_min_warmup=self.edge_center_min_warmup,
            edge_bias_bps=self.edge_bias_bps,
            pipeline_preset=self.pipeline_preset,
            meta_label_stage=self.meta_label_stage,
        )

    def generate_batch(
        self,
        ctx: ExecutionContext,
        *,
        warmup_ctx: ExecutionContext | None = None,
    ) -> OrderPlan:
        stream = self.create_stream()
        n = len(ctx.close_px)
        if warmup_ctx is not None:
            first_ts = ctx.timestamps[0] if n > 0 else None
            stream.warmup(warmup_ctx, target_first_ts=first_ts)
        proba64 = np.asarray(ctx.proba, dtype=np.float64)
        v_edge = self.edge_estimator.transform(proba64)
        v_std = self.edge_estimator.transform_std(proba64)
        v_conf = entropy_confidence(proba64)
        ts_arr = ctx.timestamps
        mods = (
            (ts_arr.astype("datetime64[m]").astype(np.int64) % 1440)
            if (
                stream._flat_minutes is not None
                or isinstance(stream._meta_label_stage, BoostedTreeKellyStage)
            )
            else None
        )
        has_nat = bool(np.any(np.isnat(ts_arr))) if mods is not None else False
        scores_arr = ctx.scores
        close_arr = ctx.close_px
        cost_bps = ctx.cost_bps
        weights = np.empty(n, dtype=np.float64)
        step_pre = stream.step_precomputed
        for t in range(n):
            mod_t = None if (mods is None or (has_nat and np.isnat(ts_arr[t]))) else int(mods[t])
            weights[t] = step_pre(
                edge_t=float(v_edge[t]),
                conf_t=float(v_conf[t]),
                score_t=float(scores_arr[t]),
                close_t=float(close_arr[t]),
                cost_bps=cost_bps,
                minute_of_day=mod_t,
                std_t=float(v_std[t]),
                proba_t=proba64[t],
            )
        return OrderPlan(
            target_weights=weights,
            edge_bps=v_edge.astype(np.float64, copy=False),
            confidence=v_conf.astype(np.float64, copy=False),
        )
