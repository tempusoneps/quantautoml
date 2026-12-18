"""PolicySelector: Fit on Train/Cal, search on Cal, validate & apply hurdle on Val (Zero-OOS-Leakage)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from quantautoml.common.config import ExecutionConfig
from quantautoml.common.exceptions import DataLeakageError, ExecutionError
from quantautoml.execution.contracts import (
    ExecutionContext,
    ExecutionMetricsSummary,
    PolicyArtifact,
)
from quantautoml.execution.edge import ExpectedReturnEdge
from quantautoml.execution.engine import ComposedOrderEngine
from quantautoml.execution.policies import (
    BaseOrderPolicy,
    ContinuousConvictionPolicy,
    CostAwareDeadzonePolicy,
    NeutralCrossHysteresisPolicy,
    RiskAdjustedEVPolicy,
)
from quantautoml.execution.risk import (
    BaseRiskOverlay,
    EntropyGateOverlay,
    VolatilityTargetOverlay,
)
from quantautoml.execution.turnover import NoTradeBandController

_SECONDS_PER_YEAR = 365.25 * 86400.0


class PolicyCandidateResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    policy_name: str
    policy_params: dict[str, float | int | str | bool | None]
    rebalance_delta: float
    cal_score: float
    cal_net_sharpe: float
    val_net_sharpe: float
    val_net_return_pct: float
    val_mdd: float
    val_n_trades: int
    cal_metrics: dict[str, ExecutionMetricsSummary]
    val_metrics: ExecutionMetricsSummary


@dataclass(frozen=True)
class PolicySelectionResult:
    artifact: PolicyArtifact
    selected_candidate: PolicyCandidateResult
    candidates: list[PolicyCandidateResult]
    baseline_val_net_sharpe: float
    hurdle_applied: bool


def _select_top_per_policy(
    by_cal: Sequence[PolicyCandidateResult], per_policy: int = 2
) -> list[PolicyCandidateResult]:
    """Keep up to ``per_policy`` Cal-ranked candidates per policy family so no single
    grid-heavy policy can crowd out other families before Val selection."""
    counts: dict[str, int] = {}
    pool: list[PolicyCandidateResult] = []
    for cand in by_cal:
        seen = counts.get(cand.policy_name, 0)
        if seen < per_policy:
            pool.append(cand)
            counts[cand.policy_name] = seen + 1
    return pool


def _is_eligible_baseline(cand: PolicyCandidateResult, cfg: ExecutionConfig) -> bool:
    """Return True only if a candidate satisfies Val trade-count and side-balance floors."""
    if cand.val_n_trades < cfg.min_trades_per_segment:
        return False
    if (
        cfg.min_side_trade_ratio > 0.0
        and cand.val_metrics.side_balance_ratio < cfg.min_side_trade_ratio
    ):
        return False
    return True


def _val_selection_score(cand: PolicyCandidateResult, cfg: ExecutionConfig) -> float:
    """Stability-aware selection score across Cal segments and Val.

    Combines Val Net Sharpe with worst-case Net Sharpe across all Cal+Val slices and
    penalizes excessive Val drawdown and insufficient trade counts, preventing
    single-segment Val spikes from overriding more consistent policies.
    """
    seg_sharpes = [m.net_sharpe for m in cand.cal_metrics.values()] + [cand.val_net_sharpe]
    worst_sharpe = min(seg_sharpes)
    mdd_pen = cfg.mdd_penalty_weight * max(0.0, cand.val_mdd - cfg.max_mdd_penalty_threshold)
    trade_pen = 2.0 if cand.val_n_trades < cfg.min_trades_per_segment else 0.0
    side_pen = (
        1.5
        if cfg.min_side_trade_ratio > 0.0
        and cand.val_metrics.side_balance_ratio < cfg.min_side_trade_ratio
        else 0.0
    )
    drag_pen = (
        max(
            0.0,
            (cand.val_metrics.gross_sharpe - cand.val_metrics.net_sharpe) - cfg.max_sharpe_drag,
        )
        if cfg.max_sharpe_drag is not None
        else 0.0
    )
    return 0.5 * cand.val_net_sharpe + 0.5 * worst_sharpe - mdd_pen - trade_pen - side_pen - drag_pen


def evaluate_weights_summary(
    *,
    weights: NDArray[np.float64],
    ctx: ExecutionContext,
    execution_price: str,
) -> ExecutionMetricsSummary:
    """Pure-numpy friction-aware summary matching FrictionCostModel."""
    if execution_price == "next_open":
        market = ctx.open_px[2:] / ctx.open_px[1:-1] - 1.0
        pos = weights[:-2]
    else:
        market = ctx.close_px[1:] / ctx.close_px[:-1] - 1.0
        pos = weights[:-1]

    periods = _periods_per_year(ctx.timestamps)
    prev = np.concatenate(([0.0], pos[:-1]))
    turnover = 0.5 * np.abs(pos - prev)
    cost = ctx.cost_bps / 1e4
    gross = pos * market
    net = gross - turnover * cost

    gross_sharpe = _annualized_sharpe(gross, periods)
    net_sharpe = _annualized_sharpe(net, periods)
    mdd = _max_drawdown(net)

    active = np.abs(pos) > 1e-9
    pos_sign = np.sign(pos)
    prev_sign = np.sign(prev)
    long_entries = int(np.sum((pos_sign > 0) & (pos_sign != prev_sign)))
    short_entries = int(np.sum((pos_sign < 0) & (pos_sign != prev_sign)))
    entries = long_entries + short_entries
    side_balance_ratio = float(min(long_entries, short_entries) / entries) if entries > 0 else 0.0
    avg_hold = float(active.sum()) / max(entries, 1)
    gross_ret_pct = float(np.sum(gross) * 100.0)
    net_ret_pct = float(np.sum(net) * 100.0)
    return ExecutionMetricsSummary(
        gross_sharpe=gross_sharpe,
        net_sharpe=net_sharpe,
        gross_return_pct=gross_ret_pct,
        net_return_pct=net_ret_pct,
        cost_drag_pct=gross_ret_pct - net_ret_pct,
        max_drawdown=mdd,
        mean_turnover=float(np.mean(turnover)) if len(turnover) else 0.0,
        n_trades=entries,
        avg_hold_bars=avg_hold,
        active_ratio=float(np.mean(active)) if len(active) else 0.0,
        long_trades=long_entries,
        short_trades=short_entries,
        side_balance_ratio=side_balance_ratio,
    )


class PolicySelector:
    """Fits EdgeEstimator on Train/Cal, searches candidate policies on Cal, selects on Val."""

    def __init__(self, cfg: ExecutionConfig, *, session_flat_time: str | None = None) -> None:
        self.cfg = cfg
        self.session_flat_time = session_flat_time

    def select(
        self,
        *,
        fit_y: NDArray[np.int32] | NDArray[np.float64] | NDArray[np.float32],
        fit_close: NDArray[np.float64],
        cal_contexts: Sequence[tuple[str, ExecutionContext, NDArray[np.int64]]],
        val_context: tuple[str, ExecutionContext, NDArray[np.int64]],
        oos_index: NDArray[np.int64] | None = None,
    ) -> PolicySelectionResult:
        if not cal_contexts:
            raise ExecutionError("cal_contexts must not be empty")
        val_name, val_ctx, val_idx = val_context

        # Leakage gate: OOS indices must NEVER appear in cal or val
        if oos_index is not None:
            for seg_name, _, seg_idx in [*cal_contexts, val_context]:
                if np.intersect1d(oos_index, seg_idx).size > 0:
                    raise DataLeakageError(
                        f"OOS rows overlap '{seg_name}' segment during policy selection"
                    )

        edge_est = ExpectedReturnEdge(horizon=self.cfg.edge_horizon).fit(
            y=fit_y,
            close_px=fit_close,
            classes=val_ctx.classes,
        )
        if self.cfg.edge_cal_center:
            cal_edges = np.concatenate([edge_est.transform(c.proba) for _, c, _ in cal_contexts])
            finite_edges = cal_edges[np.isfinite(cal_edges)]
            edge_bias_bps = float(np.mean(finite_edges)) if finite_edges.size > 0 else 0.0
        else:
            edge_bias_bps = 0.0
        periods = _periods_per_year(val_ctx.timestamps)
        candidate_specs = self._build_candidates()
        if not candidate_specs:
            raise ExecutionError("No execution policy candidates generated from config")

        results: list[PolicyCandidateResult] = []
        engines_by_id: dict[int, ComposedOrderEngine] = {}
        for policy, delta in candidate_specs:
            engine = self._compose(
                edge_est,
                policy,
                delta,
                periods,
                edge_bias_bps=edge_bias_bps,
            )
            cal_metrics: dict[str, ExecutionMetricsSummary] = {}
            cal_sharpes: list[float] = []
            cal_mdds: list[float] = []
            min_cal_trades = 10**9
            for seg_name, seg_ctx, _ in cal_contexts:
                plan = engine.generate_batch(seg_ctx)
                summary = evaluate_weights_summary(
                    weights=plan.target_weights,
                    ctx=seg_ctx,
                    execution_price=self.cfg.execution_price,
                )
                cal_metrics[seg_name] = summary
                cal_sharpes.append(summary.net_sharpe)
                cal_mdds.append(summary.max_drawdown)
                min_cal_trades = min(min_cal_trades, summary.n_trades)

            mean_cal_sharpe = float(np.mean(cal_sharpes))
            worst_cal_mdd = float(np.max(cal_mdds))
            mdd_pen = self.cfg.mdd_penalty_weight * max(
                0.0, worst_cal_mdd - self.cfg.max_mdd_penalty_threshold
            )
            trade_pen = 2.0 if min_cal_trades < self.cfg.min_trades_per_segment else 0.0
            cal_score = (
                mean_cal_sharpe
                - mdd_pen
                - trade_pen
                - self.cfg.complexity_penalty * policy.complexity
            )

            val_plan = engine.generate_batch(val_ctx)
            val_summary = evaluate_weights_summary(
                weights=val_plan.target_weights,
                ctx=val_ctx,
                execution_price=self.cfg.execution_price,
            )
            cand_result = PolicyCandidateResult(
                policy_name=policy.name,
                policy_params=policy.params_dict(),
                rebalance_delta=delta,
                cal_score=cal_score,
                cal_net_sharpe=mean_cal_sharpe,
                val_net_sharpe=val_summary.net_sharpe,
                val_net_return_pct=val_summary.net_return_pct,
                val_mdd=val_summary.max_drawdown,
                val_n_trades=val_summary.n_trades,
                cal_metrics=cal_metrics,
                val_metrics=val_summary,
            )
            results.append(cand_result)
            engines_by_id[id(cand_result)] = engine

        # Rank top candidates per policy family on Cal, then pick best stability-adjusted on Cal+Val
        by_cal = sorted(results, key=lambda r: r.cal_score, reverse=True)
        top_k = _select_top_per_policy(by_cal, per_policy=2)
        best_val = max(top_k, key=lambda r: _val_selection_score(r, self.cfg))

        # Earn Its Place: simplest eligible baseline (lowest complexity) vs best_val
        baseline = min(
            results,
            key=lambda r: (
                self._policy_complexity(r.policy_name),
                not _is_eligible_baseline(r, self.cfg),
                -r.cal_score,
            ),
        )
        hurdle_applied = False
        chosen = best_val
        if (
            _is_eligible_baseline(baseline, self.cfg)
            and self._policy_complexity(best_val.policy_name)
            > self._policy_complexity(baseline.policy_name)
        ):
            required = baseline.val_net_sharpe * (1.0 + self.cfg.hurdle_ratio)
            if baseline.val_net_sharpe > 0 and best_val.val_net_sharpe < required:
                chosen = baseline
                hurdle_applied = True

        chosen_engine = engines_by_id[id(chosen)]
        artifact = PolicyArtifact(
            policy_name=chosen.policy_name,
            classes=[float(c) for c in val_ctx.classes],
            class_means_bps=[float(x) for x in edge_est.class_means_bps],
            class_vars_bps2=[float(v) for v in edge_est.class_vars_bps2],
            edge_horizon=self.cfg.edge_horizon,
            policy_params=dict(chosen.policy_params),
            rebalance_delta=chosen.rebalance_delta,
            vol_target_annual=self.cfg.vol_target_annual,
            vol_lookback=self.cfg.vol_lookback,
            periods_per_year=periods,
            min_confidence=self.cfg.min_confidence,
            execution_price=self.cfg.execution_price,
            session_flat_time=self.session_flat_time,
            session_bar_minutes=self.cfg.session_bar_minutes,
            session_scaling=self.cfg.session_scaling,
            edge_center_window=self.cfg.edge_center_window,
            edge_bias_bps=edge_bias_bps,
            pipeline_preset=self.cfg.pipeline_preset,
            stages=[s.model_dump() for s in chosen_engine.pipeline.stage_specs()],
            fitted_on_segments=[name for name, _, _ in cal_contexts],
            selected_on_segment=val_name,
        )
        return PolicySelectionResult(
            artifact=artifact,
            selected_candidate=chosen,
            candidates=by_cal,
            baseline_val_net_sharpe=baseline.val_net_sharpe,
            hurdle_applied=hurdle_applied,
        )

    def _build_candidates(self) -> list[tuple[BaseOrderPolicy, float]]:
        specs: list[tuple[BaseOrderPolicy, float]] = []
        cfg = self.cfg
        if "risk_adjusted_ev" in cfg.candidates:
            deltas = sorted({0.0, float(cfg.rebalance_delta_grid[0])})
            for z_enter, z_exit in itertools.product(cfg.ev_z_enter_grid, cfg.ev_z_exit_grid):
                if z_exit < z_enter:
                    for delta in deltas:
                        specs.append(
                            (RiskAdjustedEVPolicy(z_enter=z_enter, z_exit=z_exit), delta)
                        )
        if "cost_aware_deadzone" in cfg.candidates:
            for mult, exit_m in itertools.product(cfg.cost_multiplier_grid, cfg.exit_multiplier_grid):
                if -mult <= exit_m <= mult:
                    specs.append(
                        (CostAwareDeadzonePolicy(cost_multiplier=mult, exit_multiplier=exit_m), 0.0)
                    )
        if "neutral_cross" in cfg.candidates:
            for enter_p, exit_p in itertools.product(cfg.enter_pct_grid, cfg.exit_pct_grid):
                if exit_p >= enter_p:
                    specs.append(
                        (
                            NeutralCrossHysteresisPolicy(
                                enter_pct=enter_p,
                                exit_pct=exit_p,
                                rank_window=cfg.rank_window,
                            ),
                            0.0,
                        )
                    )
        if "continuous_vol_target" in cfg.candidates:
            for mult, delta, dz in itertools.product(
                cfg.cost_multiplier_grid, cfg.rebalance_delta_grid, cfg.deadzone_bps_grid
            ):
                scale_bps = max(5.0, mult * 6.0)
                specs.append(
                    (
                        ContinuousConvictionPolicy(edge_scale_bps=scale_bps, deadzone_bps=dz),
                        delta,
                    )
                )
        return specs

    def _compose(
        self,
        edge_est: ExpectedReturnEdge,
        policy: BaseOrderPolicy,
        delta: float,
        periods: float,
        *,
        edge_bias_bps: float = 0.0,
    ) -> ComposedOrderEngine:
        overlays: list[BaseRiskOverlay] = []
        if self.cfg.pipeline_preset != "pure_proba" and self.cfg.vol_target_annual is not None:
            overlays.append(
                VolatilityTargetOverlay(
                    vol_target_annual=self.cfg.vol_target_annual,
                    lookback=self.cfg.vol_lookback,
                    periods_per_year=periods,
                )
            )
        if self.cfg.min_confidence > 0.0:
            overlays.append(EntropyGateOverlay(min_confidence=self.cfg.min_confidence))
        return ComposedOrderEngine(
            edge_estimator=edge_est,
            policy=policy,
            turnover_controller=NoTradeBandController(delta=delta),
            risk_overlays=overlays,
            session_flat_time=self.session_flat_time,
            session_bar_minutes=self.cfg.session_bar_minutes,
            session_scaling=self.cfg.session_scaling,
            edge_center_window=self.cfg.edge_center_window,
            edge_bias_bps=edge_bias_bps,
            pipeline_preset=self.cfg.pipeline_preset,
        )

    @staticmethod
    def _policy_complexity(name: str) -> float:
        return {
            "cost_aware_deadzone": 1.0,
            "risk_adjusted_ev": 1.25,
            "neutral_cross": 1.5,
            "continuous_vol_target": 2.0,
        }.get(name, 2.0)


def _periods_per_year(timestamps: NDArray[np.datetime64]) -> float:
    span = float((timestamps[-1] - timestamps[0]) / np.timedelta64(1, "s"))
    if span <= 0.0:
        return 12000.0
    return float((len(timestamps) - 1) / (span / _SECONDS_PER_YEAR))


def _annualized_sharpe(rets: NDArray[np.float64], periods_per_year: float) -> float:
    if len(rets) < 2:
        return 0.0
    sd = float(np.std(rets, ddof=1))
    if not np.isfinite(sd) or sd <= 1e-12:
        return 0.0
    return float(np.mean(rets) / sd * np.sqrt(periods_per_year))


def _max_drawdown(rets: NDArray[np.float64]) -> float:
    if len(rets) == 0:
        return 0.0
    eq = np.cumprod(1.0 + np.clip(rets, -0.99, 10.0))
    peak = np.maximum.accumulate(eq)
    dd = 1.0 - eq / np.maximum(peak, 1e-12)
    return float(np.max(dd))
