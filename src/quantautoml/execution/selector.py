"""PolicySelector: Fit on Train/Cal, search on Cal, validate & apply hurdle on Val (Zero-OOS-Leakage)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.stats import kurtosis, norm, skew

from quantautoml.common.config import ExecutionConfig
from quantautoml.common.exceptions import DataLeakageError, ExecutionError
from quantautoml.execution.contracts import (
    ExecutionContext,
    ExecutionMetricsSummary,
    PolicyArtifact,
)
from quantautoml.execution.edge import ExpectedReturnEdge, entropy_confidence
from quantautoml.execution.engine import ComposedOrderEngine
from quantautoml.execution.evolutionary import EvolvedGenome, NSGA2PolicyOptimizer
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
from quantautoml.execution.stages.base import BarInput, ExecutionState
from quantautoml.execution.stages.builtin import EdgeCenterStage
from quantautoml.execution.stages.meta_label import MetaLabelGateStage
from quantautoml.execution.stages.tree_kelly import BoostedTreeKellyStage
from quantautoml.execution.turnover import NoTradeBandController

_SECONDS_PER_YEAR = 365.25 * 86400.0
_TRADING_DAYS_PER_YEAR = 252.0
_MIN_DAILY_OBS = 5


class PolicyCandidateResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    policy_name: str
    policy_params: dict[str, float | int | str | bool | None]
    rebalance_delta: float
    edge_bias_bps: float = 0.0
    edge_center_window: int = 0
    meta_label_threshold: float = 0.0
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


def _debias_kind(cand: PolicyCandidateResult) -> str:
    if cand.edge_center_window >= 2:
        return "rolling"
    if abs(cand.edge_bias_bps) > 1e-9:
        return "static"
    return "raw"


def _select_top_per_policy(
    by_cal: Sequence[PolicyCandidateResult], per_policy: int = 2
) -> list[PolicyCandidateResult]:
    """Keep up to ``per_policy`` Cal-ranked candidates per (policy family, meta-gate, debias)
    so neither grid-heavy families nor raw/static/rolling debias branches crowd each other out."""
    counts: dict[tuple[str, bool, str], int] = {}
    pool: list[PolicyCandidateResult] = []
    for cand in by_cal:
        key = (cand.policy_name, cand.meta_label_threshold > 0.0, _debias_kind(cand))
        seen = counts.get(key, 0)
        if seen < per_policy:
            pool.append(cand)
            counts[key] = seen + 1
    return pool


def _seg_vol_ratio(seg_ann_vol: float, ref_ann_vol: float | None) -> float:
    if ref_ann_vol is None or not np.isfinite(ref_ann_vol) or ref_ann_vol <= 1e-9:
        return 1.0
    if not np.isfinite(seg_ann_vol) or seg_ann_vol <= 1e-9:
        return 1.0
    return float(seg_ann_vol / ref_ann_vol)


def _effective_min_trades(
    summary: ExecutionMetricsSummary,
    cfg: ExecutionConfig,
    *,
    vol_ratio: float = 1.0,
) -> int:
    """Resolve minimum trade floor for a segment, scaling by ``min_trades_per_day`` (and vol) when set."""
    floor = cfg.min_trades_per_segment
    if cfg.min_trades_per_day is not None and summary.n_days >= _MIN_DAILY_OBS:
        eff_rate = cfg.min_trades_per_day
        if cfg.vol_adaptive_trade_floor and np.isfinite(vol_ratio) and vol_ratio > 0.0:
            eff_rate = eff_rate * float(np.clip(vol_ratio, 0.5, 1.5))
        floor = max(floor, int(round(eff_rate * summary.n_days)))
    return floor


def _trade_floor_penalty(
    summary: ExecutionMetricsSummary,
    cfg: ExecutionConfig,
    *,
    vol_ratio: float = 1.0,
) -> float:
    """Hard -2.0 penalty below ``min_trades_per_segment``; smooth proportional penalty below
    the ``min_trades_per_day`` density target so low-drag candidates near the target are not cliff-dropped."""
    n_trades = summary.n_trades
    if n_trades < cfg.min_trades_per_segment:
        return 2.0
    floor = _effective_min_trades(summary, cfg, vol_ratio=vol_ratio)
    if floor <= 0 or n_trades >= floor:
        return 0.0
    return cfg.trade_density_penalty_weight * (float(floor) - float(n_trades)) / float(floor)


def _side_parity_penalty(summary: ExecutionMetricsSummary, cfg: ExecutionConfig) -> float:
    """Penalize strategies whose weaker directional book (Long or Short) loses money net of costs."""
    if cfg.side_parity_penalty <= 0.0:
        return 0.0
    worst_side = min(summary.long_net_sharpe, summary.short_net_sharpe)
    if worst_side >= 0.0:
        return 0.0
    return float(cfg.side_parity_penalty * min(2.0, -worst_side))


def _is_eligible_baseline(
    cand: PolicyCandidateResult,
    cfg: ExecutionConfig,
    *,
    ref_ann_vol: float | None = None,
) -> bool:
    """Return True only if a candidate satisfies Val trade-count and side-balance floors."""
    vr = _seg_vol_ratio(cand.val_metrics.ann_vol, ref_ann_vol)
    if cand.val_n_trades < _effective_min_trades(cand.val_metrics, cfg, vol_ratio=vr):
        return False
    if (
        cfg.min_side_trade_ratio > 0.0
        and cand.val_metrics.side_balance_ratio < cfg.min_side_trade_ratio
    ):
        return False
    return True


def _selection_sharpe(summary: ExecutionMetricsSummary, cfg: ExecutionConfig) -> float:
    """Return the active selection Sharpe metric configured in ``ExecutionConfig``."""
    if cfg.selection_metric == "bar_sharpe":
        return summary.net_sharpe
    if cfg.selection_metric == "daily_sharpe":
        return summary.daily_net_sharpe if summary.daily_net_sharpe is not None else summary.net_sharpe
    if summary.sharpe_lcb is not None:
        return summary.sharpe_lcb
    if summary.daily_net_sharpe is not None:
        return summary.daily_net_sharpe
    return summary.net_sharpe


def _selection_drag(summary: ExecutionMetricsSummary, cfg: ExecutionConfig) -> float:
    """Gross-minus-net Sharpe drag on the same frequency as ``selection_metric``."""
    if (
        cfg.selection_metric != "bar_sharpe"
        and summary.daily_gross_sharpe is not None
        and summary.daily_net_sharpe is not None
    ):
        return summary.daily_gross_sharpe - summary.daily_net_sharpe
    return summary.gross_sharpe - summary.net_sharpe


def _drag_penalty(drag: float, max_drag: float | None) -> float:
    """Progressive friction-drag penalty: linear up to 1.5x ``max_drag``, steep (3x slope) beyond
    so severe high-turnover churn (e.g., drag > 1.5x budget) cannot win over cleaner policies."""
    if max_drag is None or drag <= max_drag:
        return 0.0
    excess = drag - max_drag
    severe_excess = max(0.0, drag - 1.5 * max_drag)
    return excess + 2.0 * severe_excess


def _val_selection_score(
    cand: PolicyCandidateResult,
    cfg: ExecutionConfig,
    *,
    ref_ann_vol: float | None = None,
) -> float:
    """Stability-aware selection score across Cal segments and Val.

    Combines Val score with worst-case score across all Cal+Val slices (using
    ``cfg.selection_metric``, defaulting to Daily Compounded Net Sharpe LCB) and
    penalizes excessive Val drawdown, insufficient trade counts, side imbalance,
    per-side PnL parity failure, and friction drag.
    """
    val_score = _selection_sharpe(cand.val_metrics, cfg)
    seg_scores = [_selection_sharpe(m, cfg) for m in cand.cal_metrics.values()] + [val_score]
    worst_score = min(seg_scores)
    mdd_pen = cfg.mdd_penalty_weight * max(0.0, cand.val_mdd - cfg.max_mdd_penalty_threshold)
    vr = _seg_vol_ratio(cand.val_metrics.ann_vol, ref_ann_vol)
    trade_pen = _trade_floor_penalty(cand.val_metrics, cfg, vol_ratio=vr)
    side_pen = (
        1.5
        if cfg.min_side_trade_ratio > 0.0
        and cand.val_metrics.side_balance_ratio < cfg.min_side_trade_ratio
        else 0.0
    )
    parity_pen = _side_parity_penalty(cand.val_metrics, cfg)
    drag_pen = _drag_penalty(_selection_drag(cand.val_metrics, cfg), cfg.max_sharpe_drag)
    return 0.5 * val_score + 0.5 * worst_score - mdd_pen - trade_pen - side_pen - parity_pen - drag_pen


def evaluate_weights_summary(
    *,
    weights: NDArray[np.float64],
    ctx: ExecutionContext,
    execution_price: str,
    lcb_z: float = 0.5,
) -> ExecutionMetricsSummary:
    """Pure-numpy friction-aware summary aligned with one-way FrictionCostModel & Tier 2."""
    if execution_price == "next_open":
        market = ctx.open_px[2:] / ctx.open_px[1:-1] - 1.0
        pos = weights[:-2]
        eval_ts = ctx.timestamps[:-2]
    else:
        market = ctx.close_px[1:] / ctx.close_px[:-1] - 1.0
        pos = weights[:-1]
        eval_ts = ctx.timestamps[:-1]

    periods = _periods_per_year(ctx.timestamps)
    prev = np.concatenate(([0.0], pos[:-1]))
    turnover = 0.5 * np.abs(pos - prev)
    one_way_cost = ctx.cost_bps / 1e4
    gross = pos * market
    net = gross - 2.0 * turnover * one_way_cost

    # Exact directional PnL decomposition (net_long + net_short == net on every bar)
    pos_long = np.maximum(pos, 0.0)
    prev_long = np.maximum(prev, 0.0)
    to_long = 0.5 * np.abs(pos_long - prev_long)
    net_long = pos_long * market - 2.0 * to_long * one_way_cost

    pos_short = np.maximum(-pos, 0.0)
    prev_short = np.maximum(-prev, 0.0)
    to_short = 0.5 * np.abs(pos_short - prev_short)
    net_short = (-pos_short) * market - 2.0 * to_short * one_way_cost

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

    # Trade-level net win rate (realized net PnL per directional trade segment)
    n_wins = 0
    n_counted = 0
    in_trade = False
    trade_pnl = 0.0
    cur_sign = 0.0
    for i in range(len(pos_sign)):
        s_i = float(pos_sign[i])
        if in_trade:
            if s_i == cur_sign:
                trade_pnl += float(net[i])
            else:
                if s_i == 0.0:
                    trade_pnl += float(net[i])  # include exit friction on flat bar
                n_counted += 1
                if trade_pnl > 0.0:
                    n_wins += 1
                if s_i != 0.0:
                    cur_sign = s_i
                    trade_pnl = float(net[i])
                else:
                    in_trade = False
                    cur_sign = 0.0
                    trade_pnl = 0.0
        elif s_i != 0.0:
            in_trade = True
            cur_sign = s_i
            trade_pnl = float(net[i])
    if in_trade:
        n_counted += 1
        if trade_pnl > 0.0:
            n_wins += 1
    win_rate = float(n_wins / n_counted) if n_counted > 0 else 0.0

    gross_ret_pct = float(np.sum(gross) * 100.0)
    net_ret_pct = float(np.sum(net) * 100.0)
    long_net_ret_pct = float(np.sum(net_long) * 100.0)
    short_net_ret_pct = float(np.sum(net_short) * 100.0)

    if len(market) >= 2:
        mkt_sd = float(np.std(market, ddof=1))
        ann_vol = float(mkt_sd * np.sqrt(periods)) if np.isfinite(mkt_sd) else 0.0
    else:
        ann_vol = 0.0

    daily_gross = _daily_compounded_returns(gross, eval_ts)
    daily_net = _daily_compounded_returns(net, eval_ts)
    n_days = int(len(daily_net))
    if n_days >= _MIN_DAILY_OBS:
        daily_gross_sharpe = _annualized_sharpe(daily_gross, _TRADING_DAYS_PER_YEAR)
        daily_net_sharpe, sharpe_lcb, dsr = _sharpe_uncertainty_stats(
            daily_net, _TRADING_DAYS_PER_YEAR, n_trades=entries, lcb_z=lcb_z
        )
        long_net_sharpe = _annualized_sharpe(
            _daily_compounded_returns(net_long, eval_ts), _TRADING_DAYS_PER_YEAR
        )
        short_net_sharpe = _annualized_sharpe(
            _daily_compounded_returns(net_short, eval_ts), _TRADING_DAYS_PER_YEAR
        )
    else:
        daily_gross_sharpe = gross_sharpe
        daily_net_sharpe, sharpe_lcb, dsr = _sharpe_uncertainty_stats(
            net, periods, n_trades=entries, lcb_z=lcb_z
        )
        long_net_sharpe = _annualized_sharpe(net_long, periods)
        short_net_sharpe = _annualized_sharpe(net_short, periods)

    return ExecutionMetricsSummary(
        gross_sharpe=gross_sharpe,
        net_sharpe=net_sharpe,
        daily_gross_sharpe=daily_gross_sharpe,
        daily_net_sharpe=daily_net_sharpe,
        sharpe_lcb=sharpe_lcb,
        deflated_sharpe_ratio=dsr,
        n_days=n_days,
        gross_return_pct=gross_ret_pct,
        net_return_pct=net_ret_pct,
        cost_drag_pct=gross_ret_pct - net_ret_pct,
        max_drawdown=mdd,
        mean_turnover=float(np.mean(turnover)) if len(turnover) else 0.0,
        n_trades=entries,
        win_rate=win_rate,
        avg_hold_bars=avg_hold,
        active_ratio=float(np.mean(active)) if len(active) else 0.0,
        long_trades=long_entries,
        short_trades=short_entries,
        side_balance_ratio=side_balance_ratio,
        long_net_return_pct=long_net_ret_pct,
        short_net_return_pct=short_net_ret_pct,
        long_net_sharpe=long_net_sharpe,
        short_net_sharpe=short_net_sharpe,
        ann_vol=ann_vol,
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
        cal_raw_edges = np.concatenate([edge_est.transform(c.proba) for _, c, _ in cal_contexts])
        finite_raw_edges = cal_raw_edges[np.isfinite(cal_raw_edges)]
        if finite_raw_edges.size > 0:
            cal_static_bias = (
                float(np.median(finite_raw_edges))
                if self.cfg.edge_center_method == "median"
                else float(np.mean(finite_raw_edges))
            )
        else:
            cal_static_bias = 0.0

        # Reference realized volatility from calibration segments only (zero Val/OOS leakage)
        cal_vols: list[float] = []
        for _, c, _ in cal_contexts:
            mkt = (
                c.open_px[2:] / c.open_px[1:-1] - 1.0
                if self.cfg.execution_price == "next_open"
                else c.close_px[1:] / c.close_px[:-1] - 1.0
            )
            if len(mkt) >= 2:
                sd = float(np.std(mkt, ddof=1))
                if np.isfinite(sd) and sd > 1e-12:
                    cal_vols.append(float(sd * np.sqrt(_periods_per_year(c.timestamps))))
        ref_ann_vol: float | None = float(np.mean(cal_vols)) if cal_vols else None

        cal_warmups: list[ExecutionContext | None] = (
            [None, *(cal_contexts[i - 1][1] for i in range(1, len(cal_contexts)))]
            if self.cfg.causal_warmup
            else [None] * len(cal_contexts)
        )
        val_warmup: ExecutionContext | None = (
            cal_contexts[-1][1] if self.cfg.causal_warmup else None
        )

        if self.cfg.auto_debias:
            debias_options: list[tuple[float, int]] = [(0.0, 0)]
            if abs(cal_static_bias) >= 1e-6:
                debias_options.append((cal_static_bias, 0))
            if self.cfg.edge_center_window >= 2:
                debias_options.append((0.0, self.cfg.edge_center_window))
        elif self.cfg.edge_cal_center:
            debias_options = [(cal_static_bias, self.cfg.edge_center_window)]
        else:
            debias_options = [(0.0, self.cfg.edge_center_window)]

        periods = _periods_per_year(val_ctx.timestamps)
        if self.cfg.module == "nsga2":
            return self._select_nsga2(
                edge_est=edge_est,
                finite_raw_edges=finite_raw_edges,
                cal_contexts=cal_contexts,
                cal_warmups=cal_warmups,
                val_name=val_name,
                val_ctx=val_ctx,
                val_warmup=val_warmup,
                debias_options=debias_options,
                periods=periods,
                ref_ann_vol=ref_ann_vol,
            )

        ml_active = self.cfg.meta_label_enabled or self.cfg.module == "boosted_tree_kelly"
        use_prune_quantiles = ml_active and self.cfg.meta_label_prune_quantiles is not None
        raw_meta_thresholds = (
            list(dict.fromkeys(float(t) for t in self.cfg.meta_label_threshold_grid))
            if ml_active and not use_prune_quantiles
            else [0.0]
        )
        # Ensure primary policy (0.0) runs first so event-based meta-labeling reuses its Cal plans
        if 0.0 in raw_meta_thresholds:
            static_meta_thresholds = [0.0] + [t for t in raw_meta_thresholds if t > 0.0]
        else:
            static_meta_thresholds = raw_meta_thresholds
        has_meta_candidates = ml_active and (
            any(float(q) > 0.0 for q in (self.cfg.meta_label_prune_quantiles or ()))
            if use_prune_quantiles
            else any(t > 0.0 for t in static_meta_thresholds)
        )

        results: list[PolicyCandidateResult] = []
        engines_by_id: dict[int, ComposedOrderEngine] = {}

        for edge_bias_bps, center_window in debias_options:
            cal_upstream = (
                self._collect_cal_upstream(
                    edge_est=edge_est,
                    edge_bias_bps=edge_bias_bps,
                    edge_center_window=center_window,
                    periods=periods,
                    cal_contexts=cal_contexts,
                    cal_warmups=cal_warmups,
                )
                if (ml_active or (self.cfg.auto_scale_grid and center_window >= 2))
                else None
            )
            if self.cfg.auto_scale_grid:
                if center_window >= 2 and cal_upstream is not None:
                    centered_all = np.concatenate([edges for _, edges, _, _, _, _ in cal_upstream])
                    cal_abs_edges: NDArray[np.float64] | None = np.abs(
                        centered_all[np.isfinite(centered_all)]
                    )
                elif finite_raw_edges.size > 0:
                    cal_abs_edges = np.abs(finite_raw_edges - edge_bias_bps)
                else:
                    cal_abs_edges = np.empty(0, dtype=np.float64)
            else:
                cal_abs_edges = None

            candidate_specs = self._build_candidates(
                cal_abs_edges=cal_abs_edges,
                cost_bps=float(val_ctx.cost_bps),
            )
            if not candidate_specs:
                raise ExecutionError("No execution policy candidates generated from config")

            bar_meta_stage: MetaLabelGateStage | BoostedTreeKellyStage | None = None
            bar_meta_per_cal: list[MetaLabelGateStage | BoostedTreeKellyStage] | None = None
            bar_meta_allowed = True
            if (
                ml_active
                and self.cfg.meta_label_target == "bar_horizon"
                and cal_upstream is not None
            ):
                bar_meta_stage = self._make_meta_stage(periods=periods).fit_from_segments(
                    cal_upstream
                )
                if len(cal_upstream) >= 2:
                    meta_causal = self._make_meta_stage(periods=periods).fit_from_segments(
                        cal_upstream[:1]
                    )
                    oos_auc = meta_causal.evaluate_segments_auc(cal_upstream[1:])
                    if (
                        self.cfg.meta_label_min_oos_auc > 0.0
                        and oos_auc < self.cfg.meta_label_min_oos_auc
                    ):
                        bar_meta_allowed = False
                    else:
                        bar_meta_per_cal = []
                        for seg_i in range(len(cal_upstream)):
                            if seg_i == 0:
                                m_oof = self._make_meta_stage(periods=periods).fit_from_segments(
                                    cal_upstream[1:]
                                )
                            else:
                                m_oof = self._make_meta_stage(periods=periods).fit_from_segments(
                                    cal_upstream[:seg_i]
                                )
                            bar_meta_per_cal.append(m_oof)

            for policy, delta in candidate_specs:
                event_meta_stage: MetaLabelGateStage | BoostedTreeKellyStage | None = None
                event_meta_per_cal: list[MetaLabelGateStage | BoostedTreeKellyStage] | None = None
                event_meta_allowed = True
                primary_cal_weights: list[NDArray[np.float64]] | None = None
                if (
                    ml_active
                    and self.cfg.meta_label_target == "trade_event"
                    and cal_upstream is not None
                    and has_meta_candidates
                ):
                    primary_engine = self._compose(
                        edge_est,
                        policy,
                        delta,
                        periods,
                        edge_bias_bps=edge_bias_bps,
                        edge_center_window=center_window,
                        meta_label_stage=None,
                    )
                    primary_cal_weights = [
                        primary_engine.generate_batch(
                            seg_ctx, warmup_ctx=cal_warmups[seg_i]
                        ).target_weights
                        for seg_i, (_, seg_ctx, _) in enumerate(cal_contexts)
                    ]
                    event_inputs = [
                        (seg_ctx, w, edges, stds, confs, vols, past_rets)
                        for (seg_ctx, edges, stds, confs, vols, past_rets), w in zip(
                            cal_upstream, primary_cal_weights, strict=True
                        )
                    ]
                    event_meta_stage = self._make_meta_stage(
                        periods=periods
                    ).fit_from_trade_events(event_inputs)
                    if len(event_inputs) >= 2:
                        meta_causal = self._make_meta_stage(
                            periods=periods
                        ).fit_from_trade_events(event_inputs[:1])
                        oos_auc = meta_causal.evaluate_trade_events_auc(event_inputs[1:])
                        if (
                            self.cfg.meta_label_min_oos_auc > 0.0
                            and oos_auc < self.cfg.meta_label_min_oos_auc
                        ):
                            event_meta_allowed = False
                        else:
                            event_meta_per_cal = []
                            for seg_i in range(len(event_inputs)):
                                if seg_i == 0:
                                    m_oof = self._make_meta_stage(
                                        periods=periods
                                    ).fit_from_trade_events(event_inputs[1:])
                                else:
                                    m_oof = self._make_meta_stage(
                                        periods=periods
                                    ).fit_from_trade_events(event_inputs[:seg_i])
                                event_meta_per_cal.append(m_oof)

                active_base_meta = (
                    event_meta_stage
                    if self.cfg.meta_label_target == "trade_event"
                    else bar_meta_stage
                )
                active_per_cal_meta = (
                    event_meta_per_cal
                    if self.cfg.meta_label_target == "trade_event"
                    else bar_meta_per_cal
                )
                meta_allowed = (
                    event_meta_allowed
                    if self.cfg.meta_label_target == "trade_event"
                    else bar_meta_allowed
                )
                if not meta_allowed:
                    meta_entries: list[tuple[float, float | None]] = [(0.0, None)]
                elif use_prune_quantiles and active_base_meta is not None:
                    prune_qs = list(self.cfg.meta_label_prune_quantiles or (0.0,))
                    resolved = active_base_meta.resolve_prune_thresholds(prune_qs)
                    # Track matching quantile per resolved threshold for consistent OOF Cal scoring
                    q_by_thr: dict[float, float | None] = {0.0: 0.0}
                    for rq in prune_qs:
                        rt = active_base_meta.resolve_prune_thresholds([rq])[-1]
                        q_by_thr.setdefault(rt, float(rq))
                    meta_entries = [(thr, q_by_thr.get(thr)) for thr in resolved]
                else:
                    meta_entries = [(thr, None) for thr in static_meta_thresholds]

                for meta_thr, meta_q in meta_entries:
                    meta_stage = (
                        active_base_meta.clone_with_threshold(meta_thr)
                        if active_base_meta is not None and meta_thr > 0.0
                        else None
                    )
                    engine = self._compose(
                        edge_est,
                        policy,
                        delta,
                        periods,
                        edge_bias_bps=edge_bias_bps,
                        edge_center_window=center_window,
                        meta_label_stage=meta_stage,
                    )
                    cal_metrics: dict[str, ExecutionMetricsSummary] = {}
                    cal_sharpes: list[float] = []
                    cal_mdds: list[float] = []
                    cal_drags: list[float] = []
                    cal_hard_trade_pens: list[float] = []
                    cal_soft_trade_pens: list[float] = []
                    cal_parity_pens: list[float] = []
                    min_cal_side_ratio = 1.0
                    for seg_i, (seg_name, seg_ctx, _) in enumerate(cal_contexts):
                        if meta_thr == 0.0 and primary_cal_weights is not None:
                            seg_weights = primary_cal_weights[seg_i]
                        elif meta_thr > 0.0 and active_per_cal_meta is not None:
                            oof_base = active_per_cal_meta[seg_i]
                            oof_thr = (
                                oof_base.resolve_prune_thresholds([meta_q])[-1]
                                if (use_prune_quantiles and meta_q is not None and meta_q > 0.0)
                                else meta_thr
                            )
                            oof_stage = (
                                oof_base.clone_with_threshold(oof_thr) if oof_thr > 0.0 else None
                            )
                            cal_engine = self._compose(
                                edge_est,
                                policy,
                                delta,
                                periods,
                                edge_bias_bps=edge_bias_bps,
                                edge_center_window=center_window,
                                meta_label_stage=oof_stage,
                            )
                            seg_weights = cal_engine.generate_batch(
                                seg_ctx, warmup_ctx=cal_warmups[seg_i]
                            ).target_weights
                        else:
                            seg_weights = engine.generate_batch(
                                seg_ctx, warmup_ctx=cal_warmups[seg_i]
                            ).target_weights
                        summary = evaluate_weights_summary(
                            weights=seg_weights,
                            ctx=seg_ctx,
                            execution_price=self.cfg.execution_price,
                            lcb_z=self.cfg.selection_lcb_z,
                        )
                        cal_metrics[seg_name] = summary
                        cal_sharpes.append(_selection_sharpe(summary, self.cfg))
                        cal_mdds.append(summary.max_drawdown)
                        cal_drags.append(_selection_drag(summary, self.cfg))
                        seg_vr = _seg_vol_ratio(summary.ann_vol, ref_ann_vol)
                        t_pen = _trade_floor_penalty(summary, self.cfg, vol_ratio=seg_vr)
                        if summary.n_trades < self.cfg.min_trades_per_segment:
                            cal_hard_trade_pens.append(t_pen)
                        else:
                            cal_hard_trade_pens.append(0.0)
                            cal_soft_trade_pens.append(t_pen)
                        cal_parity_pens.append(_side_parity_penalty(summary, self.cfg))
                        min_cal_side_ratio = min(min_cal_side_ratio, summary.side_balance_ratio)

                    mean_cal_sharpe = float(np.mean(cal_sharpes))
                    worst_cal_sharpe = float(np.min(cal_sharpes))
                    cal_base = 0.5 * mean_cal_sharpe + 0.5 * worst_cal_sharpe
                    worst_cal_mdd = float(np.max(cal_mdds))
                    worst_cal_drag = float(np.max(cal_drags))
                    mdd_pen = self.cfg.mdd_penalty_weight * max(
                        0.0, worst_cal_mdd - self.cfg.max_mdd_penalty_threshold
                    )
                    max_hard_pen = float(np.max(cal_hard_trade_pens))
                    if max_hard_pen > 0.0:
                        trade_pen = max_hard_pen
                    elif cal_soft_trade_pens:
                        trade_pen = (
                            float(np.mean(cal_soft_trade_pens))
                            if self.cfg.vol_adaptive_trade_floor
                            else float(np.max(cal_soft_trade_pens))
                        )
                    else:
                        trade_pen = 0.0
                    cal_side_pen = (
                        1.5
                        if self.cfg.min_side_trade_ratio > 0.0
                        and min_cal_side_ratio < self.cfg.min_side_trade_ratio
                        else 0.0
                    )
                    cal_parity_pen = float(np.max(cal_parity_pens)) if cal_parity_pens else 0.0
                    cal_drag_pen = _drag_penalty(worst_cal_drag, self.cfg.max_sharpe_drag)
                    debias_comp = (
                        0.15
                        if center_window >= 2
                        else (0.05 if abs(edge_bias_bps) > 1e-9 else 0.0)
                    )
                    cand_complexity = (
                        policy.complexity + debias_comp + (0.25 if meta_thr > 0.0 else 0.0)
                    )
                    cal_score = (
                        cal_base
                        - mdd_pen
                        - trade_pen
                        - cal_side_pen
                        - cal_parity_pen
                        - cal_drag_pen
                        - self.cfg.complexity_penalty * cand_complexity
                    )

                    val_plan = engine.generate_batch(val_ctx, warmup_ctx=val_warmup)
                    val_summary = evaluate_weights_summary(
                        weights=val_plan.target_weights,
                        ctx=val_ctx,
                        execution_price=self.cfg.execution_price,
                        lcb_z=self.cfg.selection_lcb_z,
                    )
                    cand_result = PolicyCandidateResult(
                        policy_name=policy.name,
                        policy_params=policy.params_dict(),
                        rebalance_delta=delta,
                        edge_bias_bps=edge_bias_bps,
                        edge_center_window=center_window,
                        meta_label_threshold=meta_thr,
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
        top_k = _select_top_per_policy(by_cal, per_policy=3)
        best_val = max(
            top_k, key=lambda r: _val_selection_score(r, self.cfg, ref_ann_vol=ref_ann_vol)
        )

        # Earn Its Place: simplest eligible baseline (lowest complexity) vs best_val
        baseline = min(
            results,
            key=lambda r: (
                self._candidate_complexity(r),
                not _is_eligible_baseline(r, self.cfg, ref_ann_vol=ref_ann_vol),
                -r.cal_score,
            ),
        )
        hurdle_applied = False
        chosen = best_val
        if (
            _is_eligible_baseline(baseline, self.cfg, ref_ann_vol=ref_ann_vol)
            and self._candidate_complexity(best_val) > self._candidate_complexity(baseline)
        ):
            base_metric = _selection_sharpe(baseline.val_metrics, self.cfg)
            best_metric = _selection_sharpe(best_val.val_metrics, self.cfg)
            required = base_metric * (1.0 + self.cfg.hurdle_ratio)
            if base_metric > 0 and best_metric < required:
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
            vol_lock_on_entry=self.cfg.vol_lock_on_entry,
            periods_per_year=periods,
            min_confidence=self.cfg.min_confidence,
            execution_price=self.cfg.execution_price,
            session_flat_time=self.session_flat_time,
            session_bar_minutes=self.cfg.session_bar_minutes,
            session_scaling=self.cfg.session_scaling,
            edge_center_window=chosen.edge_center_window,
            edge_center_method=self.cfg.edge_center_method,
            edge_center_min_warmup=self.cfg.edge_center_min_warmup,
            edge_bias_bps=chosen.edge_bias_bps,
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

    def _build_candidates(
        self,
        *,
        cal_abs_edges: NDArray[np.float64] | None = None,
        cost_bps: float = 2.5,
    ) -> list[tuple[BaseOrderPolicy, float]]:
        specs: list[tuple[BaseOrderPolicy, float]] = []
        cfg = self.cfg
        use_auto = cal_abs_edges is not None and cal_abs_edges.size >= 10
        if use_auto:
            c_unit = max(float(cost_bps), 0.5)
            c_rt = 2.0 * c_unit
            q70, q85, q90, q95, q97, q98 = np.quantile(
                cal_abs_edges, [0.70, 0.85, 0.90, 0.95, 0.97, 0.98]
            )
            deadzone_mults = sorted(
                {
                    round(max(2.5, float(q) / c_unit), 2)
                    for q in (
                        max(1.25 * c_rt, float(q70)),
                        max(1.5 * c_rt, float(q85)),
                        max(1.75 * c_rt, float(q90)),
                        max(2.0 * c_rt, float(q95)),
                        max(2.25 * c_rt, float(q97)),
                        max(2.5 * c_rt, float(q98)),
                    )
                }
            )
            exit_mults = sorted({*(float(x) for x in cfg.exit_multiplier_grid), -0.5, 0.0})
            vol_scales = sorted(
                {
                    round(max(c_rt, float(q70)), 2),
                    round(max(1.5 * c_rt, float(q90)), 2),
                    round(max(2.0 * c_rt, float(q97)), 2),
                }
            )
            deadzone_bps = sorted({round(c_rt, 2), round(1.5 * c_rt, 2)})
        else:
            deadzone_mults = list(cfg.cost_multiplier_grid)
            exit_mults = list(cfg.exit_multiplier_grid)
            vol_scales = [max(5.0, mult * 6.0) for mult in cfg.cost_multiplier_grid]
            deadzone_bps = list(cfg.deadzone_bps_grid)

        if "risk_adjusted_ev" in cfg.candidates:
            deltas = sorted({0.0, float(cfg.rebalance_delta_grid[0])})
            for z_enter, z_exit in itertools.product(cfg.ev_z_enter_grid, cfg.ev_z_exit_grid):
                if z_exit < z_enter:
                    for delta in deltas:
                        specs.append(
                            (RiskAdjustedEVPolicy(z_enter=z_enter, z_exit=z_exit), delta)
                        )
        if "cost_aware_deadzone" in cfg.candidates:
            for mult, exit_m in itertools.product(deadzone_mults, exit_mults):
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
            for scale_bps, delta, dz in itertools.product(
                vol_scales, cfg.rebalance_delta_grid, deadzone_bps
            ):
                specs.append(
                    (
                        ContinuousConvictionPolicy(edge_scale_bps=scale_bps, deadzone_bps=dz),
                        delta,
                    )
                )
        return specs

    def _select_nsga2(
        self,
        *,
        edge_est: ExpectedReturnEdge,
        finite_raw_edges: NDArray[np.float64],
        cal_contexts: Sequence[tuple[str, ExecutionContext, NDArray[np.int64]]],
        cal_warmups: Sequence[ExecutionContext | None],
        val_name: str,
        val_ctx: ExecutionContext,
        val_warmup: ExecutionContext | None,
        debias_options: Sequence[tuple[float, int]],
        periods: float,
        ref_ann_vol: float | None,
    ) -> PolicySelectionResult:
        """Module 3: Multi-objective NSGA-II evolution on Cal + Pareto selection & hurdle on Val."""
        cal_abs_edges: NDArray[np.float64] | None = (
            np.abs(finite_raw_edges) if finite_raw_edges.size >= 10 else None
        )
        optimizer = NSGA2PolicyOptimizer(self.cfg)

        def _evaluate_cal(
            policy: BaseOrderPolicy,
            delta: float,
            edge_bias_bps: float,
            center_window: int,
        ) -> tuple[
            tuple[float, float, float, float],
            float,
            float,
            dict[str, ExecutionMetricsSummary],
        ]:
            engine = self._compose(
                edge_est,
                policy,
                delta,
                periods,
                edge_bias_bps=edge_bias_bps,
                edge_center_window=center_window,
                meta_label_stage=None,
            )
            cal_metrics: dict[str, ExecutionMetricsSummary] = {}
            cal_sharpes: list[float] = []
            cal_wrs: list[float] = []
            cal_rets: list[float] = []
            cal_mdds: list[float] = []
            cal_drags: list[float] = []
            cal_hard_pens: list[float] = []
            cal_soft_pens: list[float] = []
            cal_parity_pens: list[float] = []
            min_side_ratio = 1.0

            for seg_i, (seg_name, seg_ctx, _) in enumerate(cal_contexts):
                seg_w = engine.generate_batch(
                    seg_ctx, warmup_ctx=cal_warmups[seg_i]
                ).target_weights
                summary = evaluate_weights_summary(
                    weights=seg_w,
                    ctx=seg_ctx,
                    execution_price=self.cfg.execution_price,
                    lcb_z=self.cfg.selection_lcb_z,
                )
                cal_metrics[seg_name] = summary
                cal_sharpes.append(_selection_sharpe(summary, self.cfg))
                cal_wrs.append(summary.win_rate)
                cal_rets.append(summary.net_return_pct)
                cal_mdds.append(summary.max_drawdown)
                cal_drags.append(_selection_drag(summary, self.cfg))
                seg_vr = _seg_vol_ratio(summary.ann_vol, ref_ann_vol)
                t_pen = _trade_floor_penalty(summary, self.cfg, vol_ratio=seg_vr)
                if summary.n_trades < self.cfg.min_trades_per_segment:
                    cal_hard_pens.append(t_pen)
                else:
                    cal_hard_pens.append(0.0)
                    cal_soft_pens.append(t_pen)
                cal_parity_pens.append(_side_parity_penalty(summary, self.cfg))
                min_side_ratio = min(min_side_ratio, summary.side_balance_ratio)

            mean_sr = float(np.mean(cal_sharpes))
            obj_sr = 0.5 * mean_sr + 0.5 * float(np.min(cal_sharpes))
            obj_wr = 0.5 * float(np.mean(cal_wrs)) + 0.5 * float(np.min(cal_wrs))
            obj_ret = 0.5 * float(np.mean(cal_rets)) + 0.5 * float(np.min(cal_rets))
            worst_mdd = float(np.max(cal_mdds))
            worst_drag = float(np.max(cal_drags))
            mdd_pen = self.cfg.mdd_penalty_weight * max(
                0.0, worst_mdd - self.cfg.max_mdd_penalty_threshold
            )
            max_hard = float(np.max(cal_hard_pens))
            if max_hard > 0.0:
                trade_pen = max_hard
            elif cal_soft_pens:
                trade_pen = (
                    float(np.mean(cal_soft_pens))
                    if self.cfg.vol_adaptive_trade_floor
                    else float(np.max(cal_soft_pens))
                )
            else:
                trade_pen = 0.0
            side_pen = (
                1.5
                if self.cfg.min_side_trade_ratio > 0.0
                and min_side_ratio < self.cfg.min_side_trade_ratio
                else 0.0
            )
            parity_pen = float(np.max(cal_parity_pens)) if cal_parity_pens else 0.0
            drag_pen = _drag_penalty(worst_drag, self.cfg.max_sharpe_drag)
            debias_comp = (
                0.15 if center_window >= 2 else (0.05 if abs(edge_bias_bps) > 1e-9 else 0.0)
            )
            comp = policy.complexity + debias_comp
            total_pen = (
                mdd_pen + trade_pen + side_pen + parity_pen + drag_pen + self.cfg.complexity_penalty * comp
            )
            cal_score = obj_sr - total_pen
            obj_risk_cost = -(worst_mdd + 0.25 * max(0.0, worst_drag) + total_pen)
            return (obj_sr, obj_wr, obj_ret, obj_risk_cost), cal_score, mean_sr, cal_metrics

        evolved_all: list[EvolvedGenome] = []
        per_family_limit = max(
            2, int(np.ceil(self.cfg.evo_pareto_val_limit / max(len(self.cfg.candidates), 1)))
        )
        for fam_i, fam_name in enumerate(self.cfg.candidates):
            fam_genomes = optimizer.optimize_family(
                policy_name=fam_name,
                debias_options=debias_options,
                cal_abs_edges=cal_abs_edges,
                cost_bps=float(val_ctx.cost_bps),
                evaluate_fn=_evaluate_cal,
                seed_offset=fam_i * 997,
            )
            evolved_all.extend(fam_genomes[:per_family_limit])

        if not evolved_all:
            raise ExecutionError("NSGA-II optimizer produced no valid policy candidates")

        pareto_pool = evolved_all[: self.cfg.evo_pareto_val_limit]
        results: list[PolicyCandidateResult] = []
        engines_by_id: dict[int, ComposedOrderEngine] = {}
        for g in pareto_pool:
            engine = self._compose(
                edge_est,
                g.policy,
                g.rebalance_delta,
                periods,
                edge_bias_bps=g.edge_bias_bps,
                edge_center_window=g.edge_center_window,
                meta_label_stage=None,
            )
            val_plan = engine.generate_batch(val_ctx, warmup_ctx=val_warmup)
            val_summary = evaluate_weights_summary(
                weights=val_plan.target_weights,
                ctx=val_ctx,
                execution_price=self.cfg.execution_price,
                lcb_z=self.cfg.selection_lcb_z,
            )
            cand = PolicyCandidateResult(
                policy_name=g.policy_name,
                policy_params=g.policy.params_dict(),
                rebalance_delta=g.rebalance_delta,
                edge_bias_bps=g.edge_bias_bps,
                edge_center_window=g.edge_center_window,
                meta_label_threshold=0.0,
                cal_score=g.cal_score,
                cal_net_sharpe=g.cal_net_sharpe,
                val_net_sharpe=val_summary.net_sharpe,
                val_net_return_pct=val_summary.net_return_pct,
                val_mdd=val_summary.max_drawdown,
                val_n_trades=val_summary.n_trades,
                cal_metrics=g.cal_metrics,
                val_metrics=val_summary,
            )
            results.append(cand)
            engines_by_id[id(cand)] = engine

        def _val_evo_score(c: PolicyCandidateResult) -> float:
            base = _val_selection_score(c, self.cfg, ref_ann_vol=ref_ann_vol)
            wr_bonus = self.cfg.evo_winrate_weight * (c.val_metrics.win_rate - 0.40)
            ret_bonus = self.cfg.evo_return_weight * float(
                np.clip(c.val_net_return_pct / 10.0, -2.0, 2.0)
            )
            return base + wr_bonus + ret_bonus

        by_cal = sorted(results, key=lambda r: r.cal_score, reverse=True)
        best_val = max(results, key=_val_evo_score)
        baseline = min(
            results,
            key=lambda r: (
                self._candidate_complexity(r),
                not _is_eligible_baseline(r, self.cfg, ref_ann_vol=ref_ann_vol),
                -r.cal_score,
            ),
        )
        hurdle_applied = False
        chosen = best_val
        if (
            _is_eligible_baseline(baseline, self.cfg, ref_ann_vol=ref_ann_vol)
            and self._candidate_complexity(best_val) > self._candidate_complexity(baseline)
        ):
            base_metric = _selection_sharpe(baseline.val_metrics, self.cfg)
            best_metric = _selection_sharpe(best_val.val_metrics, self.cfg)
            if base_metric > 0 and best_metric < base_metric * (1.0 + self.cfg.hurdle_ratio):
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
            vol_lock_on_entry=self.cfg.vol_lock_on_entry,
            periods_per_year=periods,
            min_confidence=self.cfg.min_confidence,
            execution_price=self.cfg.execution_price,
            session_flat_time=self.session_flat_time,
            session_bar_minutes=self.cfg.session_bar_minutes,
            session_scaling=self.cfg.session_scaling,
            edge_center_window=chosen.edge_center_window,
            edge_center_method=self.cfg.edge_center_method,
            edge_center_min_warmup=self.cfg.edge_center_min_warmup,
            edge_bias_bps=chosen.edge_bias_bps,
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

    def _make_meta_stage(self, *, periods: float) -> MetaLabelGateStage | BoostedTreeKellyStage:
        _ = periods
        use_vol = (
            self.cfg.pipeline_preset != "pure_proba" and self.cfg.vol_target_annual is not None
        )
        if self.cfg.module == "boosted_tree_kelly":
            return BoostedTreeKellyStage(
                threshold=0.0,
                n_trees=self.cfg.tree_kelly_n_trees,
                max_depth=self.cfg.tree_kelly_max_depth,
                learning_rate=self.cfg.tree_kelly_learning_rate,
                l2_lambda=self.cfg.tree_kelly_l2_lambda,
                min_child_samples=self.cfg.tree_kelly_min_child_samples,
                kelly_fraction=self.cfg.tree_kelly_fraction,
                min_size=self.cfg.tree_kelly_min_size,
                horizon=self.cfg.edge_horizon,
                execution_price=self.cfg.execution_price,
                min_edge_cost_mult=self.cfg.meta_label_min_edge_cost_mult,
                use_realized_vol=use_vol,
            )
        return MetaLabelGateStage(
            threshold=0.0,
            mode=self.cfg.meta_label_mode,
            scale_full_prob=self.cfg.meta_label_scale_full_prob,
            l2_alpha=self.cfg.meta_label_l2_alpha,
            horizon=self.cfg.edge_horizon,
            execution_price=self.cfg.execution_price,
            min_edge_cost_mult=self.cfg.meta_label_min_edge_cost_mult,
            use_realized_vol=use_vol,
            use_exhaustion_features=self.cfg.meta_label_use_exhaustion_features,
        )

    def _collect_cal_upstream(
        self,
        *,
        edge_est: ExpectedReturnEdge,
        edge_bias_bps: float,
        edge_center_window: int,
        periods: float,
        cal_contexts: Sequence[tuple[str, ExecutionContext, NDArray[np.int64]]],
        cal_warmups: Sequence[ExecutionContext | None] | None = None,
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
        """Collect causal upstream signals per Cal segment (strictly no cross-embargo return jumps)."""
        use_vol = (
            self.cfg.pipeline_preset != "pure_proba" and self.cfg.vol_target_annual is not None
        )
        cal_upstream = []
        for seg_i, (_, seg_ctx, _) in enumerate(cal_contexts):
            n = len(seg_ctx.close_px)
            edges = np.empty(n, dtype=np.float64)
            stds = np.empty(n, dtype=np.float64)
            confs = entropy_confidence(seg_ctx.proba).astype(np.float64)
            vols = np.zeros(n, dtype=np.float64)
            past_rets = np.zeros(n, dtype=np.float64)
            wu_ctx = cal_warmups[seg_i] if cal_warmups is not None else None
            if edge_center_window < 2 and not use_vol:
                edges[:] = edge_est.transform(seg_ctx.proba) - edge_bias_bps
                stds[:] = edge_est.transform_std(seg_ctx.proba)
            else:
                raw_e = edge_est.transform(seg_ctx.proba)
                stds[:] = edge_est.transform_std(seg_ctx.proba)
                center = (
                    EdgeCenterStage(
                        edge_bias_bps=edge_bias_bps,
                        cal_center=False,
                        window=edge_center_window,
                        center_method=self.cfg.edge_center_method,
                        min_warmup=self.cfg.edge_center_min_warmup,
                    )
                    if (edge_center_window >= 2 or edge_bias_bps != 0.0)
                    else None
                )
                vol_ov = (
                    VolatilityTargetOverlay(
                        vol_target_annual=self.cfg.vol_target_annual,
                        lookback=self.cfg.vol_lookback,
                        periods_per_year=periods,
                        lock_on_entry=self.cfg.vol_lock_on_entry,
                    )
                    if use_vol
                    else None
                )
                if wu_ctx is not None and len(wu_ctx.close_px) > 0:
                    if n > 0 and not np.isnat(seg_ctx.timestamps[0]):
                        wu_ts = np.asarray(wu_ctx.timestamps)
                        valid_wu = wu_ts[~np.isnat(wu_ts)]
                        if valid_wu.size > 0 and valid_wu[-1] >= seg_ctx.timestamps[0]:
                            raise DataLeakageError(
                                "warmup_ctx must strictly precede target context chronologically (RULE-1)"
                            )
                    max_k = max(
                        edge_center_window if edge_center_window >= 2 else 0,
                        (self.cfg.vol_lookback + 1) if use_vol else 0,
                    )
                    if max_k > 0:
                        start = max(0, len(wu_ctx.close_px) - max_k)
                        wu_raw_e = edge_est.transform(wu_ctx.proba[start:])
                        for wt in range(len(wu_raw_e)):
                            if center is not None:
                                st_w = ExecutionState(
                                    bar=BarInput(
                                        proba=wu_ctx.proba[start + wt],
                                        score=float(wu_ctx.scores[start + wt]),
                                        close=float(wu_ctx.close_px[start + wt]),
                                        cost_bps=wu_ctx.cost_bps,
                                        timestamp=wu_ctx.timestamps[start + wt],
                                    ),
                                    signals={
                                        "edge_bps": float(wu_raw_e[wt]),
                                        "raw_edge_bps": float(wu_raw_e[wt]),
                                    },
                                )
                                center.step(st_w)
                            if vol_ov is not None:
                                vol_ov.step(
                                    weight=0.0,
                                    prev_weight=0.0,
                                    close_t=float(wu_ctx.close_px[start + wt]),
                                    confidence_t=1.0,
                                )
                        if vol_ov is not None:
                            vol_ov.reset_position_state()
                for t in range(n):
                    e_t = float(raw_e[t])
                    if center is not None:
                        st = ExecutionState(
                            bar=BarInput(
                                proba=seg_ctx.proba[t],
                                score=float(seg_ctx.scores[t]),
                                close=float(seg_ctx.close_px[t]),
                                cost_bps=seg_ctx.cost_bps,
                                timestamp=seg_ctx.timestamps[t],
                            ),
                            signals={"edge_bps": e_t, "raw_edge_bps": e_t},
                        )
                        center.step(st)
                        e_t = st.signals["edge_bps"]
                    edges[t] = e_t
                    if vol_ov is not None:
                        vol_ov.step(
                            weight=0.0,
                            prev_weight=0.0,
                            close_t=float(seg_ctx.close_px[t]),
                            confidence_t=float(confs[t]),
                        )
                        vols[t] = vol_ov.last_ann_vol
                        past_rets[t] = vol_ov.last_past_ret_z
            cal_upstream.append((seg_ctx, edges, stds, confs, vols, past_rets))
        return cal_upstream

    def _compose(
        self,
        edge_est: ExpectedReturnEdge,
        policy: BaseOrderPolicy,
        delta: float,
        periods: float,
        *,
        edge_bias_bps: float = 0.0,
        edge_center_window: int | None = None,
        meta_label_stage: MetaLabelGateStage | BoostedTreeKellyStage | None = None,
    ) -> ComposedOrderEngine:
        overlays: list[BaseRiskOverlay] = []
        if self.cfg.pipeline_preset != "pure_proba" and self.cfg.vol_target_annual is not None:
            overlays.append(
                VolatilityTargetOverlay(
                    vol_target_annual=self.cfg.vol_target_annual,
                    lookback=self.cfg.vol_lookback,
                    periods_per_year=periods,
                    lock_on_entry=self.cfg.vol_lock_on_entry,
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
            edge_center_window=(
                self.cfg.edge_center_window if edge_center_window is None else edge_center_window
            ),
            edge_center_method=self.cfg.edge_center_method,
            edge_center_min_warmup=self.cfg.edge_center_min_warmup,
            edge_bias_bps=edge_bias_bps,
            pipeline_preset=self.cfg.pipeline_preset,
            meta_label_stage=meta_label_stage,
        )

    @classmethod
    def _candidate_complexity(cls, cand: PolicyCandidateResult) -> float:
        debias_comp = (
            0.15
            if cand.edge_center_window >= 2
            else (0.05 if abs(cand.edge_bias_bps) > 1e-9 else 0.0)
        )
        return (
            cls._policy_complexity(cand.policy_name)
            + debias_comp
            + (0.25 if cand.meta_label_threshold > 0.0 else 0.0)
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


def _daily_compounded_returns(
    returns: NDArray[np.float64], timestamps: NDArray[np.datetime64]
) -> NDArray[np.float64]:
    """Compound bar returns within each UTC calendar day."""
    if len(returns) == 0:
        return np.empty(0, dtype=np.float64)
    days = timestamps.astype("datetime64[D]")
    _, first_idx, counts = np.unique(days, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    out = np.empty(len(order), dtype=np.float64)
    for i, k in enumerate(order):
        start = int(first_idx[k])
        out[i] = float(np.prod(1.0 + returns[start : start + int(counts[k])]) - 1.0)
    return out


def _sharpe_uncertainty_stats(
    returns: NDArray[np.float64],
    periods_per_year: float,
    *,
    n_trades: int,
    lcb_z: float,
) -> tuple[float, float, float]:
    """Return ``(annualized_sharpe, sharpe_lcb, dsr)`` adjusted for skew, kurtosis, and trade count.

    Uses Lo (2002) / Bailey-Lopez de Prado (2014) standard error with effective sample size
    ``n_eff = min(len(returns), max(n_trades, 2))`` so low-trade Val spikes incur wider SE.
    """
    n = len(returns)
    if n < 2:
        return 0.0, 0.0, 0.0
    sd = float(np.std(returns, ddof=1))
    if not np.isfinite(sd) or sd <= 1e-12:
        return 0.0, 0.0, 0.0
    sr = float(np.mean(returns)) / sd
    g3 = float(skew(returns, bias=False)) if n >= 3 else 0.0
    g4 = float(kurtosis(returns, fisher=False, bias=False)) if n >= 4 else 3.0
    if not (np.isfinite(g3) and np.isfinite(g4)):
        g3, g4 = 0.0, 3.0
    var_factor = max(1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr * sr), 1e-12)
    n_eff = float(min(n, max(int(n_trades), 2)))
    se_per_period = float(np.sqrt(var_factor / max(n_eff - 1.0, 1.0)))
    scale = float(np.sqrt(periods_per_year))
    sr_ann = float(sr * scale)
    se_ann = float(se_per_period * scale)
    sharpe_lcb = float(sr_ann - max(0.0, float(lcb_z)) * se_ann)
    dsr = float(np.clip(norm.cdf(sr / max(se_per_period, 1e-12)), 0.0, 1.0))
    return sr_ann, sharpe_lcb, dsr


def _max_drawdown(rets: NDArray[np.float64]) -> float:
    if len(rets) == 0:
        return 0.0
    eq = np.cumprod(1.0 + np.clip(rets, -0.99, 10.0))
    peak = np.maximum.accumulate(eq)
    dd = 1.0 - eq / np.maximum(peak, 1e-12)
    return float(np.max(dd))
