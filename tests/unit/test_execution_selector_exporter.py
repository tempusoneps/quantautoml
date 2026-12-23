"""Unit tests for PolicySelector and standalone OrderEngine exporter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from quantautoml.common.config import ExecutionConfig
from quantautoml.common.exceptions import DataLeakageError
from quantautoml.execution.contracts import ExecutionContext, ExecutionMetricsSummary
from quantautoml.execution.exporter import build_engine_from_artifact, export_order_engine
from quantautoml.execution.selector import (
    PolicyCandidateResult,
    PolicySelector,
    _drag_penalty,
    _effective_min_trades,
    _is_eligible_baseline,
    _select_top_per_policy,
    _sharpe_uncertainty_stats,
    _trade_floor_penalty,
    _val_selection_score,
    evaluate_weights_summary,
)
from quantautoml.execution.stages.meta_label import MetaLabelGateStage


def _synthetic_segment(n: int, seed: int, start_offset: int) -> tuple[ExecutionContext, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 8.0 * np.pi, n)
    signal = np.sin(t)
    # 5-class probabilities aligned with signal
    logits = np.column_stack(
        [
            -1.0 - 1.2 * signal + rng.normal(0, 0.2, n),
            -0.2 - 0.6 * signal + rng.normal(0, 0.2, n),
            0.2 + rng.normal(0, 0.2, n),
            -0.2 + 0.6 * signal + rng.normal(0, 0.2, n),
            -1.0 + 1.2 * signal + rng.normal(0, 0.2, n),
        ]
    )
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    classes = (-2.0, -1.0, 0.0, 1.0, 2.0)
    scores = (proba @ np.asarray(classes, dtype=np.float32)).astype(np.float32)

    rets = 0.0006 * signal + rng.normal(0, 0.001, n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_px = np.concatenate([[close[0]], close[:-1]])
    high_px = np.maximum(open_px, close) * 1.0005
    low_px = np.minimum(open_px, close) * 0.9995
    ts = np.arange("2025-01-01T09:00", n, dtype="datetime64[5m]").astype("datetime64[us]")
    y = np.asarray(classes)[np.argmax(proba, axis=1)].astype(np.int32)
    index = np.arange(start_offset, start_offset + n, dtype=np.int64)
    ctx = ExecutionContext(
        proba=proba,
        scores=scores,
        classes=classes,
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        close_px=close,
        timestamps=ts,
        cost_bps=2.5,
    )
    return ctx, y, index


def test_selector_rejects_oos_overlap_rule_01() -> None:
    cal_ctx, cal_y, cal_idx = _synthetic_segment(300, seed=1, start_offset=0)
    val_ctx, _, val_idx = _synthetic_segment(300, seed=2, start_offset=350)
    oos_idx = np.arange(250, 500, dtype=np.int64)  # overlaps cal and val!

    cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone"],
        cost_multiplier_grid=[1.5, 2.5],
        rebalance_delta_grid=[0.0],
        rank_window=40,
        min_trades_per_segment=1,
    )
    selector = PolicySelector(cfg)
    with pytest.raises(DataLeakageError, match="OOS"):
        selector.select(
            fit_y=cal_y,
            fit_close=cal_ctx.close_px,
            cal_contexts=[("cal_a", cal_ctx, cal_idx)],
            val_context=("val", val_ctx, val_idx),
            oos_index=oos_idx,
        )


def test_selector_fits_on_cal_selects_on_val_and_exports_standalone(tmp_path: Path) -> None:
    cal_ctx, cal_y, cal_idx = _synthetic_segment(400, seed=10, start_offset=0)
    val_ctx, _, val_idx = _synthetic_segment(400, seed=20, start_offset=500)
    oos_ctx, _, oos_idx = _synthetic_segment(300, seed=30, start_offset=1000)

    cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone", "neutral_cross", "continuous_vol_target"],
        edge_horizon=10,
        cost_multiplier_grid=[1.5, 2.5],
        rebalance_delta_grid=[0.0, 0.3],
        enter_pct_grid=[0.15],
        exit_pct_grid=[0.50],
        rank_window=40,
        vol_lookback=20,
        min_trades_per_segment=2,
    )
    selector = PolicySelector(cfg)
    result = selector.select(
        fit_y=cal_y,
        fit_close=cal_ctx.close_px,
        cal_contexts=[("cal_a", cal_ctx, cal_idx)],
        val_context=("val", val_ctx, val_idx),
        oos_index=oos_idx,
    )
    artifact = result.artifact
    assert artifact.selected_on_segment == "val"
    assert len(result.candidates) >= 3

    # Export standalone pure-numpy order_engine.py
    artifact_path, engine_path = export_order_engine(artifact, tmp_path)
    assert artifact_path.is_file()
    assert engine_path.is_file()

    # Parity check: Python ComposedOrderEngine vs isolated subprocess running order_engine.py
    py_engine = build_engine_from_artifact(artifact)
    py_weights = py_engine.generate_batch(oos_ctx).target_weights

    npz_path = tmp_path / "inputs.npz"
    np.savez(npz_path, proba=oos_ctx.proba, scores=oos_ctx.scores, close=oos_ctx.close_px)
    out_npy = tmp_path / "standalone_weights.npy"

    script = f"""
import importlib.util, sys
from pathlib import Path
import numpy as np

# Ensure quantautoml is NOT importable in this isolated test
sys.path = [p for p in sys.path if "quantautoml" not in p]
spec = importlib.util.spec_from_file_location("order_engine", {str(engine_path)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

eng = mod.OrderEngine({str(artifact_path)!r})
d = np.load({str(npz_path)!r})
w = eng.generate_batch(d["proba"], d["scores"], d["close"], cost_bps=2.5)
np.save({str(out_npy)!r}, w)
"""
    proc = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
    # Fallback if -I hides numpy in venv: run with current python without src/ on sys.path
    if proc.returncode != 0 and "No module named 'numpy'" in proc.stderr:
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"standalone order_engine failed: {proc.stderr}"

    standalone_weights = np.load(out_npy)
    np.testing.assert_allclose(py_weights, standalone_weights, atol=1e-10, rtol=0.0)

    # Verify JSON artifact is valid and readable
    parsed = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert parsed["policy_name"] == artifact.policy_name


def _make_metrics(net_sharpe: float, mdd: float = 0.05, n_trades: int = 100) -> ExecutionMetricsSummary:
    return ExecutionMetricsSummary(
        gross_sharpe=net_sharpe + 0.5,
        net_sharpe=net_sharpe,
        gross_return_pct=20.0,
        net_return_pct=15.0,
        cost_drag_pct=5.0,
        max_drawdown=mdd,
        mean_turnover=0.03,
        n_trades=n_trades,
        avg_hold_bars=15.0,
        active_ratio=0.6,
    )


def _make_candidate(
    name: str, cal_a: float, cal_b: float, val: float, *, val_mdd: float = 0.05, val_trades: int = 100
) -> PolicyCandidateResult:
    val_m = _make_metrics(val, mdd=val_mdd, n_trades=val_trades)
    return PolicyCandidateResult(
        policy_name=name,
        policy_params={},
        rebalance_delta=0.0,
        cal_score=0.5 * (cal_a + cal_b),
        cal_net_sharpe=0.5 * (cal_a + cal_b),
        val_net_sharpe=val,
        val_net_return_pct=val_m.net_return_pct,
        val_mdd=val_mdd,
        val_n_trades=val_trades,
        cal_metrics={"cal_a": _make_metrics(cal_a), "cal_b": _make_metrics(cal_b)},
        val_metrics=val_m,
    )


def test_val_selection_score_prefers_consistent_candidate_over_val_spike() -> None:
    cfg = ExecutionConfig(min_trades_per_segment=20, max_mdd_penalty_threshold=0.18, mdd_penalty_weight=5.0)
    # Mirrors dec08v1/dec08v2 dynamics: consistent candidate vs Val-spike with weak cal_b
    consistent = _make_candidate("cost_aware_deadzone", cal_a=2.34, cal_b=2.74, val=3.06)
    val_spike = _make_candidate("neutral_cross", cal_a=3.64, cal_b=1.61, val=3.47)

    assert _val_selection_score(consistent, cfg) == pytest.approx(0.5 * 3.06 + 0.5 * 2.34)
    assert _val_selection_score(val_spike, cfg) == pytest.approx(0.5 * 3.47 + 0.5 * 1.61)
    assert _val_selection_score(consistent, cfg) > _val_selection_score(val_spike, cfg)


def test_val_selection_score_penalizes_val_mdd_and_low_trades() -> None:
    cfg = ExecutionConfig(min_trades_per_segment=20, max_mdd_penalty_threshold=0.18, mdd_penalty_weight=5.0)
    clean = _make_candidate("cost_aware_deadzone", cal_a=2.0, cal_b=2.0, val=2.0, val_mdd=0.10, val_trades=50)
    high_mdd = _make_candidate("cost_aware_deadzone", cal_a=2.0, cal_b=2.0, val=2.0, val_mdd=0.28, val_trades=50)
    low_trades = _make_candidate("cost_aware_deadzone", cal_a=2.0, cal_b=2.0, val=2.0, val_mdd=0.10, val_trades=5)

    assert _val_selection_score(clean, cfg) - _val_selection_score(high_mdd, cfg) == pytest.approx(5.0 * 0.10)
    assert _val_selection_score(clean, cfg) - _val_selection_score(low_trades, cfg) == pytest.approx(2.0)


def test_val_selection_score_penalizes_side_imbalance_and_sharpe_drag() -> None:
    cfg = ExecutionConfig(
        min_trades_per_segment=20,
        min_side_trade_ratio=0.15,
        max_sharpe_drag=0.80,
    )
    balanced_m = ExecutionMetricsSummary(
        gross_sharpe=2.4, net_sharpe=2.0, gross_return_pct=12.0, net_return_pct=10.0,
        cost_drag_pct=2.0, max_drawdown=0.04, mean_turnover=0.01, n_trades=100,
        avg_hold_bars=15.0, active_ratio=0.5, long_trades=45, short_trades=55, side_balance_ratio=0.45,
    )
    one_sided_m = ExecutionMetricsSummary(
        gross_sharpe=2.4, net_sharpe=2.0, gross_return_pct=12.0, net_return_pct=10.0,
        cost_drag_pct=2.0, max_drawdown=0.04, mean_turnover=0.01, n_trades=100,
        avg_hold_bars=15.0, active_ratio=0.5, long_trades=3, short_trades=97, side_balance_ratio=0.03,
    )
    high_drag_m = ExecutionMetricsSummary(
        gross_sharpe=3.3, net_sharpe=2.0, gross_return_pct=20.0, net_return_pct=10.0,
        cost_drag_pct=10.0, max_drawdown=0.04, mean_turnover=0.04, n_trades=100,
        avg_hold_bars=8.0, active_ratio=0.5, long_trades=45, short_trades=55, side_balance_ratio=0.45,
    )
    def wrap(vm: ExecutionMetricsSummary) -> PolicyCandidateResult:
        return PolicyCandidateResult(
            policy_name="continuous_vol_target", policy_params={}, rebalance_delta=0.2,
            cal_score=2.0, cal_net_sharpe=2.0, val_net_sharpe=vm.net_sharpe,
            val_net_return_pct=vm.net_return_pct, val_mdd=vm.max_drawdown,
            val_n_trades=vm.n_trades, cal_metrics={"cal_a": balanced_m}, val_metrics=vm,
        )

    s_bal = _val_selection_score(wrap(balanced_m), cfg)
    s_one = _val_selection_score(wrap(one_sided_m), cfg)
    s_drag = _val_selection_score(wrap(high_drag_m), cfg)
    assert s_bal - s_one == pytest.approx(1.5)
    # drag = 1.3 vs max_sharpe_drag = 0.8 (1.5x = 1.2): excess 0.5 + 2.0 * severe_excess 0.1 = 0.7
    assert s_bal - s_drag == pytest.approx(0.7)
    assert _drag_penalty(1.0, 0.8) == pytest.approx(0.2)
    assert _drag_penalty(2.0, 0.8) == pytest.approx(1.2 + 2.0 * 0.8)


def test_selector_deadzone_exit_grids_and_edge_centering_standalone_parity(tmp_path: Path) -> None:
    cal_ctx, cal_y, cal_idx = _synthetic_segment(350, seed=41, start_offset=0)
    val_ctx, _, val_idx = _synthetic_segment(350, seed=42, start_offset=400)
    oos_ctx, _, oos_idx = _synthetic_segment(250, seed=43, start_offset=800)

    cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone", "continuous_vol_target"],
        edge_horizon=10,
        cost_multiplier_grid=[2.0, 3.5],
        exit_multiplier_grid=[0.0, 0.5],
        deadzone_bps_grid=[0.0, 2.0],
        rebalance_delta_grid=[0.2],
        edge_center_window=50,
        min_side_trade_ratio=0.10,
        vol_lookback=20,
        min_trades_per_segment=1,
    )
    res = PolicySelector(cfg).select(
        fit_y=cal_y,
        fit_close=cal_ctx.close_px,
        cal_contexts=[("cal_a", cal_ctx, cal_idx)],
        val_context=("val", val_ctx, val_idx),
        oos_index=oos_idx,
    )
    assert res.artifact.edge_center_window == 50
    assert res.selected_candidate.val_metrics.long_trades + res.selected_candidate.val_metrics.short_trades == res.selected_candidate.val_metrics.n_trades
    artifact_path, engine_path = export_order_engine(res.artifact, tmp_path)

    py_w = build_engine_from_artifact(res.artifact).generate_batch(oos_ctx).target_weights
    import importlib.util
    spec = importlib.util.spec_from_file_location("order_engine_v24", str(engine_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    eng = mod.OrderEngine(artifact_path)
    standalone_w = eng.generate_batch(oos_ctx.proba, oos_ctx.scores, oos_ctx.close_px, cost_bps=2.5)
    np.testing.assert_allclose(py_w, standalone_w, atol=1e-10, rtol=0.0)


def test_select_top_per_policy_and_baseline_eligibility_contracts() -> None:
    cfg = ExecutionConfig(min_trades_per_segment=20, min_side_trade_ratio=0.15)
    by_cal = [
        _make_candidate("neutral_cross", 2.8, 2.7, 0.8),
        _make_candidate("neutral_cross", 2.7, 2.6, 0.7),
        _make_candidate("neutral_cross", 2.6, 2.5, 0.6),
        _make_candidate("cost_aware_deadzone", 2.3, 2.2, 1.1, val_trades=7),
        _make_candidate("continuous_vol_target", 2.1, 2.1, 1.9, val_trades=80),
    ]
    pool = _select_top_per_policy(by_cal, per_policy=2)
    names = [c.policy_name for c in pool]
    assert names.count("neutral_cross") == 2
    assert "cost_aware_deadzone" in names
    assert "continuous_vol_target" in names
    assert _is_eligible_baseline(by_cal[3], cfg) is False
    assert _is_eligible_baseline(by_cal[4], cfg) is True


def test_selection_metric_config_and_one_way_cost_and_lcb_contract() -> None:
    cfg = ExecutionConfig(selection_metric="daily_lcb", selection_lcb_z=0.5)
    assert cfg.selection_metric == "daily_lcb"
    assert cfg.selection_lcb_z == 0.5
    with pytest.raises(ValueError):
        ExecutionConfig(selection_lcb_z=-0.1)

    # Exact one-way per-side friction parity: entering 0->1 and exiting 1->0 pays 2 * cost_bps
    n = 10
    px = np.full(n, 100.0, dtype=np.float64)
    ts = np.arange("2025-01-01", n, dtype="datetime64[D]").astype("datetime64[us]")
    ctx = ExecutionContext(
        proba=np.full((n, 2), 0.5, dtype=np.float32),
        scores=np.zeros(n, dtype=np.float32),
        classes=(0.0, 1.0),
        open_px=px,
        high_px=px,
        low_px=px,
        close_px=px,
        timestamps=ts,
        cost_bps=2.5,
    )
    weights = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    summary = evaluate_weights_summary(weights=weights, ctx=ctx, execution_price="close", lcb_z=0.5)
    assert summary.cost_drag_pct == pytest.approx(0.05, abs=1e-9)  # 5.0 bps round-trip = 0.05%
    assert summary.n_days == 9
    assert summary.daily_net_sharpe is not None
    assert summary.sharpe_lcb is not None
    assert summary.deflated_sharpe_ratio is not None

    # LCB penalizes fewer trades strictly more than higher trade count on identical returns
    daily = np.array([0.002, 0.001, 0.003, -0.001, 0.002, 0.0015, 0.0025, 0.0005] * 4)
    _, lcb_many, dsr_many = _sharpe_uncertainty_stats(daily, 252.0, n_trades=100, lcb_z=0.5)
    _, lcb_few, dsr_few = _sharpe_uncertainty_stats(daily, 252.0, n_trades=10, lcb_z=0.5)
    assert lcb_many > lcb_few
    assert dsr_many > dsr_few


def test_auto_scale_grid_and_auto_debias_selector_contract() -> None:
    cal_ctx, cal_y, cal_idx = _synthetic_segment(120, seed=51, start_offset=0)
    val_ctx, _, val_idx = _synthetic_segment(120, seed=52, start_offset=200)

    cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone"],
        edge_horizon=5,
        auto_scale_grid=True,
        auto_debias=True,
        vol_lookback=10,
        min_trades_per_segment=1,
    )
    res = PolicySelector(cfg).select(
        fit_y=cal_y,
        fit_close=cal_ctx.close_px,
        cal_contexts=[("cal_a", cal_ctx, cal_idx)],
        val_context=("val", val_ctx, val_idx),
    )
    biases = {round(c.edge_bias_bps, 6) for c in res.candidates}
    assert 0.0 in biases and len(biases) >= 2
    assert res.artifact.edge_bias_bps == pytest.approx(res.selected_candidate.edge_bias_bps)

    # _select_top_per_policy preserves raw, static, and rolling debias branches separately
    raw_c = [
        _make_candidate("cost_aware_deadzone", 2.5, 2.5, 1.0),
        _make_candidate("cost_aware_deadzone", 2.4, 2.4, 1.0),
    ]
    deb_c = _make_candidate("cost_aware_deadzone", 2.0, 2.0, 2.5).model_copy(
        update={"edge_bias_bps": -2.0}
    )
    roll_c = _make_candidate("cost_aware_deadzone", 1.9, 1.9, 2.6).model_copy(
        update={"edge_center_window": 500}
    )
    pool = _select_top_per_policy([*raw_c, deb_c, roll_c], per_policy=2)
    assert any(abs(c.edge_bias_bps) > 1e-9 for c in pool)
    assert any(c.edge_center_window == 500 for c in pool)


def test_min_trades_per_day_and_quantile_meta_label_and_rolling_debias_contracts() -> None:
    cfg = ExecutionConfig(min_trades_per_segment=20, min_trades_per_day=0.6)
    m_long = _make_metrics(1.5, n_trades=80).model_copy(update={"n_days": 200})
    m_short = _make_metrics(1.5, n_trades=25).model_copy(update={"n_days": 10})
    assert _effective_min_trades(m_long, cfg) == 120
    assert _effective_min_trades(m_short, cfg) == 20
    # Hard -2.0 below min_trades_per_segment; smooth proportional penalty below min_trades_per_day floor
    m_below_hard = _make_metrics(1.5, n_trades=10).model_copy(update={"n_days": 200})
    m_near_target = _make_metrics(1.5, n_trades=90).model_copy(update={"n_days": 200})
    assert _trade_floor_penalty(m_below_hard, cfg) == pytest.approx(2.0)
    assert _trade_floor_penalty(m_near_target, cfg) == pytest.approx(2.0 * (120 - 90) / 120)
    assert _trade_floor_penalty(m_short, cfg) == pytest.approx(0.0)

    # MetaLabelGateStage.resolve_prune_thresholds maps Cal quantiles to monotonic thresholds
    stage = MetaLabelGateStage()
    stage.train_p_wins_ = np.array([0.30, 0.35, 0.40, 0.45, 0.50], dtype=np.float64)
    thrs = stage.resolve_prune_thresholds([0.0, 0.25, 0.50, 0.75])
    assert thrs[0] == 0.0
    assert thrs[1:] == sorted(thrs[1:])
    assert thrs[2] == pytest.approx(0.40)

    # Selector explores rolling branch alongside raw & static when auto_debias + edge_center_window >= 2
    cal_ctx, cal_y, cal_idx = _synthetic_segment(120, seed=61, start_offset=0)
    val_ctx, _, val_idx = _synthetic_segment(120, seed=62, start_offset=200)
    sel_cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone"],
        edge_horizon=5,
        auto_scale_grid=True,
        auto_debias=True,
        edge_center_window=30,
        meta_label_enabled=True,
        meta_label_prune_quantiles=[0.0, 0.35],
        vol_lookback=10,
        min_trades_per_segment=1,
    )
    res = PolicySelector(sel_cfg).select(
        fit_y=cal_y,
        fit_close=cal_ctx.close_px,
        cal_contexts=[("cal_a", cal_ctx, cal_idx)],
        val_context=("val", val_ctx, val_idx),
    )
    windows = {c.edge_center_window for c in res.candidates}
    assert 0 in windows and 30 in windows
    assert res.artifact.edge_center_window == res.selected_candidate.edge_center_window
