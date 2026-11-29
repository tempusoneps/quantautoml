"""Unit tests for the 4-stage Predict-to-Order execution engine (TDD)."""

from __future__ import annotations

import numpy as np
import pytest

from quantautoml.execution.contracts import ExecutionContext, OrderPlan
from quantautoml.execution.edge import ExpectedReturnEdge, entropy_confidence
from quantautoml.execution.engine import ComposedOrderEngine
from quantautoml.execution.policies import (
    ContinuousConvictionPolicy,
    CostAwareDeadzonePolicy,
    NeutralCrossHysteresisPolicy,
)
from quantautoml.execution.risk import EntropyGateOverlay, VolatilityTargetOverlay
from quantautoml.execution.turnover import NoTradeBandController


def _make_context(n: int = 300, seed: int = 42) -> ExecutionContext:
    rng = np.random.default_rng(seed)
    # 5-class probabilities with smooth regime waves
    t = np.linspace(0.0, 6.0 * np.pi, n)
    logits = np.column_stack(
        [
            -1.2 - 0.8 * np.sin(t) + rng.normal(0, 0.2, n),
            -0.2 - 0.5 * np.sin(t) + rng.normal(0, 0.2, n),
            0.3 + rng.normal(0, 0.2, n),
            -0.2 + 0.5 * np.sin(t) + rng.normal(0, 0.2, n),
            -1.2 + 0.8 * np.sin(t) + rng.normal(0, 0.2, n),
        ]
    )
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    classes = (-2.0, -1.0, 0.0, 1.0, 2.0)
    scores = (proba @ np.asarray(classes, dtype=np.float32)).astype(np.float32)

    rets = 0.0004 * np.sin(t) + rng.normal(0, 0.0015, n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_px = np.concatenate([[close[0]], close[:-1] * (1.0 + rng.normal(0, 0.0003, n - 1))])
    high_px = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0, 0.0005, n)))
    low_px = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0, 0.0005, n)))
    ts = np.arange("2025-01-01T09:00", n, dtype="datetime64[5m]").astype("datetime64[us]")
    return ExecutionContext(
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


def test_expected_return_edge_fit_and_transform() -> None:
    ctx = _make_context(400)
    # Synthetic labels matching classes (-2..+2)
    y_idx = np.argmax(ctx.proba, axis=1)
    y = np.asarray(ctx.classes)[y_idx]
    est = ExpectedReturnEdge(horizon=5).fit(y=y, close_px=ctx.close_px, classes=ctx.classes)
    edge_bps = est.transform(ctx.proba)
    assert edge_bps.shape == (400,)
    assert np.isfinite(edge_bps).all()
    assert len(est.class_means_bps) == 5

    conf = entropy_confidence(ctx.proba)
    assert conf.shape == (400,)
    assert float(conf.min()) >= 0.0 and float(conf.max()) <= 1.0


def test_neutral_cross_allows_exit_past_neutral() -> None:
    """exit_pct=0.55 means Long holds until percentile < 0.45 (past neutral 0.50)."""
    policy = NeutralCrossHysteresisPolicy(enter_pct=0.15, exit_pct=0.55, rank_window=30)
    ctx = _make_context(200)
    weights = policy.generate(ctx.scores, edge_bps=ctx.scores * 10.0, cost_bps=ctx.cost_bps)
    assert weights.shape == (200,)
    assert set(np.unique(weights)).issubset({-1.0, 0.0, 1.0})
    # Should actually take positions
    assert np.count_nonzero(weights) > 20


def test_cost_aware_deadzone_zero_warmup_and_respects_cost() -> None:
    policy = CostAwareDeadzonePolicy(cost_multiplier=2.5, exit_multiplier=0.0)
    edge = np.array([1.0, 4.0, 8.0, 3.0, 1.0, -1.0, -7.0, -2.0, 0.5], dtype=np.float64)
    # cost_bps=2.5 -> enter threshold = 6.25 bps; exits when crossing 0
    w = policy.generate(scores=edge.astype(np.float32), edge_bps=edge, cost_bps=2.5)
    expected = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0])
    np.testing.assert_array_equal(w, expected)


def test_no_trade_band_suppresses_small_changes() -> None:
    ctrl = NoTradeBandController(delta=0.30)
    raw = np.array([0.10, 0.25, 0.40, 0.55, 0.20, -0.25, -0.60], dtype=np.float64)
    out = ctrl.apply(raw)
    # 0 -> 0.10 (<0.30 stay 0) -> 0.25 (stay 0) -> 0.40 (jump to 0.40) -> 0.55 (|0.15|<0.30 stay 0.40)
    # -> 0.20 (|0.20|<0.30 stay 0.40) -> -0.25 (|0.65|>=0.30 jump to -0.25) -> -0.60 (|0.35|>=0.30 jump to -0.60)
    expected = np.array([0.0, 0.0, 0.40, 0.40, 0.40, -0.25, -0.60])
    np.testing.assert_allclose(out, expected)


@pytest.mark.parametrize(
    "policy",
    [
        CostAwareDeadzonePolicy(cost_multiplier=2.0, exit_multiplier=0.0),
        NeutralCrossHysteresisPolicy(enter_pct=0.15, exit_pct=0.50, rank_window=40),
        ContinuousConvictionPolicy(edge_scale_bps=15.0),
    ],
)
def test_strict_causality_rule_01(policy: object) -> None:
    """Mutating future bars t+1..N-1 MUST NOT change target_weights[:t+1] (RULE-01)."""
    ctx = _make_context(250, seed=7)
    edge_est = ExpectedReturnEdge.from_means((-25.0, -10.0, 0.0, 10.0, 25.0))
    engine = ComposedOrderEngine(
        edge_estimator=edge_est,
        policy=policy,  # type: ignore[arg-type]
        turnover_controller=NoTradeBandController(delta=0.25),
        risk_overlays=[
            VolatilityTargetOverlay(vol_target_annual=0.15, lookback=20, periods_per_year=12000.0),
            EntropyGateOverlay(min_confidence=0.02),
        ],
    )
    plan_a: OrderPlan = engine.generate_batch(ctx)

    cut = 150
    rng = np.random.default_rng(999)
    mut_proba = ctx.proba.copy()
    mut_raw = rng.uniform(0.01, 1.0, size=mut_proba[cut + 1 :].shape).astype(np.float32)
    mut_proba[cut + 1 :] = mut_raw / mut_raw.sum(axis=1, keepdims=True)
    mut_scores = (mut_proba @ np.asarray(ctx.classes, dtype=np.float32)).astype(np.float32)
    mut_close = ctx.close_px.copy()
    mut_close[cut + 1 :] *= rng.uniform(0.7, 1.3, size=len(mut_close) - cut - 1)

    ctx_mut = ExecutionContext(
        proba=mut_proba,
        scores=mut_scores,
        classes=ctx.classes,
        open_px=ctx.open_px,
        high_px=ctx.high_px,
        low_px=ctx.low_px,
        close_px=mut_close,
        timestamps=ctx.timestamps,
        cost_bps=ctx.cost_bps,
    )
    plan_b = engine.generate_batch(ctx_mut)
    np.testing.assert_array_equal(plan_a.target_weights[: cut + 1], plan_b.target_weights[: cut + 1])


@pytest.mark.parametrize(
    "policy",
    [
        CostAwareDeadzonePolicy(cost_multiplier=2.0, exit_multiplier=0.0),
        NeutralCrossHysteresisPolicy(enter_pct=0.15, exit_pct=0.50, rank_window=40),
        ContinuousConvictionPolicy(edge_scale_bps=15.0),
    ],
)
def test_batch_vs_streaming_parity(policy: object) -> None:
    """Batch execution MUST match bar-by-bar streaming step() identically."""
    ctx = _make_context(180, seed=13)
    edge_est = ExpectedReturnEdge.from_means((-25.0, -10.0, 0.0, 10.0, 25.0))
    engine = ComposedOrderEngine(
        edge_estimator=edge_est,
        policy=policy,  # type: ignore[arg-type]
        turnover_controller=NoTradeBandController(delta=0.25),
        risk_overlays=[
            VolatilityTargetOverlay(vol_target_annual=0.15, lookback=20, periods_per_year=12000.0),
            EntropyGateOverlay(min_confidence=0.02),
        ],
    )
    batch_plan = engine.generate_batch(ctx)

    stream = engine.create_stream()
    stream_weights = np.empty(len(ctx.close_px), dtype=np.float64)
    for t in range(len(ctx.close_px)):
        stream_weights[t] = stream.step(
            proba_t=ctx.proba[t],
            score_t=float(ctx.scores[t]),
            close_t=float(ctx.close_px[t]),
            cost_bps=ctx.cost_bps,
        )
    np.testing.assert_allclose(batch_plan.target_weights, stream_weights, atol=1e-12, rtol=0.0)
