"""Unit tests for Task 6: 2nd-moment ExpectedReturnEdge, diffusion session scaling & RiskAdjustedEVPolicy."""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from quantautoml.common.config import ExecutionConfig
from quantautoml.execution.contracts import ExecutionContext, PolicyArtifact
from quantautoml.execution.edge import ExpectedReturnEdge
from quantautoml.execution.engine import ComposedOrderEngine
from quantautoml.execution.exporter import build_engine_from_artifact, export_order_engine
from quantautoml.execution.policies import RiskAdjustedEVPolicy
from quantautoml.execution.risk import VolatilityTargetOverlay
from quantautoml.execution.selector import PolicySelector
from quantautoml.execution.turnover import NoTradeBandController


def _load_standalone_order_engine(path: Path):
    spec = importlib.util.spec_from_file_location("standalone_order_engine", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OrderEngine


def test_expected_return_edge_second_moments_and_mixture_std() -> None:
    rng = np.random.default_rng(7)
    n = 600
    close_px = 1000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n)))
    y = rng.integers(0, 5, size=n, dtype=np.int32)
    edge = ExpectedReturnEdge(horizon=21).fit(y=y, close_px=close_px, classes=[0, 1, 2, 3, 4])

    assert len(edge.class_vars_bps2) == 5
    assert all(v >= 1.0 for v in edge.class_vars_bps2)

    proba = np.array([[0.1, 0.2, 0.4, 0.2, 0.1], [0.05, 0.10, 0.15, 0.40, 0.30]], dtype=np.float32)
    stds = edge.transform_std(proba)
    assert stds.shape == (2,)
    for i in range(2):
        p = proba[i].astype(np.float64)
        mu = float(p @ np.asarray(edge.class_means_bps))
        expected_var = float(
            np.sum(p * (np.asarray(edge.class_vars_bps2) + (np.asarray(edge.class_means_bps) - mu) ** 2))
        )
        assert stds[i] == pytest.approx(math.sqrt(max(expected_var, 1.0)), rel=1e-12)
        assert edge.step_std(proba[i]) == pytest.approx(stds[i], rel=1e-12)

    edge2 = ExpectedReturnEdge.from_moments(
        edge.class_means_bps, edge.class_vars_bps2, horizon=21
    )
    np.testing.assert_allclose(edge2.transform_std(proba), stds, atol=1e-12)


def test_risk_adjusted_ev_diffusion_scaling_blocks_eod_entry_and_decays_hold() -> None:
    pol = RiskAdjustedEVPolicy(z_enter=0.10, z_exit=0.05)
    cost_bps = 2.5  # c_rt = 5.0 bps

    # Full horizon (tau=1.0): mu=15, sigma=80 -> z_long = (15-5)/80 = 0.125 >= 0.10 -> enter +1
    w0 = pol.step(score_t=0.0, edge_bps_t=15.0, cost_bps=cost_bps, std_bps_t=80.0, tau_rem=1.0)
    assert w0 == 1.0

    # Hold decays as sqrt(tau) * (mu/sigma): at tau=0.04 (sqrt=0.2), 0.2 * (15/80) = 0.0375 <= 0.05 -> exit!
    w1 = pol.step(score_t=0.0, edge_bps_t=15.0, cost_bps=cost_bps, std_bps_t=80.0, tau_rem=0.04)
    assert w1 == 0.0

    # At 1 bar left out of h=21 (tau = 1/21): even strong mu=30, sigma=45 gives edge_rem = 30/21 = 1.43 < 5.0 -> blocked!
    pol.reset()
    w_eod = pol.step(
        score_t=0.0, edge_bps_t=30.0, cost_bps=cost_bps, std_bps_t=45.0, tau_rem=1.0 / 21.0
    )
    assert w_eod == 0.0

    # At tau=0.0 (session flat): forced flat
    w_flat = pol.step(score_t=0.0, edge_bps_t=50.0, cost_bps=cost_bps, std_bps_t=40.0, tau_rem=0.0)
    assert w_flat == 0.0


def test_batch_streaming_and_standalone_order_engine_parity_and_rule07(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n = 120
    # 5-minute bars spanning 09:05 to 14:40 across multiple sessions
    base = np.datetime64("2025-01-02T09:05:00", "us")
    ts = np.array([base + np.timedelta64((i % 65) * 5 + (i // 65) * 1440, "m") for i in range(n)])
    close_px = 1200.0 + np.cumsum(rng.normal(0.0, 2.0, size=n))
    logits = rng.normal(0.0, 1.0, size=(n, 5))
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba = (exp_l / exp_l.sum(axis=1, keepdims=True)).astype(np.float32)
    classes = (0.0, 1.0, 2.0, 3.0, 4.0)
    scores = (proba @ np.asarray(classes, dtype=np.float32)).astype(np.float32)

    artifact = PolicyArtifact(
        policy_name="risk_adjusted_ev",
        classes=list(classes),
        class_means_bps=[-115.0, -32.0, -1.0, 33.0, 115.0],
        class_vars_bps2=[12000.0, 3600.0, 8100.0, 3800.0, 12500.0],
        edge_horizon=21,
        policy_params={"z_enter": 0.06, "z_exit": 0.02},
        rebalance_delta=0.20,
        vol_target_annual=0.15,
        vol_lookback=20,
        periods_per_year=12000.0,
        min_confidence=0.0,
        execution_price="next_open",
        session_flat_time="14:25",
        session_bar_minutes=5,
        fitted_on_segments=["cal_a", "cal_b"],
        selected_on_segment="val",
    )

    ctx = ExecutionContext(
        proba=proba,
        scores=scores,
        classes=classes,
        open_px=close_px,
        high_px=close_px + 1.0,
        low_px=close_px - 1.0,
        close_px=close_px,
        timestamps=ts,
        cost_bps=2.5,
    )
    engine = build_engine_from_artifact(artifact)
    batch_w = engine.generate_batch(ctx).target_weights

    # Streaming parity via StreamingOrderEngine
    stream = engine.create_stream()
    stream_w = np.array(
        [
            stream.step(
                proba_t=proba[t],
                score_t=float(scores[t]),
                close_t=float(close_px[t]),
                cost_bps=2.5,
                timestamp_t=ts[t],
            )
            for t in range(n)
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(batch_w, stream_w, atol=1e-12)

    # Standalone order_engine.py parity & decoupled-inference AST check
    art_path, eng_path = export_order_engine(artifact, tmp_path / "exec")
    OrderEngine = _load_standalone_order_engine(eng_path)
    standalone = OrderEngine(art_path)
    standalone_w = standalone.generate_batch(proba, scores, close_px, 2.5, timestamps=ts)
    np.testing.assert_allclose(batch_w, standalone_w, atol=1e-12)

    # minute_of_day=None fallback does not crash
    standalone.reset()
    w_no_ts = standalone.step(proba[0], float(scores[0]), float(close_px[0]), 2.5, minute_of_day=None)
    assert np.isfinite(w_no_ts)

    tree = ast.parse(eng_path.read_text(encoding="utf-8"))
    allowed = {"__future__", "json", "math", "bisect", "collections", "pathlib", "numpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed


def test_policy_selector_includes_risk_adjusted_ev_and_delta_pairs() -> None:
    cfg = ExecutionConfig(
        candidates=["risk_adjusted_ev", "cost_aware_deadzone"],
        ev_z_enter_grid=[0.03, 0.06],
        ev_z_exit_grid=[0.0, 0.02],
        rebalance_delta_grid=[0.20, 0.35],
    )
    sel = PolicySelector(cfg, session_flat_time="14:25")
    specs = sel._build_candidates()
    ev_specs = [(p, d) for p, d in specs if p.name == "risk_adjusted_ev"]
    # 4 valid (z_enter, z_exit) pairs x 2 deltas ({0.0, 0.20}) = 8 specs
    assert len(ev_specs) == 8
    assert {d for _, d in ev_specs} == {0.0, 0.20}
    assert sel._policy_complexity("risk_adjusted_ev") == pytest.approx(1.25)


def test_execution_session_scaling_disabled_preserves_eod_flat_and_parity(tmp_path: Path) -> None:
    cfg = ExecutionConfig(session_scaling=False)
    assert cfg.session_scaling is False
    assert ExecutionConfig().session_scaling is True

    artifact = PolicyArtifact(
        policy_name="risk_adjusted_ev",
        classes=[-2.0, -1.0, 0.0, 1.0, 2.0],
        class_means_bps=[-40.0, -15.0, 0.0, 15.0, 40.0],
        class_vars_bps2=[2500.0, 900.0, 400.0, 900.0, 2500.0],
        edge_horizon=21,
        policy_params={"z_enter": 0.06, "z_exit": 0.02},
        rebalance_delta=0.0,
        vol_target_annual=None,
        vol_lookback=10,
        periods_per_year=12000.0,
        min_confidence=0.0,
        execution_price="next_open",
        session_flat_time="14:25",
        session_bar_minutes=5,
        session_scaling=False,
        fitted_on_segments=["cal_a"],
        selected_on_segment="val",
    )
    engine = build_engine_from_artifact(artifact)
    stream = engine.create_stream()
    # Late-session bar (14:20 = 860 min, 1 bar before 14:25): tau_rem stays 1.0 when disabled
    assert stream._tau_rem(14 * 60 + 20) == pytest.approx(1.0)

    ts = np.array(
        [
            "2025-01-02T14:15",
            "2025-01-02T14:20",
            "2025-01-02T14:25",
        ],
        dtype="datetime64[m]",
    )
    proba = np.array(
        [
            [0.02, 0.03, 0.15, 0.50, 0.30],
            [0.02, 0.03, 0.15, 0.50, 0.30],
            [0.02, 0.03, 0.15, 0.50, 0.30],
        ],
        dtype=np.float32,
    )
    scores = (proba @ np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)).astype(np.float32)
    close_px = np.array([100.0, 100.1, 100.2], dtype=np.float32)
    ctx = ExecutionContext(
        proba=proba,
        scores=scores,
        classes=np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32),
        open_px=close_px,
        high_px=close_px,
        low_px=close_px,
        close_px=close_px,
        timestamps=ts,
        cost_bps=2.5,
    )
    batch_w = engine.generate_batch(ctx).target_weights
    # Enters before 14:25 without diffusion attenuation, and STILL flattens at 14:25
    assert batch_w[1] == pytest.approx(1.0)
    assert batch_w[2] == pytest.approx(0.0)

    art_path, eng_path = export_order_engine(artifact, tmp_path / "exec_no_scale")
    OrderEngine = _load_standalone_order_engine(eng_path)
    standalone = OrderEngine(art_path)
    standalone_w = standalone.generate_batch(proba, scores, close_px, 2.5, timestamps=ts)
    np.testing.assert_allclose(batch_w, standalone_w, atol=1e-12)
