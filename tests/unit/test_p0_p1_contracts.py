"""Fast schema, causality, and parity contract tests for P0 + P1 AutoML upgrades (RULE-1/2/5)."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import ExecutionConfig, FeaturesConfig, ModelsConfig, load_config
from quantautoml.common.exceptions import DataLeakageError
from quantautoml.execution.contracts import ExecutionContext, ExecutionMetricsSummary, PolicyArtifact
from quantautoml.execution.edge import ExpectedReturnEdge
from quantautoml.execution.engine import ComposedOrderEngine
from quantautoml.execution.exporter import build_engine_from_artifact, export_order_engine
from quantautoml.execution.policies import CostAwareDeadzonePolicy
from quantautoml.execution.risk import VolatilityTargetOverlay
from quantautoml.execution.selector import (
    PolicySelector,
    _effective_min_trades,
    _side_parity_penalty,
    _trade_floor_penalty,
    evaluate_weights_summary,
)
from quantautoml.execution.stages import (
    BarInput,
    EdgeCenterStage,
    ExecutionState,
    MetaLabelGateStage,
    calc_binary_roc_auc,
    extract_meta_features,
)
from quantautoml.models.factorized import compute_direction_sample_weights
from quantautoml.models.tournament import calc_tail_inversion_penalty


def _make_chronological_ctx(
    n: int,
    *,
    start_ts: str,
    seed: int = 1,
    price_base: float = 100.0,
) -> tuple[ExecutionContext, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * np.pi, n)
    sig = np.sin(t)
    logits = np.column_stack(
        [
            -1.0 - 1.4 * sig + rng.normal(0.0, 0.2, n),
            -0.3 - 0.5 * sig + rng.normal(0.0, 0.2, n),
            0.2 + rng.normal(0.0, 0.2, n),
            -0.3 + 0.5 * sig + rng.normal(0.0, 0.2, n),
            -1.0 + 1.4 * sig + rng.normal(0.0, 0.2, n),
        ]
    )
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    classes = (-2.0, -1.0, 0.0, 1.0, 2.0)
    scores = (proba @ np.asarray(classes, dtype=np.float32)).astype(np.float32)
    rets = 0.001 * sig + rng.normal(0.0, 0.002, n)
    close = (price_base * np.cumprod(1.0 + rets)).astype(np.float64)
    open_px = np.concatenate([[close[0]], close[:-1]]).astype(np.float64)
    ts = np.datetime64(start_ts, "m") + np.arange(n, dtype=np.int64) * np.timedelta64(5, "m")
    y = np.asarray(classes)[np.argmax(proba, axis=1)].astype(np.int32)
    ctx = ExecutionContext(
        proba=proba,
        scores=scores,
        classes=classes,
        open_px=open_px,
        high_px=np.maximum(open_px, close) * 1.0005,
        low_px=np.minimum(open_px, close) * 0.9995,
        close_px=close,
        timestamps=ts,
        cost_bps=2.5,
    )
    return ctx, y


def _load_order_engine(path: Path):
    spec = importlib.util.spec_from_file_location("standalone_oe_p0_p1", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OrderEngine


def test_p0_p1_config_schemas_and_example_toml_validation() -> None:
    ecfg = ExecutionConfig()
    assert ecfg.edge_center_method == "mean"
    assert ecfg.edge_center_min_warmup == 0
    assert ecfg.causal_warmup is False
    assert ecfg.vol_lock_on_entry is False
    assert ecfg.side_parity_penalty == 0.0
    assert ecfg.vol_adaptive_trade_floor is False
    assert ecfg.trade_density_penalty_weight == pytest.approx(2.0)
    assert ecfg.meta_label_use_exhaustion_features is False
    assert ecfg.meta_label_min_oos_auc == 0.0

    mcfg = ModelsConfig()
    assert mcfg.balance_direction_prior is True
    assert mcfg.tail_inversion_penalty == 0.0

    fcfg = FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5)
    assert fcfg.min_features == 20
    assert fcfg.max_features == 50
    assert fcfg.cat_max_unique == 32
    assert fcfg.num_max_nan_ratio == pytest.approx(0.60)
    assert fcfg.cat_max_nan_ratio == pytest.approx(0.9999)

    with pytest.raises(ValidationError):
        ExecutionConfig(edge_center_method="mode")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExecutionConfig(side_parity_penalty=-0.1)
    with pytest.raises(ValidationError):
        ExecutionConfig(meta_label_min_oos_auc=1.5)
    with pytest.raises(ValidationError):
        ModelsConfig(tail_inversion_penalty=-0.1)

    default_path = Path(__file__).resolve().parents[2] / "config.toml"
    loaded = load_config(default_path)
    assert loaded.features is not None and loaded.features.min_features == 20
    assert loaded.models is not None and loaded.models.balance_direction_prior is True
    assert loaded.models.tail_inversion_penalty > 0.0
    assert loaded.execution is not None
    assert loaded.execution.edge_center_method == "median"
    assert loaded.execution.causal_warmup is True
    assert loaded.execution.vol_lock_on_entry is True
    assert loaded.execution.meta_label_use_exhaustion_features is True
    assert loaded.execution.meta_label_min_oos_auc > 0.5


def test_edge_center_median_min_warmup_and_spec_roundtrip() -> None:
    stage = EdgeCenterStage(window=5, center_method="median", min_warmup=3)
    raw = [10.0, 2.0, 100.0, 20.0, 4.0]
    out: list[float] = []
    for val in raw:
        st = ExecutionState(
            bar=BarInput(proba=None, score=0.0, close=100.0, cost_bps=2.5),
            signals={"edge_bps": val},
        )
        stage.step(st)
        out.append(st.signals["edge_bps"])
    # Bars 0, 1, 2 have len(buf) = 0, 1, 2 (< min_warmup=3) -> uncentered
    assert out[:3] == pytest.approx([10.0, 2.0, 100.0])
    # Bar 3 has buf=[10, 2, 100] -> median=10.0 -> 20.0 - 10.0 = 10.0
    assert out[3] == pytest.approx(10.0)
    # Bar 4 has buf=[10, 2, 100, 20] -> sorted=[2, 10, 20, 100] -> median=15.0 -> 4.0 - 15.0 = -11.0
    assert out[4] == pytest.approx(-11.0)

    rebuilt = EdgeCenterStage.from_spec(stage.to_spec())
    assert rebuilt.center_method == "median"
    assert rebuilt.min_warmup == 3


def test_vol_lock_on_entry_and_reset_position_state_contract() -> None:
    ov = VolatilityTargetOverlay(
        vol_target_annual=0.10, lookback=5, periods_per_year=12000.0, lock_on_entry=True
    )
    closes = [100.0, 100.2, 100.5, 100.1, 100.6, 100.2, 101.5, 100.0, 102.0, 99.5]
    # Warm up returns buffer while flat
    for c in closes[:6]:
        ov.step(weight=0.0, prev_weight=0.0, close_t=c, confidence_t=1.0)
    assert ov.last_ann_vol > 0.0
    assert np.isfinite(ov.last_past_ret_z)

    # Enter Long -> scale locks on entry bar and stays exact despite vol spike
    w_entry = ov.step(weight=1.0, prev_weight=0.0, close_t=closes[6], confidence_t=1.0)
    w_hold_1 = ov.step(weight=1.0, prev_weight=w_entry, close_t=closes[7], confidence_t=1.0)
    w_hold_2 = ov.step(weight=1.0, prev_weight=w_hold_1, close_t=closes[8], confidence_t=1.0)
    assert 0.0 < w_entry <= 1.0
    assert w_hold_1 == pytest.approx(w_entry, abs=1e-12)
    assert w_hold_2 == pytest.approx(w_entry, abs=1e-12)

    # reset_position_state preserves warm-up returns while clearing cross-embargo price anchor
    saved_vol = ov.last_ann_vol
    ov.reset_position_state()
    w_after_gap = ov.step(weight=1.0, prev_weight=0.0, close_t=500.0, confidence_t=1.0)
    assert ov.last_ann_vol == pytest.approx(saved_vol, abs=1e-12)
    assert w_after_gap > 0.0


def test_full_p0_p1_batch_streaming_standalone_parity_and_rule1_rule2(tmp_path: Path) -> None:
    wu_ctx, y_wu = _make_chronological_ctx(30, start_ts="2025-01-02T09:00", seed=1, price_base=100.0)
    eval_ctx, _ = _make_chronological_ctx(30, start_ts="2025-02-02T09:00", seed=2, price_base=500.0)

    edge_est = ExpectedReturnEdge(horizon=4).fit(y=y_wu, close_px=wu_ctx.close_px, classes=wu_ctx.classes)
    meta = MetaLabelGateStage(
        threshold=0.45,
        mode="entry_gate",
        use_realized_vol=True,
        use_exhaustion_features=True,
        feature_mean=[0.5, 0.3, 0.6, 0.3, 0.15, 0.4, 0.0],
        feature_std=[0.5, 0.2, 0.2, 0.2, 0.05, 0.5, 1.0],
        weights=[0.4, 0.2, 0.1, 0.1, -0.2, -0.5, -0.3],
        bias=0.1,
    )
    assert meta.feature_names == (
        "ev_zscore",
        "p_aligned_tail",
        "p_move",
        "confidence",
        "realized_vol",
        "ev_zscore_sq",
        "aligned_past_ret",
    )

    policy = CostAwareDeadzonePolicy(cost_multiplier=1.5, exit_multiplier=0.0)
    vol_ov = VolatilityTargetOverlay(
        vol_target_annual=0.15, lookback=6, periods_per_year=12000.0, lock_on_entry=True
    )
    engine = ComposedOrderEngine(
        edge_estimator=edge_est,
        policy=policy,
        risk_overlays=[vol_ov],
        session_flat_time="14:25",
        session_scaling=False,
        edge_center_window=10,
        edge_center_method="median",
        edge_center_min_warmup=4,
        meta_label_stage=meta,
    )

    # RULE-1: non-preceding warmup_ctx must raise DataLeakageError
    with pytest.raises(DataLeakageError):
        engine.generate_batch(wu_ctx, warmup_ctx=eval_ctx)

    batch_w = engine.generate_batch(eval_ctx, warmup_ctx=wu_ctx).target_weights

    # StreamingOrderEngine parity with warmup
    stream = engine.create_stream()
    stream.warmup(wu_ctx, target_first_ts=eval_ctx.timestamps[0])
    stream_w = np.array(
        [
            stream.step(
                proba_t=eval_ctx.proba[t],
                score_t=float(eval_ctx.scores[t]),
                close_t=float(eval_ctx.close_px[t]),
                cost_bps=eval_ctx.cost_bps,
                timestamp_t=eval_ctx.timestamps[t],
            )
            for t in range(len(eval_ctx.close_px))
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(batch_w, stream_w, atol=1e-12)

    # Export artifact + build_engine_from_artifact + standalone order_engine.py parity
    art = PolicyArtifact(
        policy_name=policy.name,
        classes=[float(c) for c in eval_ctx.classes],
        class_means_bps=[float(x) for x in edge_est.class_means_bps],
        class_vars_bps2=[float(v) for v in edge_est.class_vars_bps2],
        edge_horizon=4,
        policy_params=policy.params_dict(),
        rebalance_delta=0.0,
        vol_target_annual=0.15,
        vol_lookback=6,
        vol_lock_on_entry=True,
        periods_per_year=12000.0,
        min_confidence=0.0,
        execution_price="next_open",
        session_flat_time="14:25",
        session_scaling=False,
        edge_center_window=10,
        edge_center_method="median",
        edge_center_min_warmup=4,
        stages=[s.model_dump() for s in engine.pipeline.stage_specs()],
        fitted_on_segments=["cal_a"],
        selected_on_segment="val",
    )
    rebuilt_w = build_engine_from_artifact(art).generate_batch(eval_ctx, warmup_ctx=wu_ctx).target_weights
    np.testing.assert_allclose(batch_w, rebuilt_w, atol=1e-12)

    art_path, eng_path = export_order_engine(art, tmp_path / "exec_p0")
    # RULE-2 AST import check
    tree = ast.parse(eng_path.read_text(encoding="utf-8"))
    allowed = {"__future__", "json", "math", "bisect", "collections", "pathlib", "numpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed

    OrderEngine = _load_order_engine(eng_path)
    standalone_w = OrderEngine(art_path).generate_batch(
        eval_ctx.proba,
        eval_ctx.scores,
        eval_ctx.close_px,
        eval_ctx.cost_bps,
        timestamps=eval_ctx.timestamps,
        warmup_proba=wu_ctx.proba,
        warmup_scores=wu_ctx.scores,
        warmup_close_px=wu_ctx.close_px,
        warmup_timestamps=wu_ctx.timestamps,
    )
    np.testing.assert_allclose(batch_w, standalone_w, atol=1e-12)


def test_selector_per_side_decomposition_vol_adaptive_floor_and_meta_oos_auc_gate() -> None:
    # Exact per-side return conservation: long_net + short_net == net
    ctx, _ = _make_chronological_ctx(30, start_ts="2025-01-02T09:00", seed=11)
    weights = np.zeros(30, dtype=np.float64)
    weights[2:10] = 1.0
    weights[10:18] = -1.0
    weights[20:25] = 0.5
    s = evaluate_weights_summary(weights=weights, ctx=ctx, execution_price="next_open")
    assert s.long_net_return_pct + s.short_net_return_pct == pytest.approx(s.net_return_pct, abs=1e-10)
    assert s.ann_vol > 0.0

    # Vol-adaptive trade floor & soft density weight & side parity penalty
    cfg = ExecutionConfig(
        min_trades_per_segment=20,
        min_trades_per_day=0.40,
        vol_adaptive_trade_floor=True,
        trade_density_penalty_weight=0.75,
        side_parity_penalty=0.25,
    )
    m = ExecutionMetricsSummary(
        gross_sharpe=1.5,
        net_sharpe=1.2,
        n_days=200,
        gross_return_pct=5.0,
        net_return_pct=4.0,
        cost_drag_pct=1.0,
        max_drawdown=0.05,
        mean_turnover=0.01,
        n_trades=40,
        avg_hold_bars=20.0,
        active_ratio=0.5,
        long_net_sharpe=-1.2,
        short_net_sharpe=1.8,
    )
    assert _effective_min_trades(m, cfg, vol_ratio=0.5) == 40
    assert _effective_min_trades(m, cfg, vol_ratio=1.0) == 80
    assert _trade_floor_penalty(m, cfg, vol_ratio=0.5) == pytest.approx(0.0)
    assert _trade_floor_penalty(m, cfg, vol_ratio=1.0) == pytest.approx(0.75 * 0.5)
    assert _side_parity_penalty(m, cfg) == pytest.approx(0.25 * 1.2)

    # Pure-NumPy ROC-AUC & exhaustion features
    assert calc_binary_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert calc_binary_roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert calc_binary_roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)

    feat_long = extract_meta_features(
        proba=np.array([0.05, 0.1, 0.2, 0.25, 0.4], dtype=np.float64),
        edge_bps=10.0,
        std_bps=5.0,
        confidence=0.4,
        cost_bps=2.5,
        side_sign=1.0,
        realized_vol=0.15,
        use_realized_vol=True,
        past_ret_z=1.5,
        use_exhaustion_features=True,
    )
    assert feat_long.shape == (7,)
    assert feat_long[5] == pytest.approx(4.0)  # ev_zscore^2 = (10/5)^2
    assert feat_long[6] == pytest.approx(1.5)  # +1 * past_ret_z

    # Meta-label OOS AUC gate disables meta candidates when threshold=0.99 is unreachable
    ca, ya = _make_chronological_ctx(40, start_ts="2025-01-02T09:00", seed=21)
    cb, _ = _make_chronological_ctx(40, start_ts="2025-02-02T09:00", seed=22)
    vl, _ = _make_chronological_ctx(40, start_ts="2025-03-02T09:00", seed=23)
    gate_cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone"],
        edge_horizon=4,
        cost_multiplier_grid=[1.5],
        exit_multiplier_grid=[0.0],
        vol_lookback=5,
        min_trades_per_segment=1,
        session_scaling=False,
        causal_warmup=True,
        meta_label_enabled=True,
        meta_label_prune_quantiles=[0.0, 0.35],
        meta_label_use_exhaustion_features=True,
        meta_label_min_oos_auc=0.99,
    )
    res = PolicySelector(gate_cfg).select(
        fit_y=ya,
        fit_close=ca.close_px,
        cal_contexts=[
            ("cal_a", ca, np.arange(0, 40, dtype=np.int64)),
            ("cal_b", cb, np.arange(100, 140, dtype=np.int64)),
        ],
        val_context=("val", vl, np.arange(200, 240, dtype=np.int64)),
    )
    assert all(c.meta_label_threshold == 0.0 for c in res.candidates)


def test_p1_direction_prior_balancing_and_tail_inversion_penalty() -> None:
    # Heavily skewed tiers: z=1 has 80 neg / 20 pos; z=2 has 70 neg / 30 pos
    z_dir = np.array([1] * 100 + [2] * 100, dtype=np.int32)
    y_dir = np.array([0] * 80 + [1] * 20 + [0] * 70 + [1] * 30, dtype=np.int32)
    w = compute_direction_sample_weights(z_dir, y_dir, tier_power=1.0, balance_prior=True)
    assert w.dtype == np.float32
    assert float(np.mean(w)) == pytest.approx(1.0, abs=1e-5)
    # Exact 50/50 weight balance within EACH tier and overall
    for tier in (1, 2):
        pos_w = float(np.sum(w[(z_dir == tier) & (y_dir == 1)]))
        neg_w = float(np.sum(w[(z_dir == tier) & (y_dir == 0)]))
        assert pos_w == pytest.approx(neg_w, rel=1e-5)
    # Tier 2 total mass is 2x tier 1 total mass (tier_power=1.0 preserved)
    assert float(np.sum(w[z_dir == 2])) == pytest.approx(2.0 * float(np.sum(w[z_dir == 1])), rel=1e-5)

    # Tail inversion penalty: 0 on monotonic, > 0 on inverted D9/D0 tails, 0 on tiny/constant
    p = np.linspace(-1.0, 1.0, 100, dtype=np.float32)
    y_mono = p.copy()
    assert calc_tail_inversion_penalty(p, y_mono) == pytest.approx(0.0)

    y_inv = p.copy()
    y_inv[90:] = -1.0  # D9 crashes below D7-D8
    y_inv[:10] = 1.0  # D0 spikes above D1-D2
    assert calc_tail_inversion_penalty(p, y_inv) > 1.0

    assert calc_tail_inversion_penalty(p[:20], y_inv[:20]) == pytest.approx(0.0)
    assert calc_tail_inversion_penalty(np.ones(100, dtype=np.float32), y_mono) == pytest.approx(0.0)
