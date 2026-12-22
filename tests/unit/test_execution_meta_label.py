"""Fast contract tests for MetaLabelGateStage (RULE-1, RULE-2, RULE-5)."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import ExecutionConfig
from quantautoml.common.exceptions import DataLeakageError
from quantautoml.execution.contracts import ExecutionContext, PolicyArtifact
from quantautoml.execution.edge import ExpectedReturnEdge
from quantautoml.execution.engine import ComposedOrderEngine
from quantautoml.execution.exporter import build_engine_from_artifact, export_order_engine
from quantautoml.execution.pipeline import ExecutionPipeline
from quantautoml.execution.policies import CostAwareDeadzonePolicy
from quantautoml.execution.risk import EntropyGateOverlay, VolatilityTargetOverlay
from quantautoml.execution.selector import PolicySelector
from quantautoml.execution.stages import (
    EXECUTION_STAGE_REGISTRY,
    EdgeEVStage,
    MetaLabelGateStage,
    NoTradeBandStage,
    PolicyStage,
    StageFitContext,
    StageSpec,
    VolatilityTargetStage,
    build_stage_from_spec,
)
from quantautoml.execution.turnover import NoTradeBandController


def _tiny_ctx(
    n: int = 36,
    *,
    seed: int = 11,
    start_ts: str = "2025-01-02T09:00",
    price_base: float = 100.0,
) -> tuple[ExecutionContext, np.ndarray]:
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.ones(5), size=n).astype(np.float32)
    # Create directional bars with clear strong/weak signals
    probs[5:12] = np.array([0.02, 0.03, 0.05, 0.20, 0.70], dtype=np.float32)
    probs[16:22] = np.array([0.70, 0.20, 0.05, 0.03, 0.02], dtype=np.float32)
    scores = (probs @ np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)).astype(np.float32)
    rets = rng.normal(0.0, 0.002, size=n)
    rets[5:14] = 0.003
    rets[16:24] = -0.003
    close = price_base * np.cumprod(1.0 + rets)
    open_px = close * (1.0 + rng.normal(0.0, 0.0002, size=n))
    ts = np.datetime64(start_ts, "m") + np.arange(n, dtype=np.int64) * np.timedelta64(5, "m")
    y = np.argmax(probs, axis=1).astype(np.int32)
    ctx = ExecutionContext(
        proba=probs,
        scores=scores,
        classes=(0.0, 1.0, 2.0, 3.0, 4.0),
        open_px=open_px.astype(np.float64),
        high_px=np.maximum(open_px, close).astype(np.float64),
        low_px=np.minimum(open_px, close).astype(np.float64),
        close_px=close.astype(np.float64),
        timestamps=ts,
        cost_bps=2.5,
    )
    return ctx, y


def test_execution_config_meta_label_defaults_and_validation() -> None:
    cfg = ExecutionConfig()
    assert cfg.meta_label_enabled is False
    assert cfg.meta_label_mode == "entry_gate"
    assert cfg.meta_label_l2_alpha == pytest.approx(1.0)
    assert cfg.meta_label_threshold_grid == [0.0, 0.45, 0.50, 0.55]
    assert cfg.meta_label_scale_full_prob == pytest.approx(0.65)
    assert cfg.meta_label_min_edge_cost_mult == pytest.approx(1.0)

    valid = ExecutionConfig(
        meta_label_enabled=True,
        meta_label_mode="scale",
        meta_label_l2_alpha=5.0,
        meta_label_threshold_grid=[0.0, 0.5],
        meta_label_scale_full_prob=0.75,
        meta_label_min_edge_cost_mult=0.5,
    )
    assert valid.meta_label_enabled is True

    with pytest.raises(ValidationError):
        ExecutionConfig(meta_label_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExecutionConfig(meta_label_l2_alpha=0.0)
    with pytest.raises(ValidationError):
        ExecutionConfig(meta_label_threshold_grid=[])
    with pytest.raises(ValidationError):
        ExecutionConfig(meta_label_threshold_grid=[-0.1, 0.5])
    with pytest.raises(ValidationError):
        ExecutionConfig(meta_label_threshold_grid=[1.0])


def test_meta_label_stage_registry_spec_roundtrip_and_leakage_guard() -> None:
    assert EXECUTION_STAGE_REGISTRY["meta_label_gate"] is MetaLabelGateStage

    ctx_a, y_a = _tiny_ctx(36, seed=1, start_ts="2025-01-02T09:00", price_base=100.0)
    ctx_b, y_b = _tiny_ctx(36, seed=2, start_ts="2025-02-02T09:00", price_base=500.0)

    pipe = ExecutionPipeline(
        [
            EdgeEVStage(horizon=3, session_scaling=False),
            PolicyStage(CostAwareDeadzonePolicy(cost_multiplier=1.5, exit_multiplier=0.0)),
            VolatilityTargetStage(vol_target_annual=0.15, lookback=5, periods_per_year=12000.0),
            MetaLabelGateStage(threshold=0.50, mode="entry_gate", horizon=3, l2_alpha=5.0),
            NoTradeBandStage(delta=0.0),
        ]
    )
    pipe.fit(
        StageFitContext(
            cal_segments=(("cal_a", ctx_a, y_a), ("cal_b", ctx_b, y_b)),
            periods_per_year=12000.0,
        )
    )

    meta_stage = pipe.stages[3]
    assert isinstance(meta_stage, MetaLabelGateStage)
    assert len(meta_stage.weights) == 5
    assert meta_stage.feature_names == (
        "ev_zscore",
        "p_aligned_tail",
        "p_move",
        "confidence",
        "realized_vol",
    )
    assert np.all(np.isfinite(meta_stage.weights))
    assert np.isfinite(meta_stage.bias)

    # Verify entry-locked scale mode holds same-side size without micro-churn
    scaler = meta_stage.clone_with_threshold(0.40, mode="scale", scale_full_prob=0.65)
    opened = scaler.apply_gate(weight=0.80, prev_weight=0.0, p_win=0.525)
    assert opened == pytest.approx(0.40)
    held = scaler.apply_gate(weight=0.80, prev_weight=opened, p_win=0.45)
    assert held == pytest.approx(0.40)
    capped = scaler.apply_gate(weight=0.30, prev_weight=opened, p_win=0.60)
    assert capped == pytest.approx(0.30)

    spec = meta_stage.to_spec()
    assert spec.name == "meta_label_gate"
    assert spec.kind == "risk"
    rebuilt = build_stage_from_spec(StageSpec.model_validate(spec.model_dump()))
    assert isinstance(rebuilt, MetaLabelGateStage)
    np.testing.assert_allclose(rebuilt.weights, meta_stage.weights, atol=1e-12)
    assert rebuilt.bias == pytest.approx(meta_stage.bias)

    # RULE-1: val/oos segment must be rejected
    with pytest.raises(DataLeakageError):
        pipe.fit(StageFitContext(cal_segments=(("val", ctx_a, y_a),), periods_per_year=12000.0))


def test_meta_label_fit_is_immune_to_cross_embargo_price_jump() -> None:
    ctx_a, y_a = _tiny_ctx(32, seed=7, start_ts="2025-01-02T09:00", price_base=100.0)
    ctx_b, y_b = _tiny_ctx(32, seed=7, start_ts="2025-03-02T09:00", price_base=500.0)

    p_single = ExecutionPipeline(
        [
            EdgeEVStage(horizon=3, session_scaling=False),
            MetaLabelGateStage(threshold=0.5, horizon=3, use_realized_vol=False, l2_alpha=5.0),
        ]
    ).fit(StageFitContext(cal_segments=(("cal_a", ctx_a, y_a),), periods_per_year=12000.0))

    p_double = ExecutionPipeline(
        [
            EdgeEVStage(horizon=3, session_scaling=False),
            MetaLabelGateStage(threshold=0.5, horizon=3, use_realized_vol=False, l2_alpha=5.0),
        ]
    ).fit(
        StageFitContext(
            cal_segments=(("cal_a", ctx_a, y_a), ("cal_b", ctx_b, y_b)),
            periods_per_year=12000.0,
        )
    )

    m1 = p_single.stages[1]
    m2 = p_double.stages[1]
    assert isinstance(m1, MetaLabelGateStage) and isinstance(m2, MetaLabelGateStage)
    # Identical relative intra-segment returns despite 5x price jump across embargo -> identical normalized features
    np.testing.assert_allclose(m1.feature_mean, m2.feature_mean, atol=1e-10)
    np.testing.assert_allclose(m1.feature_std, m2.feature_std, atol=1e-10)


@pytest.mark.parametrize("mode", ["entry_gate", "scale"])
def test_meta_label_batch_streaming_and_standalone_export_parity(
    tmp_path: Path,
    mode: str,
) -> None:
    ctx_cal, y_cal = _tiny_ctx(36, seed=3, start_ts="2025-01-02T09:00")
    ctx_eval, _ = _tiny_ctx(30, seed=4, start_ts="2025-02-02T09:00")

    edge_est = ExpectedReturnEdge(horizon=3).fit(
        y=y_cal,
        close_px=ctx_cal.close_px,
        classes=ctx_cal.classes,
    )
    vol_ov = VolatilityTargetOverlay(vol_target_annual=0.15, lookback=5, periods_per_year=12000.0)
    ent_ov = EntropyGateOverlay(min_confidence=0.05)
    policy = CostAwareDeadzonePolicy(cost_multiplier=1.5, exit_multiplier=0.0)

    # Fit meta-label stage on Cal only
    fit_pipe = ExecutionPipeline(
        [
            EdgeEVStage(edge_estimator=edge_est, horizon=3, session_scaling=False),
            PolicyStage(policy),
            VolatilityTargetStage(overlay=vol_ov),
            MetaLabelGateStage(
                threshold=0.45,
                mode=mode,  # type: ignore[arg-type]
                scale_full_prob=0.70,
                horizon=3,
                l2_alpha=5.0,
                use_realized_vol=True,
            ),
        ]
    ).fit(StageFitContext(cal_segments=(("cal_a", ctx_cal, y_cal),), periods_per_year=12000.0))
    fitted_meta = fit_pipe.stages[3]
    assert isinstance(fitted_meta, MetaLabelGateStage)

    engine = ComposedOrderEngine(
        edge_estimator=edge_est,
        policy=policy,
        turnover_controller=NoTradeBandController(delta=0.0),
        risk_overlays=[vol_ov, ent_ov],
        session_flat_time="14:25",
        session_scaling=False,
        meta_label_stage=fitted_meta,
    )
    batch_plan = engine.generate_batch(ctx_eval)

    # StreamingOrderEngine parity
    stream = engine.create_stream()
    stream_w = np.array(
        [
            stream.step(
                proba_t=ctx_eval.proba[t],
                score_t=float(ctx_eval.scores[t]),
                close_t=float(ctx_eval.close_px[t]),
                cost_bps=ctx_eval.cost_bps,
                timestamp_t=ctx_eval.timestamps[t],
            )
            for t in range(len(ctx_eval.close_px))
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(batch_plan.target_weights, stream_w, atol=1e-12)

    # Export PolicyArtifact + standalone order_engine.py parity + build_engine_from_artifact parity
    artifact = PolicyArtifact(
        policy_name=policy.name,
        classes=[float(c) for c in ctx_eval.classes],
        class_means_bps=[float(x) for x in edge_est.class_means_bps],
        class_vars_bps2=[float(v) for v in edge_est.class_vars_bps2],
        edge_horizon=3,
        policy_params=policy.params_dict(),
        rebalance_delta=0.0,
        vol_target_annual=0.15,
        vol_lookback=5,
        periods_per_year=12000.0,
        min_confidence=0.05,
        execution_price="next_open",
        session_flat_time="14:25",
        session_scaling=False,
        stages=[s.model_dump() for s in engine.pipeline.stage_specs()],
        fitted_on_segments=["cal_a"],
        selected_on_segment="val",
    )
    rebuilt_engine = build_engine_from_artifact(artifact)
    np.testing.assert_allclose(
        rebuilt_engine.generate_batch(ctx_eval).target_weights,
        batch_plan.target_weights,
        atol=1e-12,
    )

    art_path, eng_path = export_order_engine(artifact, tmp_path / mode)
    # RULE-2 AST check: no forbidden imports
    tree = ast.parse(eng_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & {"quantautoml", "sklearn", "scipy", "lightgbm", "xgboost", "torch"})

    mod_spec = importlib.util.spec_from_file_location(f"order_engine_{mode}", eng_path)
    assert mod_spec and mod_spec.loader
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    standalone = mod.OrderEngine(art_path)
    standalone_w = standalone.generate_batch(
        ctx_eval.proba,
        ctx_eval.scores,
        ctx_eval.close_px,
        ctx_eval.cost_bps,
        ctx_eval.timestamps,
    )
    np.testing.assert_allclose(standalone_w, batch_plan.target_weights, atol=1e-12)


def test_policy_selector_supports_meta_label_enabled_contract() -> None:
    ctx_cal, y_cal = _tiny_ctx(36, seed=5, start_ts="2025-01-02T09:00")
    ctx_val, _ = _tiny_ctx(36, seed=6, start_ts="2025-02-02T09:00")

    cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone"],
        edge_horizon=3,
        cost_multiplier_grid=[1.5],
        exit_multiplier_grid=[0.0],
        vol_lookback=5,
        min_trades_per_segment=1,
        session_scaling=False,
        meta_label_enabled=True,
        meta_label_mode="entry_gate",
        meta_label_l2_alpha=10.0,
        meta_label_threshold_grid=[0.0, 0.50],
    )
    selector = PolicySelector(cfg, session_flat_time="14:25")
    res = selector.select(
        fit_y=y_cal,
        fit_close=ctx_cal.close_px,
        cal_contexts=[("cal_a", ctx_cal, np.arange(36, dtype=np.int64))],
        val_context=("val", ctx_val, np.arange(100, 136, dtype=np.int64)),
    )
    assert len(res.candidates) == 2
    assert res.artifact.policy_name == "cost_aware_deadzone"
    rebuilt = build_engine_from_artifact(res.artifact)
    assert len(rebuilt.generate_batch(ctx_val).target_weights) == len(ctx_val.close_px)


def test_event_based_meta_labeling_trade_extraction_and_fit_contract() -> None:
    from quantautoml.execution.stages import extract_trade_events

    assert ExecutionConfig().meta_label_target == "trade_event"
    with pytest.raises(ValidationError):
        ExecutionConfig(meta_label_target="invalid")  # type: ignore[arg-type]

    ctx, _ = _tiny_ctx(36, seed=7, start_ts="2025-01-02T09:00")
    weights = np.zeros(36, dtype=np.float64)
    weights[5:12] = 1.0
    weights[16:22] = -1.0
    events = extract_trade_events(ctx, weights, execution_price="next_open")
    assert len(events) == 2
    assert events[0][0] == 5 and events[0][1] == 1.0
    assert events[1][0] == 16 and events[1][1] == -1.0

    stage = MetaLabelGateStage(threshold=0.5, mode="entry_gate", horizon=3, l2_alpha=5.0)
    edges = np.where(weights != 0.0, weights * 15.0, 0.0)
    stds = np.full(36, 30.0, dtype=np.float64)
    confs = np.full(36, 0.5, dtype=np.float64)
    vols = np.full(36, 0.15, dtype=np.float64)
    stage.fit_from_trade_events([(ctx, weights, edges, stds, confs, vols)], min_events=2)
    assert stage.n_train_samples == 2
    assert 0.0 <= stage.train_pos_rate <= 1.0
