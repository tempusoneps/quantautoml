"""Fast contract tests for modular ExecutionPipeline, stages, Cal-prior centering, and negative exit_multiplier."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import ClassVar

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
from quantautoml.execution.selector import PolicySelector
from quantautoml.execution.stages import (
    EXECUTION_STAGE_REGISTRY,
    BarInput,
    BaseExecutionStage,
    EdgeCenterStage,
    EdgeEVStage,
    ExecutionState,
    NoTradeBandStage,
    PolicyStage,
    SessionFlatStage,
    StageFitContext,
    StageSpec,
    VolatilityTargetStage,
    build_stage_from_spec,
    register_execution_stage,
)


def test_execution_config_modular_fields_and_negative_exit_multiplier() -> None:
    default_cfg = ExecutionConfig()
    assert default_cfg.pipeline_preset == "standard"
    assert default_cfg.edge_cal_center is False

    cfg = ExecutionConfig(
        pipeline_preset="pure_proba",
        edge_cal_center=True,
        exit_multiplier_grid=[-1.0, 0.0, 0.5],
    )
    assert cfg.pipeline_preset == "pure_proba"
    assert cfg.edge_cal_center is True
    assert cfg.exit_multiplier_grid == [-1.0, 0.0, 0.5]

    with pytest.raises(ValidationError):
        ExecutionConfig(pipeline_preset="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExecutionConfig(exit_multiplier_grid=[float("nan")])


def test_policy_artifact_optional_modular_fields_defaults() -> None:
    art = PolicyArtifact(
        policy_name="cost_aware_deadzone",
        classes=[-1.0, 0.0, 1.0],
        class_means_bps=[-20.0, 0.0, 20.0],
        edge_horizon=5,
        policy_params={"cost_multiplier": 3.0, "exit_multiplier": -1.0},
        rebalance_delta=0.0,
        vol_target_annual=None,
        vol_lookback=10,
        periods_per_year=12000.0,
        min_confidence=0.0,
        execution_price="next_open",
        fitted_on_segments=["cal_a"],
        selected_on_segment="val",
    )
    assert art.edge_bias_bps == 0.0
    assert art.pipeline_preset == "standard"
    assert art.stages == []


def test_cost_aware_deadzone_allows_negative_exit_multiplier_reversal_hysteresis() -> None:
    pol = CostAwareDeadzonePolicy(cost_multiplier=3.0, exit_multiplier=-1.0)
    # cost_bps=2.5 -> enter_thr=+7.5, exit_thr=-2.5
    edges = np.array([8.0, 1.0, -1.0, -2.5, -8.0, 0.0, 2.5], dtype=np.float64)
    scores = np.zeros(len(edges), dtype=np.float32)
    w = pol.generate(scores, edges, cost_bps=2.5)
    # Holds Long across 1.0 and -1.0; exits at -2.5; enters Short at -8.0; holds across 0.0; exits at +2.5
    np.testing.assert_allclose(w, [1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0])

    with pytest.raises(ValueError):
        CostAwareDeadzonePolicy(cost_multiplier=3.0, exit_multiplier=-3.5)


def _tiny_exec_ctx(n: int = 30) -> tuple[ExecutionContext, np.ndarray]:
    rng = np.random.default_rng(7)
    raw = rng.dirichlet([1.0, 2.0, 3.0, 2.0, 1.0], size=n).astype(np.float32)
    classes = (-2.0, -1.0, 0.0, 1.0, 2.0)
    scores = (raw @ np.array(classes, dtype=np.float32)).astype(np.float32)
    close = (100.0 + np.cumsum(rng.normal(0.0, 0.15, size=n))).astype(np.float64)
    ts = np.arange(n, dtype=np.int64) * np.timedelta64(5, "m") + np.datetime64("2025-01-02T13:00")
    y = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.int32), n // 5 + 1)[:n]
    ctx = ExecutionContext(
        proba=raw,
        scores=scores,
        classes=classes,
        open_px=close,
        high_px=close + 0.1,
        low_px=close - 0.1,
        close_px=close,
        timestamps=ts,
        cost_bps=2.5,
    )
    return ctx, y


class _ScaleWeightStage(BaseExecutionStage):
    name: ClassVar[str] = "test_scale_weight"
    kind: ClassVar[str] = "risk"

    def __init__(self, factor: float = 0.5) -> None:
        self.factor = float(factor)

    def reset(self) -> None:
        return None

    def step(self, state: ExecutionState) -> None:
        state.signals["scaled_by"] = self.factor
        state.weight = float(np.clip(state.weight * self.factor, -1.0, 1.0))

    def to_spec(self) -> StageSpec:
        return StageSpec(kind="risk", name=self.name, params={"factor": self.factor})


def test_execution_pipeline_custom_stage_and_batch_streaming_parity() -> None:
    ctx, y = _tiny_exec_ctx(30)
    edge_est = ExpectedReturnEdge(horizon=5).fit(y=y, close_px=ctx.close_px, classes=ctx.classes)
    pipe = ExecutionPipeline(
        [
            EdgeEVStage(edge_estimator=edge_est, session_flat_time="14:25", session_scaling=False),
            EdgeCenterStage(cal_center=True, window=0),
            PolicyStage(CostAwareDeadzonePolicy(cost_multiplier=1.5, exit_multiplier=-0.5)),
            _ScaleWeightStage(factor=0.5),
            SessionFlatStage(session_flat_time="14:25"),
            NoTradeBandStage(delta=0.0),
        ]
    )
    fit_ctx = StageFitContext(cal_segments=(("cal_a", ctx, y),), periods_per_year=12000.0)
    pipe.fit(fit_ctx)

    plan = pipe.generate_batch(ctx)
    stream = pipe.create_stream()
    stream_w = np.array(
        [
            stream.step(
                BarInput(
                    proba=ctx.proba[t].astype(np.float64),
                    score=float(ctx.scores[t]),
                    close=float(ctx.close_px[t]),
                    cost_bps=ctx.cost_bps,
                    timestamp=ctx.timestamps[t],
                )
            ).weight
            for t in range(len(ctx.close_px))
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(plan.target_weights, stream_w, atol=1e-12)
    assert np.all(np.abs(plan.target_weights) <= 0.5 + 1e-12)
    specs = pipe.stage_specs()
    assert [s.name for s in specs] == [
        "edge_ev",
        "edge_center",
        "policy",
        "test_scale_weight",
        "session_flat",
        "no_trade_band",
    ]


def test_execution_pipeline_fit_rejects_val_or_oos_leakage() -> None:
    ctx, y = _tiny_exec_ctx(20)
    pipe = ExecutionPipeline([EdgeCenterStage(cal_center=True)])
    for forbidden in ("val", "oos", "test"):
        bad_ctx = StageFitContext(cal_segments=((forbidden, ctx, y),), periods_per_year=12000.0)
        with pytest.raises(DataLeakageError):
            pipe.fit(bad_ctx)


def test_execution_registry_and_presets() -> None:
    expected = {
        "edge_ev",
        "edge_center",
        "policy",
        "vol_target",
        "entropy_gate",
        "session_flat",
        "no_trade_band",
    }
    assert expected.issubset(set(EXECUTION_STAGE_REGISTRY.keys()))

    spec = StageSpec(kind="turnover", name="no_trade_band", params={"delta": 0.25})
    rebuilt = build_stage_from_spec(spec)
    assert isinstance(rebuilt, NoTradeBandStage)
    assert rebuilt.to_spec().params["delta"] == pytest.approx(0.25)

    ctx, y = _tiny_exec_ctx(20)
    edge_est = ExpectedReturnEdge(horizon=5).fit(y=y, close_px=ctx.close_px, classes=ctx.classes)
    p_std = ExecutionPipeline.from_preset(
        "standard",
        edge_estimator=edge_est,
        policy=CostAwareDeadzonePolicy(),
        vol_target_annual=0.15,
        vol_lookback=10,
        periods_per_year=12000.0,
    )
    p_pure = ExecutionPipeline.from_preset(
        "pure_proba",
        edge_estimator=edge_est,
        policy=CostAwareDeadzonePolicy(),
        vol_target_annual=0.15,
        vol_lookback=10,
        periods_per_year=12000.0,
    )
    assert any(isinstance(s, VolatilityTargetStage) for s in p_std.stages)
    assert not any(isinstance(s, VolatilityTargetStage) for s in p_pure.stages)


def _load_order_engine_cls(path: Path):
    spec = importlib.util.spec_from_file_location("standalone_oe_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OrderEngine


def test_composed_engine_selector_and_standalone_parity_with_cal_center_and_neg_exit(
    tmp_path: Path,
) -> None:
    ctx_a, y_a = _tiny_exec_ctx(35)
    ctx_v, y_v = _tiny_exec_ctx(35)
    cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone"],
        edge_horizon=5,
        cost_multiplier_grid=[1.5],
        exit_multiplier_grid=[-0.5, 0.0],
        edge_cal_center=True,
        pipeline_preset="pure_proba",
        vol_target_annual=0.15,
        vol_lookback=10,
        min_trades_per_segment=1,
        session_scaling=False,
    )
    sel = PolicySelector(cfg, session_flat_time="14:25")
    res = sel.select(
        fit_y=y_a,
        fit_close=ctx_a.close_px,
        cal_contexts=[("cal_a", ctx_a, np.arange(len(y_a), dtype=np.int64))],
        val_context=("val", ctx_v, np.arange(len(y_a), len(y_a) + len(y_v), dtype=np.int64)),
    )
    art = res.artifact
    assert art.pipeline_preset == "pure_proba"
    assert len(art.stages) >= 4
    assert np.isfinite(art.edge_bias_bps)

    engine = build_engine_from_artifact(art)
    assert isinstance(engine, ComposedOrderEngine)
    assert isinstance(engine.pipeline, ExecutionPipeline)
    batch_w = engine.generate_batch(ctx_v).target_weights

    art_path, eng_path = export_order_engine(art, tmp_path / "exec")
    OrderEngine = _load_order_engine_cls(eng_path)
    standalone = OrderEngine(art_path)
    standalone_w = standalone.generate_batch(
        ctx_v.proba, ctx_v.scores, ctx_v.close_px, ctx_v.cost_bps, timestamps=ctx_v.timestamps
    )
    np.testing.assert_allclose(batch_w, standalone_w, atol=1e-12)

    # RULE-2 AST check
    tree = ast.parse(eng_path.read_text(encoding="utf-8"))
    allowed = {"__future__", "json", "math", "bisect", "collections", "pathlib", "numpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed

    # Legacy artifact compatibility (missing edge_bias_bps, pipeline_preset, stages)
    legacy = json.loads(art_path.read_text(encoding="utf-8"))
    for k in ("edge_bias_bps", "pipeline_preset", "stages"):
        legacy.pop(k, None)
    legacy_path = tmp_path / "exec" / "legacy_artifact.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    legacy_eng = OrderEngine(legacy_path)
    legacy_w = legacy_eng.generate_batch(
        ctx_v.proba, ctx_v.scores, ctx_v.close_px, ctx_v.cost_bps, timestamps=ctx_v.timestamps
    )
    assert legacy_w.shape == (len(ctx_v.close_px),)
