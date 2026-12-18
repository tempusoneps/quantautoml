"""Fast contract tests for modular ExecutionPipeline, stages, Cal-prior centering, and negative exit_multiplier."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import ExecutionConfig
from quantautoml.execution.contracts import PolicyArtifact
from quantautoml.execution.policies import CostAwareDeadzonePolicy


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


from typing import ClassVar

from quantautoml.common.exceptions import DataLeakageError
from quantautoml.execution.contracts import ExecutionContext
from quantautoml.execution.edge import ExpectedReturnEdge
from quantautoml.execution.pipeline import ExecutionPipeline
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
