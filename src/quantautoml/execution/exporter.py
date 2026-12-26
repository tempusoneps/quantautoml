"""Reconstruct ComposedOrderEngine from PolicyArtifact and export standalone order_engine.py."""

from __future__ import annotations

from pathlib import Path

from quantautoml.common.exceptions import ExecutionError
from quantautoml.execution.contracts import PolicyArtifact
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
from quantautoml.execution.stages.base import StageSpec
from quantautoml.execution.stages.meta_label import MetaLabelGateStage
from quantautoml.execution.stages.tree_kelly import BoostedTreeKellyStage
from quantautoml.execution.turnover import NoTradeBandController

_TEMPLATE_PATH = Path(__file__).parent / "templates" / "order_engine_template.py"


def build_engine_from_artifact(artifact: PolicyArtifact) -> ComposedOrderEngine:
    """Reconstruct an exact ComposedOrderEngine from a frozen PolicyArtifact."""
    edge_est = ExpectedReturnEdge.from_moments(
        artifact.class_means_bps,
        artifact.class_vars_bps2 or None,
        horizon=artifact.edge_horizon,
    )
    p = artifact.policy_params
    policy: BaseOrderPolicy
    if artifact.policy_name == "risk_adjusted_ev":
        policy = RiskAdjustedEVPolicy(
            z_enter=float(p["z_enter"]),  # type: ignore[arg-type]
            z_exit=float(p.get("z_exit", 0.0)),  # type: ignore[arg-type]
        )
    elif artifact.policy_name == "cost_aware_deadzone":
        policy = CostAwareDeadzonePolicy(
            cost_multiplier=float(p["cost_multiplier"]),  # type: ignore[arg-type]
            exit_multiplier=float(p.get("exit_multiplier", 0.0)),  # type: ignore[arg-type]
        )
    elif artifact.policy_name == "neutral_cross":
        policy = NeutralCrossHysteresisPolicy(
            enter_pct=float(p["enter_pct"]),  # type: ignore[arg-type]
            exit_pct=float(p["exit_pct"]),  # type: ignore[arg-type]
            rank_window=int(p["rank_window"]),  # type: ignore[arg-type]
        )
    elif artifact.policy_name == "continuous_vol_target":
        policy = ContinuousConvictionPolicy(
            edge_scale_bps=float(p["edge_scale_bps"]),  # type: ignore[arg-type]
            deadzone_bps=float(p.get("deadzone_bps", 0.0)),  # type: ignore[arg-type]
        )
    else:
        raise ExecutionError(f"Unsupported policy_name in artifact: {artifact.policy_name!r}")

    overlays: list[BaseRiskOverlay] = []
    if artifact.pipeline_preset != "pure_proba" and artifact.vol_target_annual is not None:
        overlays.append(
            VolatilityTargetOverlay(
                vol_target_annual=artifact.vol_target_annual,
                lookback=artifact.vol_lookback,
                periods_per_year=artifact.periods_per_year,
                lock_on_entry=artifact.vol_lock_on_entry,
            )
        )
    if artifact.min_confidence > 0.0:
        overlays.append(EntropyGateOverlay(min_confidence=artifact.min_confidence))

    meta_stage: MetaLabelGateStage | BoostedTreeKellyStage | None = None
    for raw_spec in artifact.stages:
        if not isinstance(raw_spec, dict):
            continue
        if raw_spec.get("name") == MetaLabelGateStage.name:
            meta_stage = MetaLabelGateStage.from_spec(StageSpec.model_validate(raw_spec))
            break
        if raw_spec.get("name") == BoostedTreeKellyStage.name:
            meta_stage = BoostedTreeKellyStage.from_spec(StageSpec.model_validate(raw_spec))
            break

    return ComposedOrderEngine(
        edge_estimator=edge_est,
        policy=policy,
        turnover_controller=NoTradeBandController(delta=artifact.rebalance_delta),
        risk_overlays=overlays,
        session_flat_time=artifact.session_flat_time,
        session_bar_minutes=artifact.session_bar_minutes,
        session_scaling=artifact.session_scaling,
        edge_center_window=artifact.edge_center_window,
        edge_center_method=artifact.edge_center_method,
        edge_center_min_warmup=artifact.edge_center_min_warmup,
        edge_bias_bps=artifact.edge_bias_bps,
        pipeline_preset=artifact.pipeline_preset,
        meta_label_stage=meta_stage,
    )


def export_order_engine(artifact: PolicyArtifact, out_dir: Path) -> tuple[Path, Path]:
    """Write ``02_policy_artifact.json`` and standalone ``order_engine.py``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "02_policy_artifact.json"
    engine_path = out_dir / "order_engine.py"
    artifact_path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
    engine_path.write_text(_TEMPLATE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return artifact_path, engine_path
