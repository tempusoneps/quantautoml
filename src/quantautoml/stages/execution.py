"""Phase 06a (optional): independent predict-to-order execution policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quantautoml.artifacts import phase_record, rel
from quantautoml.packaging import BundleManifest
from quantautoml.stages.context import RunContext


@dataclass(frozen=True)
class ExecutionOutcome:
    positions: np.ndarray | None
    phase: dict[str, object] | None


def run_execution_stage(ctx: RunContext, bundle_manifest: BundleManifest | None) -> ExecutionOutcome:
    cfg, out = ctx.cfg, ctx.out
    if not (
        cfg.execution is not None
        and cfg.execution.enabled
        and cfg.packaging is not None
        and bundle_manifest is not None
    ):
        return ExecutionOutcome(None, None)
    from quantautoml.execution.runner import run_execution_on_run_dir

    exec_dir = out / "06_execution"
    exec_res = run_execution_on_run_dir(out, out_dir=exec_dir)
    positions = np.load(exec_dir / "03_oos_order_plan.npz")["target_weights"]
    phase = phase_record(
        "06_execution",
        {
            "policy_tournament": rel(exec_dir / "01_policy_tournament.json", out),
            "policy_artifact": rel(exec_res.artifact_path, out),
            "oos_order_plan": rel(exec_dir / "03_oos_order_plan.npz", out),
            "oos_execution_report": rel(exec_dir / "04_oos_execution_report.json", out),
            "order_engine": rel(exec_res.engine_path, out),
        },
    )
    return ExecutionOutcome(positions, phase)
