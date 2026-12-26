"""Stage registry for constructing and extending ExecutionPipeline stages."""

from __future__ import annotations

from quantautoml.common.exceptions import ExecutionError
from quantautoml.execution.stages.base import BaseExecutionStage, StageSpec
from quantautoml.execution.stages.builtin import (
    EdgeCenterStage,
    EdgeEVStage,
    EntropyGateStage,
    NoTradeBandStage,
    PolicyStage,
    SessionFlatStage,
    VolatilityTargetStage,
)
from quantautoml.execution.stages.meta_label import MetaLabelGateStage
from quantautoml.execution.stages.tree_kelly import BoostedTreeKellyStage

EXECUTION_STAGE_REGISTRY: dict[str, type[BaseExecutionStage]] = {
    EdgeEVStage.name: EdgeEVStage,
    EdgeCenterStage.name: EdgeCenterStage,
    PolicyStage.name: PolicyStage,
    VolatilityTargetStage.name: VolatilityTargetStage,
    MetaLabelGateStage.name: MetaLabelGateStage,
    BoostedTreeKellyStage.name: BoostedTreeKellyStage,
    EntropyGateStage.name: EntropyGateStage,
    SessionFlatStage.name: SessionFlatStage,
    NoTradeBandStage.name: NoTradeBandStage,
}


def register_execution_stage(
    stage_cls: type[BaseExecutionStage],
    *,
    overwrite: bool = False,
) -> type[BaseExecutionStage]:
    """Register a custom ``BaseExecutionStage`` subclass under ``stage_cls.name``."""
    if not (isinstance(stage_cls, type) and issubclass(stage_cls, BaseExecutionStage)):
        raise ExecutionError("stage_cls must be a subclass of BaseExecutionStage")
    name = getattr(stage_cls, "name", "")
    if not isinstance(name, str) or not name.strip():
        raise ExecutionError("BaseExecutionStage subclass must define a non-empty class 'name'")
    if name in EXECUTION_STAGE_REGISTRY and not overwrite:
        raise ExecutionError(f"Execution stage {name!r} is already registered")
    EXECUTION_STAGE_REGISTRY[name] = stage_cls
    return stage_cls


def build_stage_from_spec(spec: StageSpec) -> BaseExecutionStage:
    """Instantiate a registered execution stage from a serialized ``StageSpec``."""
    stage_cls = EXECUTION_STAGE_REGISTRY.get(spec.name)
    if stage_cls is None:
        raise ExecutionError(f"Unknown execution stage in StageSpec: {spec.name!r}")
    return stage_cls.from_spec(spec)
