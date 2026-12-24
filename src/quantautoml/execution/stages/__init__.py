"""Modular causal execution stages and registry."""

from quantautoml.execution.stages.base import (
    BarInput,
    BaseExecutionStage,
    ExecutionState,
    StageFitContext,
    StageKind,
    StageSpec,
)
from quantautoml.execution.stages.builtin import (
    EdgeCenterStage,
    EdgeEVStage,
    EntropyGateStage,
    NoTradeBandStage,
    PolicyStage,
    SessionFlatStage,
    VolatilityTargetStage,
    minute_of_day_from_ts,
    parse_hhmm,
)
from quantautoml.execution.stages.meta_label import (
    MetaLabelGateStage,
    calc_binary_roc_auc,
    extract_meta_features,
    extract_trade_events,
)
from quantautoml.execution.stages.registry import (
    EXECUTION_STAGE_REGISTRY,
    build_stage_from_spec,
    register_execution_stage,
)

__all__ = [
    "EXECUTION_STAGE_REGISTRY",
    "BarInput",
    "BaseExecutionStage",
    "EdgeCenterStage",
    "EdgeEVStage",
    "EntropyGateStage",
    "ExecutionState",
    "MetaLabelGateStage",
    "NoTradeBandStage",
    "PolicyStage",
    "SessionFlatStage",
    "StageFitContext",
    "StageKind",
    "StageSpec",
    "VolatilityTargetStage",
    "build_stage_from_spec",
    "calc_binary_roc_auc",
    "extract_meta_features",
    "extract_trade_events",
    "minute_of_day_from_ts",
    "parse_hhmm",
    "register_execution_stage",
]
