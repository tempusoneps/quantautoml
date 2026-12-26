"""Independent Predict-to-Order execution layer (Stage 06)."""

from quantautoml.execution.contracts import (
    ExecutionContext,
    ExecutionMetricsSummary,
    OrderPlan,
    PolicyArtifact,
)
from quantautoml.execution.edge import ExpectedReturnEdge, entropy_confidence
from quantautoml.execution.engine import ComposedOrderEngine, StreamingOrderEngine
from quantautoml.execution.evolutionary import NSGA2PolicyOptimizer
from quantautoml.execution.pipeline import ExecutionPipeline, StreamingExecutionPipeline
from quantautoml.execution.policies import (
    BaseOrderPolicy,
    ContinuousConvictionPolicy,
    CostAwareDeadzonePolicy,
    NeutralCrossHysteresisPolicy,
)
from quantautoml.execution.risk import (
    BaseRiskOverlay,
    EntropyGateOverlay,
    VolatilityTargetOverlay,
)
from quantautoml.execution.stages import (
    EXECUTION_STAGE_REGISTRY,
    BarInput,
    BaseExecutionStage,
    BoostedTreeKellyStage,
    ExecutionState,
    MetaLabelGateStage,
    StageFitContext,
    StageSpec,
    register_execution_stage,
)
from quantautoml.execution.turnover import NoTradeBandController

__all__ = [
    "EXECUTION_STAGE_REGISTRY",
    "BarInput",
    "BaseExecutionStage",
    "BaseOrderPolicy",
    "BaseRiskOverlay",
    "BoostedTreeKellyStage",
    "ComposedOrderEngine",
    "ContinuousConvictionPolicy",
    "CostAwareDeadzonePolicy",
    "EntropyGateOverlay",
    "ExecutionContext",
    "ExecutionMetricsSummary",
    "ExecutionPipeline",
    "ExecutionState",
    "ExpectedReturnEdge",
    "MetaLabelGateStage",
    "NSGA2PolicyOptimizer",
    "NeutralCrossHysteresisPolicy",
    "NoTradeBandController",
    "OrderPlan",
    "PolicyArtifact",
    "StageFitContext",
    "StageSpec",
    "StreamingExecutionPipeline",
    "StreamingOrderEngine",
    "VolatilityTargetOverlay",
    "entropy_confidence",
    "register_execution_stage",
]
