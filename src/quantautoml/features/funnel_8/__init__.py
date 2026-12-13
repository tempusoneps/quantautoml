"""Eight-stage feature funnel filters (F3+7 -> F8)."""

from quantautoml.features.funnel_8.barrier_regime import (
    BarrierRegimeResult,
    score_barrier_regime_features,
)
from quantautoml.features.funnel_8.clustering import ICBehaviorClusterFilter
from quantautoml.features.funnel_8.collinearity import FastNonlinearCollinearityFilter, fast_dcor
from quantautoml.features.funnel_8.ic_stability import ICStabilityFilter
from quantautoml.features.funnel_8.jmi import JMIFeatureSelector
from quantautoml.features.funnel_8.regime_synergy import RegimeSynergyFilter, label_regimes

__all__ = [
    "BarrierRegimeResult",
    "FastNonlinearCollinearityFilter",
    "ICBehaviorClusterFilter",
    "ICStabilityFilter",
    "JMIFeatureSelector",
    "RegimeSynergyFilter",
    "fast_dcor",
    "label_regimes",
    "score_barrier_regime_features",
]
