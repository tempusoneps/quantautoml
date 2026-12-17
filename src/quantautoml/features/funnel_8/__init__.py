"""Eight-stage feature funnel filters (F3 -> F8)."""

from quantautoml.features.funnel_8.barrier_regime import (
    BarrierRegimeResult,
    score_barrier_regime_features,
)
from quantautoml.features.funnel_8.clustering import ICBehaviorClusterFilter
from quantautoml.features.funnel_8.collinearity import FastNonlinearCollinearityFilter, fast_dcor
from quantautoml.features.funnel_8.dual_gbdt import DualHeadGBDTFilter
from quantautoml.features.funnel_8.gbdt_mix import GBDTImportanceMixFilter
from quantautoml.features.funnel_8.ic_stability import ICStabilityFilter
from quantautoml.features.funnel_8.jmi import JMIFeatureSelector
from quantautoml.features.funnel_8.regime_synergy import RegimeSynergyFilter, label_regimes

__all__ = [
    "BarrierRegimeResult",
    "DualHeadGBDTFilter",
    "FastNonlinearCollinearityFilter",
    "GBDTImportanceMixFilter",
    "ICBehaviorClusterFilter",
    "ICStabilityFilter",
    "JMIFeatureSelector",
    "RegimeSynergyFilter",
    "fast_dcor",
    "label_regimes",
    "score_barrier_regime_features",
]
