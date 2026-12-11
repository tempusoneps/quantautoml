"""Leakage-free feature filter funnel."""

from quantautoml.features.barrier_regime import (
    BarrierRegimeResult,
    score_barrier_regime_features,
)
from quantautoml.features.base import BaseFeatureFilter, FitContext
from quantautoml.features.clustering import ICBehaviorClusterFilter
from quantautoml.features.collinearity import FastNonlinearCollinearityFilter, fast_dcor
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.features.gbdt_mix import GBDTImportanceMixFilter
from quantautoml.features.ic_stability import ICStabilityFilter
from quantautoml.features.jmi import JMIFeatureSelector
from quantautoml.features.regime_synergy import RegimeSynergyFilter, label_regimes
from quantautoml.features.stationarity import StationarityFilter
from quantautoml.features.triage import NaNInfTriage
from quantautoml.features.variance import MultiMetricVarianceFilter

__all__ = [
    "BarrierRegimeResult",
    "BaseFeatureFilter",
    "FastNonlinearCollinearityFilter",
    "FeatureFunnel",
    "FitContext",
    "GBDTImportanceMixFilter",
    "ICBehaviorClusterFilter",
    "ICStabilityFilter",
    "JMIFeatureSelector",
    "MultiMetricVarianceFilter",
    "NaNInfTriage",
    "RegimeSynergyFilter",
    "StationarityFilter",
    "fast_dcor",
    "label_regimes",
    "score_barrier_regime_features",
]
