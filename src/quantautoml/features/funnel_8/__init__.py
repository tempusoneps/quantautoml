"""Dual-head GBDT feature selection and supporting IC/dCor primitives."""

from quantautoml.features.funnel_8.barrier_regime import (
    BarrierRegimeResult,
    score_barrier_regime_features,
)
from quantautoml.features.funnel_8.collinearity import FastNonlinearCollinearityFilter, fast_dcor
from quantautoml.features.funnel_8.dual_gbdt import DualHeadGBDTFilter
from quantautoml.features.funnel_8.ic_stability import ICStabilityFilter

__all__ = [
    "BarrierRegimeResult",
    "DualHeadGBDTFilter",
    "FastNonlinearCollinearityFilter",
    "ICStabilityFilter",
    "fast_dcor",
    "score_barrier_regime_features",
]
