"""v1.9 dual-branch leakage-free feature filter funnel (F0 -> F6)."""

from quantautoml.features.base import BaseFeatureFilter, FitContext, TypeRouter
from quantautoml.features.categorical import CategoricalDedupFilter, CategoricalTriageFilter
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.features.merged import (
    CrossBranchSUFilter,
    JMIFeatureSelector,
    RegimeSynergyFilter,
    label_regimes,
)
from quantautoml.features.numeric import (
    DCorCollinearityFilter,
    ICBehaviorClusterFilter,
    NumericICIRFilter,
    NumericQualityFilter,
    NumericTriageFilter,
    SpearmanCollinearityFilter,
    fast_dcor,
    ic_behavior_distance,
)

__all__ = [
    "BaseFeatureFilter",
    "CategoricalDedupFilter",
    "CategoricalTriageFilter",
    "CrossBranchSUFilter",
    "DCorCollinearityFilter",
    "FeatureFunnel",
    "FitContext",
    "ICBehaviorClusterFilter",
    "JMIFeatureSelector",
    "NumericICIRFilter",
    "NumericQualityFilter",
    "NumericTriageFilter",
    "RegimeSynergyFilter",
    "SpearmanCollinearityFilter",
    "TypeRouter",
    "fast_dcor",
    "ic_behavior_distance",
    "label_regimes",
]
