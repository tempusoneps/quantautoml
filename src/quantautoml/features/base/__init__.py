"""Shared base contract, binning utilities, and F1/F2 preprocessing filters."""

from quantautoml.features.base._binning import contingency_mi, quantile_bin_codes
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext
from quantautoml.features.base.stationarity import StationarityFilter
from quantautoml.features.base.triage import NaNInfTriage
from quantautoml.features.base.variance import MultiMetricVarianceFilter

__all__ = [
    "BaseFeatureFilter",
    "FitContext",
    "MultiMetricVarianceFilter",
    "NaNInfTriage",
    "StationarityFilter",
    "contingency_mi",
    "quantile_bin_codes",
]
