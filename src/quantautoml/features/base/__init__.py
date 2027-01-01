"""Shared base contract, binning utilities, and F0 TypeRouter."""

from quantautoml.features.base._binning import (
    categorical_bin_codes,
    contingency_mi,
    discrete_entropy,
    miller_madow_mi,
    quantile_bin_codes_with_missing,
    symmetric_uncertainty,
)
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext
from quantautoml.features.base.router import TypeRouter

__all__ = [
    "BaseFeatureFilter",
    "FitContext",
    "TypeRouter",
    "categorical_bin_codes",
    "contingency_mi",
    "discrete_entropy",
    "miller_madow_mi",
    "quantile_bin_codes_with_missing",
    "symmetric_uncertainty",
]
