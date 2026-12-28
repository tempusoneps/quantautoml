"""Models package: GBDT candidates, walk-forward validation, and deep Optuna tuning."""

from quantautoml.models.candidates import (
    BaseGBDCandidate,
    CatBoostCandidate,
    LightGBMCandidate,
    XGBoostCandidate,
    create_candidate,
)
from quantautoml.models.tuner import DeepOptunaTuner, TunedCandidate, TuningResult
from quantautoml.models.validation import (
    ExpandingWalkForwardSplitter,
    adaptive_child_weight_bounds,
    adaptive_leaf_bounds,
    calc_tail_inversion_penalty,
    fold_subwindow_ics,
)

__all__ = [
    "BaseGBDCandidate",
    "CatBoostCandidate",
    "DeepOptunaTuner",
    "ExpandingWalkForwardSplitter",
    "LightGBMCandidate",
    "TunedCandidate",
    "TuningResult",
    "XGBoostCandidate",
    "adaptive_child_weight_bounds",
    "adaptive_leaf_bounds",
    "calc_tail_inversion_penalty",
    "create_candidate",
    "fold_subwindow_ics",
]
