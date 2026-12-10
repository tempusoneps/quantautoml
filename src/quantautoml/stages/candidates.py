"""Helpers that fit and query tuned candidates (shared by ensemble and packaging stages)."""

from __future__ import annotations

import numpy as np

from quantautoml.common.types import TaskType
from quantautoml.models.candidates import create_candidate
from quantautoml.models.tuner import TunedCandidate


def fit_oof_candidates(
    candidates: list[TunedCandidate],
    X_train: np.ndarray,
    y_train: np.ndarray,
    tr_idx: np.ndarray,
    task_type: TaskType,
    random_state: int,
    device: str = "cpu",
    *,
    multiclass_mode: str = "flat",
    regime_balance_power: float = 0.5,
    direction_tier_power: float = 1.0,
) -> list[TunedCandidate]:
    """Fit fresh clones of tuned candidates strictly on ``tr_idx`` for true OOF predictions."""
    oof_list: list[TunedCandidate] = []
    for cand in candidates:
        model = create_candidate(
            name=cand.model_name,
            task_type=task_type,
            params=cand.best_params,
            random_state=random_state,
            device=device,
            multiclass_mode=multiclass_mode,  # type: ignore[arg-type]
            regime_balance_power=regime_balance_power,
            direction_tier_power=direction_tier_power,
        )
        model.fit(X_train[tr_idx], y_train[tr_idx])
        oof_list.append(cand.model_copy(update={"fitted_model": model}))
    return oof_list


def model_classes(cand: TunedCandidate) -> list[int]:
    classes = cand.fitted_model.classes_
    return [] if classes is None else [int(c) for c in classes]


def candidate_scores(
    cand: TunedCandidate, X: np.ndarray, task_type: TaskType | None
) -> np.ndarray:
    """Unified continuous ranking score matching BaseGBDCandidate.predict & Predictor.predict."""
    return cand.fitted_model.predict(X).astype(np.float32)


def candidate_probs(
    cand: TunedCandidate, X: np.ndarray, task_type: TaskType | None
) -> np.ndarray:
    if task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION):
        probs = cand.fitted_model.predict_proba(X)
        if task_type == TaskType.BINARY_CLASSIFICATION and probs.ndim == 2 and probs.shape[1] >= 2:
            return probs[:, 1].astype(np.float32)
        return probs.astype(np.float32)
    return cand.fitted_model.predict(X).astype(np.float32)
