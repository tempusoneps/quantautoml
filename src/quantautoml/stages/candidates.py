"""Helpers that fit and query tuned candidates (shared by ensemble and packaging stages)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from quantautoml.common.types import TaskType
from quantautoml.models.candidates import create_candidate
from quantautoml.models.tuner import TunedCandidate


def unpack_head_params(params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract ``(regime_params, direction_params)`` from nested or legacy flat param dicts."""
    if isinstance(params.get("regime"), dict) and isinstance(params.get("direction"), dict):
        return dict(params["regime"]), dict(params["direction"])
    return dict(params), dict(params)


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
    balance_direction_prior: bool = True,
    regime_feature_idx: Sequence[int] | None = None,
    direction_feature_idx: Sequence[int] | None = None,
) -> list[TunedCandidate]:
    """Fit fresh clones of tuned candidates strictly on ``tr_idx`` for true OOF predictions."""
    oof_list: list[TunedCandidate] = []
    for cand in candidates:
        reg_p, dir_p = unpack_head_params(cand.best_params)
        is_nested = isinstance(cand.best_params.get("regime"), dict) and isinstance(
            cand.best_params.get("direction"), dict
        )
        model = create_candidate(
            name=cand.model_name,
            task_type=task_type,
            params=reg_p if is_nested else cand.best_params,
            random_state=random_state,
            device=device,
            multiclass_mode=multiclass_mode,  # type: ignore[arg-type]
            regime_balance_power=regime_balance_power,
            direction_tier_power=direction_tier_power,
            balance_direction_prior=balance_direction_prior,
            regime_params=reg_p,
            direction_params=dir_p,
            regime_feature_idx=regime_feature_idx,
            direction_feature_idx=direction_feature_idx,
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
