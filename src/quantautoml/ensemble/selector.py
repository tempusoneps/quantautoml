"""Nonparametric ensemble selection (Equal Weights 1/K vs Best Single with hurdle gate)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from quantautoml.common.config import EnsembleConfig
from quantautoml.metrics.ic import calc_ic_sharpe, calc_rank_ic, calc_rolling_ic


class EnsembleWeightsResult(BaseModel):
    """Result contract of nonparametric ensemble selection and hurdle evaluation."""

    model_config = ConfigDict(frozen=True)

    weights: list[float]
    is_ensemble_accepted: bool
    ensemble_ic_sharpe: float
    best_single_ic_sharpe: float
    equal_weights_ic_sharpe: float
    hurdle_ratio_achieved: float
    fallback_reason: str | None = None
    ic_window_used: int = 0
    single_model_scores: list[float] = Field(default_factory=list)
    overall_rank_ic: float = 0.0


def _resolve_ic_window(n: int, ic_window: int | None) -> int:
    """Resolve rolling IC window length for ``n`` observations."""
    if ic_window is not None:
        if ic_window < 3:
            raise ValueError(f"ic_window must be >= 3, got {ic_window}")
        w = min(ic_window, max(10, n // 4))
    else:
        w = max(10, min(500, n // 10))
    if n // w < 2:
        w = max(3, n // 2)
    return int(w)


def _calc_series_ic_sharpe(
    pred: NDArray[np.float32],
    target: NDArray[np.float32 | np.int32],
    *,
    ic_window: int | None = None,
) -> float:
    """Evaluate rolling IC Sharpe, falling back to Rank IC only on degenerate slices."""
    window = _resolve_ic_window(len(pred), ic_window)
    ic_series = calc_rolling_ic(pred, target, window=window)
    valid = ic_series[~np.isnan(ic_series)]
    if valid.size < 2 or np.ptp(valid) == 0.0 or float(np.std(valid, ddof=1)) <= 1e-12:
        return float(calc_rank_ic(pred, target)[0])
    score = calc_ic_sharpe(ic_series)
    if np.isnan(score):
        return float(calc_rank_ic(pred, target)[0])
    return float(score)


class SimpleEnsembleSelector:
    """Select between nonparametric Equal Weights (1/K) and Best Single on Cal-A.

    Accepts Equal Weights only when its rolling IC Sharpe exceeds Best Single by at
    least ``cfg.hurdle_ratio`` (default +5%); otherwise falls back to Best Single.
    """

    def __init__(self, cfg: EnsembleConfig) -> None:
        self.cfg = cfg

    def fit(
        self,
        predictions: NDArray[np.float32],
        y_true: NDArray[np.float32 | np.int32],
        single_model_scores: list[float] | None = None,
    ) -> EnsembleWeightsResult:
        preds = np.asarray(predictions, dtype=np.float32)
        target = np.asarray(y_true, dtype=np.float32)

        if preds.ndim != 2:
            raise ValueError(f"predictions must be 2D, got ndim={preds.ndim}.")
        if preds.shape[0] == 0 or preds.shape[1] == 0 or target.shape[0] == 0:
            raise ValueError("Input predictions or target cannot be empty.")
        if preds.shape[0] != target.shape[0]:
            raise ValueError(
                f"Shape mismatch: predictions has {preds.shape[0]} rows but target has {target.shape[0]} rows."
            )

        n_samples, n_models = preds.shape
        ic_window_used = _resolve_ic_window(n_samples, self.cfg.ic_window)

        if n_models == 1:
            single_score = (
                float(single_model_scores[0])
                if single_model_scores is not None and len(single_model_scores) == 1
                else _calc_series_ic_sharpe(preds[:, 0], target, ic_window=self.cfg.ic_window)
            )
            overall_ic = float(calc_rank_ic(preds[:, 0], target)[0])
            return EnsembleWeightsResult(
                weights=[1.0],
                is_ensemble_accepted=True,
                ensemble_ic_sharpe=single_score,
                best_single_ic_sharpe=single_score,
                equal_weights_ic_sharpe=single_score,
                hurdle_ratio_achieved=0.0,
                fallback_reason=None,
                ic_window_used=ic_window_used,
                single_model_scores=[single_score],
                overall_rank_ic=overall_ic,
            )

        if single_model_scores is not None and len(single_model_scores) == n_models:
            single_scores = [float(s) for s in single_model_scores]
        else:
            single_scores = [
                _calc_series_ic_sharpe(preds[:, k], target, ic_window=self.cfg.ic_window)
                for k in range(n_models)
            ]

        best_single_score = max(single_scores)
        best_single_idx = int(np.argmax(single_scores))

        equal_w = np.full(n_models, 1.0 / n_models, dtype=np.float32)
        equal_pred = (preds @ equal_w).astype(np.float32)
        equal_score = _calc_series_ic_sharpe(equal_pred, target, ic_window=self.cfg.ic_window)

        if best_single_score > 1e-6:
            hurdle_achieved = (equal_score - best_single_score) / abs(best_single_score)
        else:
            hurdle_achieved = equal_score - best_single_score

        if hurdle_achieved >= self.cfg.hurdle_ratio:
            is_accepted = True
            final_weights = [float(x) for x in equal_w]
            fallback_reason = None
        else:
            is_accepted = False
            fb_w = np.zeros(n_models, dtype=np.float32)
            fb_w[best_single_idx] = 1.0
            final_weights = [float(x) for x in fb_w]
            fallback_reason = (
                f"Equal-weight ensemble did not beat Single Best Model by "
                f"+{self.cfg.hurdle_ratio * 100:.0f}% IC Sharpe."
            )

        final_pred = (preds @ np.asarray(final_weights, dtype=np.float32)).astype(np.float32)
        overall_ic = float(calc_rank_ic(final_pred, target)[0])

        return EnsembleWeightsResult(
            weights=final_weights,
            is_ensemble_accepted=is_accepted,
            ensemble_ic_sharpe=equal_score if is_accepted else best_single_score,
            best_single_ic_sharpe=best_single_score,
            equal_weights_ic_sharpe=equal_score,
            hurdle_ratio_achieved=float(hurdle_achieved),
            fallback_reason=fallback_reason,
            ic_window_used=ic_window_used,
            single_model_scores=single_scores,
            overall_rank_ic=overall_ic,
        )
