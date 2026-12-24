"""Walk-forward GBDT tournament with uniform budget and random sampling."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
import optuna
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from quantautoml.common.config import ModelsConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import TaskType
from quantautoml.metrics.ic import calc_ic_sharpe, calc_rank_ic, calc_rolling_ic
from quantautoml.models.candidates import create_candidate
from quantautoml.models.validation import ExpandingWalkForwardSplitter

optuna.logging.set_verbosity(optuna.logging.WARNING)

_MIN_FOLD_FOR_SUBWINDOWS = 40
_MIN_SUBWINDOW = 20
_MAX_SUBWINDOW = 500


def calc_tail_inversion_penalty(
    pred: NDArray[np.float32],
    y: NDArray[np.float32 | np.int32],
) -> float:
    """Scale-invariant penalty for extreme-tail monotonicity inversion (D9 < D7-D8 or D0 > D1-D2).

    Detects overfit leaf pockets at the extreme prediction deciles where the strongest predictions
    underperform adjacent high-conviction deciles. Returns ``0.0`` when monotonic or sample size < 50.
    """
    p = np.asarray(pred, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(yv)
    p, yv = p[ok], yv[ok]
    n = int(p.size)
    if n < 50:
        return 0.0
    sd_p = float(np.std(p))
    sd_y = float(np.std(yv))
    if not (np.isfinite(sd_p) and np.isfinite(sd_y)) or sd_p <= 1e-12 or sd_y <= 1e-12:
        return 0.0
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    top = yv[ranks >= 0.90]
    upper = yv[(ranks >= 0.70) & (ranks < 0.90)]
    lower = yv[(ranks >= 0.10) & (ranks < 0.30)]
    bot = yv[ranks < 0.10]
    if top.size < 3 or upper.size < 3 or lower.size < 3 or bot.size < 3:
        return 0.0
    inv_hi = max(0.0, (float(np.mean(upper)) - float(np.mean(top))) / sd_y)
    inv_lo = max(0.0, (float(np.mean(bot)) - float(np.mean(lower))) / sd_y)
    return float(min(inv_hi + inv_lo, 4.0))


def fold_subwindow_ics(
    pred: NDArray[np.float32],
    y_fold: NDArray[np.float32 | np.int32],
    *,
    ic_window: int | None = None,
) -> list[float]:
    """Compute non-overlapping sub-window Rank ICs within a fold test block.

    Provides enough observations for stable ``calc_ic_sharpe`` estimation instead of
    dividing by ``std()`` of only 2-5 fold-level scalars. Scales up to 500 bars on
    long intraday series (or respects ``ic_window`` clamped to ``n // 4``) to prevent
    short-window Simpson's Paradox. Falls back to the single fold Rank IC when the
    fold test block is too short (< 40 rows) or yields fewer than 2 valid windows.
    """
    if ic_window is not None and ic_window < 3:
        raise InvalidDataError(f"ic_window must be >= 3, got {ic_window}")
    n = len(y_fold)
    if n >= _MIN_FOLD_FOR_SUBWINDOWS:
        if ic_window is not None:
            sub_w = min(ic_window, max(_MIN_SUBWINDOW, n // 4))
        else:
            sub_w = max(_MIN_SUBWINDOW, min(_MAX_SUBWINDOW, n // 4))
        if n // sub_w >= 2:
            roll = calc_rolling_ic(pred, y_fold, window=sub_w)
            valid = roll[~np.isnan(roll)]
            if valid.size >= 2:
                return [float(v) for v in valid]
    return [float(calc_rank_ic(pred, y_fold)[0])]


class TrialScore(BaseModel):
    """Result of a single tournament trial evaluated over walk-forward folds."""

    model_config = ConfigDict(frozen=True)

    trial_id: int
    model_name: str
    params: dict[str, Any]
    fold_ics: list[float]
    mean_ic: float
    ic_sharpe: float
    mean_logloss: float | None = None


class TournamentResult(BaseModel):
    """Aggregated tournament results across all candidate models and trials."""

    model_config = ConfigDict(frozen=True)

    rankings: list[TrialScore]
    best_per_model: dict[str, TrialScore]
    oof_predictions: dict[str, list[float]]
    test_indices: list[int]
    fold_test_lens: list[int] = Field(default_factory=list)


def adaptive_leaf_bounds(n_samples: int) -> tuple[int, int]:
    """Sample-size-aware LightGBM ``min_child_samples`` bounds (prevents tiny overfit leaves)."""
    lo = max(10, n_samples // 1000)
    hi = max(30, min(300, n_samples // 200))
    return (lo, max(lo, hi))


def adaptive_child_weight_bounds(n_samples: int) -> tuple[int, int]:
    """Sample-size-aware XGBoost ``min_child_weight`` bounds."""
    lo = max(2, n_samples // 5000)
    hi = max(15, min(60, n_samples // 1000))
    return (lo, max(lo, hi))


def _sample_params(trial: optuna.Trial, model_name: str, n_samples: int = 1000) -> dict[str, Any]:
    """Sample balanced, regularized hyperparameters using Optuna trial suggestions."""
    if model_name == "lightgbm":
        leaf_lo, leaf_hi = adaptive_leaf_bounds(n_samples)
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [50, 100, 150, 250]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 47),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_samples": trial.suggest_int("min_child_samples", leaf_lo, leaf_hi),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_name == "xgboost":
        cw_lo, cw_hi = adaptive_child_weight_bounds(n_samples)
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [50, 100, 150, 250]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_int("min_child_weight", cw_lo, cw_hi),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_name == "catboost":
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [50, 100, 150, 250]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "depth": trial.suggest_int("depth", 3, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        }
    raise InvalidDataError(f"Unsupported model for sampling: '{model_name}'")


class ModelTournament:
    """Executes a fair budget tournament between GBDT models on Walk-Forward folds."""

    def __init__(self, cfg: ModelsConfig, task_type: TaskType) -> None:
        if task_type == TaskType.UNSUPERVISED:
            raise InvalidDataError("ModelTournament cannot be run on UNSUPERVISED tasks")
        self.cfg = cfg
        self.task_type = task_type

    def run(
        self,
        X: NDArray[np.float32],
        y: NDArray[np.float32 | np.int32],
        embargo_bars: int = 0,
        *,
        regime_feature_idx: Sequence[int] | None = None,
        direction_feature_idx: Sequence[int] | None = None,
    ) -> TournamentResult:
        """Run tournament across enabled models on X and y.

        X and y must belong strictly to the training segment.
        """
        n_samples = len(X)
        if n_samples < 20:
            raise InvalidDataError(f"Insufficient samples for tournament (got {n_samples})")

        splitter = ExpandingWalkForwardSplitter(
            n_folds=self.cfg.n_wf_folds,
            min_train_ratio=0.5,
            embargo_bars=embargo_bars,
        )
        folds = list(splitter.split(n_samples))

        # Collect concatenated test indices and fold lengths
        test_indices = [int(idx) for _, t_idx in folds for idx in t_idx]
        fold_test_lens = [len(t_idx) for _, t_idx in folds]

        use_dual_logloss = (
            self.cfg.tuning_objective == "dual_head"
            and self.task_type == TaskType.MULTICLASS_CLASSIFICATION
        )
        y_int_all = np.asarray(y, dtype=np.int32)
        y_labeled = y_int_all[y_int_all != -1] if np.any(y_int_all != -1) else y_int_all
        n_classes = max(2, int(len(np.unique(y_labeled))))
        log_n_classes = math.log(n_classes)

        rankings: list[TrialScore] = []
        best_per_model: dict[str, TrialScore] = {}
        oof_predictions: dict[str, list[float]] = {}
        trial_obj_map: dict[int, float] = {}

        global_trial_id = 0

        for model_idx, model_name in enumerate(self.cfg.enabled_models):
            sampler = optuna.samplers.RandomSampler(
                seed=self.cfg.random_state + model_idx * 1000
            )
            study = optuna.create_study(direction="maximize", sampler=sampler)

            model_trial_scores: list[TrialScore] = []
            trial_oof_map: dict[int, list[float]] = {}

            def objective(trial: optuna.Trial) -> float:
                nonlocal global_trial_id
                params = _sample_params(trial, model_name, n_samples=n_samples)

                fold_ics: list[float] = []
                sub_ics: list[float] = []
                fold_loglosses: list[float] = []
                fold_tail_invs: list[float] = []
                oof_preds_list: list[float] = []

                for train_idx, test_idx in folds:
                    candidate = create_candidate(
                        name=model_name,
                        task_type=self.task_type,
                        params=params,
                        random_state=self.cfg.random_state,
                        device=self.cfg.device,
                        multiclass_mode=self.cfg.multiclass_mode,
                        regime_balance_power=self.cfg.regime_balance_power,
                        direction_tier_power=self.cfg.direction_tier_power,
                        balance_direction_prior=self.cfg.balance_direction_prior,
                        regime_feature_idx=regime_feature_idx,
                        direction_feature_idx=direction_feature_idx,
                    )
                    candidate.fit(X[train_idx], y[train_idx])
                    if use_dual_logloss:
                        probs = candidate.predict_proba(X[test_idx])
                        assert candidate.classes_ is not None
                        classes = candidate.classes_
                        pred = (probs @ classes.astype(np.float32)).astype(np.float32)
                        y_te = np.asarray(y[test_idx], dtype=np.int32)
                        pos = np.searchsorted(classes, y_te)
                        valid = (pos < len(classes)) & (
                            classes[np.minimum(pos, len(classes) - 1)] == y_te
                        )
                        if np.any(valid):
                            p_true = np.clip(
                                probs[valid, pos[valid]].astype(np.float64), 1e-7, 1.0 - 1e-7
                            )
                            fold_loglosses.append(float(-np.mean(np.log(p_true))))
                    else:
                        pred = candidate.predict(X[test_idx])
                    oof_preds_list.extend(pred.tolist())

                    ic = calc_rank_ic(pred, y[test_idx])[0]
                    fold_ics.append(float(ic))
                    sub_ics.extend(
                        fold_subwindow_ics(pred, y[test_idx], ic_window=self.cfg.ic_window)
                    )
                    if self.cfg.tail_inversion_penalty > 0.0:
                        y_te_arr = np.asarray(y[test_idx])
                        if np.issubdtype(y_te_arr.dtype, np.integer) and np.any(y_te_arr == -1):
                            lbl_m = y_te_arr != -1
                            fold_tail_invs.append(
                                calc_tail_inversion_penalty(pred[lbl_m], y_te_arr[lbl_m])
                            )
                        else:
                            fold_tail_invs.append(calc_tail_inversion_penalty(pred, y_te_arr))

                mean_ic = float(np.mean(fold_ics))
                sharpe = float(calc_ic_sharpe(np.array(sub_ics, dtype=np.float64)))
                mean_logloss: float | None = None
                obj_value = sharpe
                if use_dual_logloss and fold_loglosses:
                    mean_logloss = float(np.mean(fold_loglosses))
                    obj_value = sharpe - self.cfg.tournament_logloss_weight * (
                        mean_logloss - log_n_classes
                    )
                if self.cfg.tail_inversion_penalty > 0.0 and fold_tail_invs:
                    obj_value -= self.cfg.tail_inversion_penalty * float(np.mean(fold_tail_invs))

                score = TrialScore(
                    trial_id=global_trial_id,
                    model_name=model_name,
                    params=params,
                    fold_ics=fold_ics,
                    mean_ic=mean_ic,
                    ic_sharpe=sharpe,
                    mean_logloss=mean_logloss,
                )
                model_trial_scores.append(score)
                trial_oof_map[global_trial_id] = oof_preds_list
                trial_obj_map[global_trial_id] = obj_value
                global_trial_id += 1
                return obj_value

            study.optimize(objective, n_trials=self.cfg.tournament_trials)

            # Sort this model's trials
            model_trial_scores.sort(
                key=lambda s: (trial_obj_map[s.trial_id], s.mean_ic), reverse=True
            )
            best_trial = model_trial_scores[0]
            best_per_model[model_name] = best_trial
            oof_predictions[model_name] = trial_oof_map[best_trial.trial_id]

            rankings.extend(model_trial_scores)

        # Global rankings sorted descending
        rankings.sort(key=lambda s: (trial_obj_map[s.trial_id], s.mean_ic), reverse=True)

        return TournamentResult(
            rankings=rankings,
            best_per_model=best_per_model,
            oof_predictions=oof_predictions,
            test_indices=test_indices,
            fold_test_lens=fold_test_lens,
        )
