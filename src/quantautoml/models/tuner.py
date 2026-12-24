"""Deep hyperparameter optimization using Optuna Multivariate TPE and Hyperband pruning."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
import optuna
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from quantautoml.common.config import ModelsConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import TaskType
from quantautoml.metrics.ic import calc_ic_sharpe
from quantautoml.models.candidates import BaseGBDCandidate, create_candidate
from quantautoml.models.factorized import compute_direction_sample_weights
from quantautoml.models.tournament import (
    adaptive_child_weight_bounds,
    adaptive_leaf_bounds,
    calc_tail_inversion_penalty,
    fold_subwindow_ics,
)
from quantautoml.models.validation import ExpandingWalkForwardSplitter

optuna.logging.set_verbosity(optuna.logging.WARNING)

_UNLABELED = -1


class TunedCandidate(BaseModel):
    """A candidate model that has been fine-tuned and refitted on the full training set."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    model_name: str
    best_params: dict[str, Any]
    best_score: float
    best_ic_sharpe: float
    complexity_score: float
    fitted_model: BaseGBDCandidate


class TuningResult(BaseModel):
    """Result of deep hyperparameter tuning across all requested candidate models."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    tuned_candidates: list[TunedCandidate]
    study_summaries: dict[str, Any]


def _suggest_tuning_params(
    trial: optuna.Trial, model_name: str, n_samples: int = 1000
) -> dict[str, Any]:
    """Fine-grained regularized parameter suggestion for Bayesian TPE optimization."""
    if model_name == "lightgbm":
        leaf_lo, leaf_hi = adaptive_leaf_bounds(n_samples)
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 47),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", leaf_lo, leaf_hi),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_name == "xgboost":
        cw_lo, cw_hi = adaptive_child_weight_bounds(n_samples)
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", cw_lo, cw_hi),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_name == "catboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "depth": trial.suggest_int("depth", 3, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        }
    raise InvalidDataError(f"Unsupported model for tuning: '{model_name}'")


def _suggest_regime_tuning_params(
    trial: optuna.Trial, model_name: str, n_samples: int = 1000
) -> dict[str, Any]:
    """Wider-capacity parameter suggestion for the barrier-regime head."""
    if model_name == "lightgbm":
        leaf_lo, leaf_hi = adaptive_leaf_bounds(n_samples)
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", leaf_lo, leaf_hi),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_name == "xgboost":
        cw_lo, cw_hi = adaptive_child_weight_bounds(n_samples)
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", cw_lo, cw_hi),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_name == "catboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        }
    raise InvalidDataError(f"Unsupported model for tuning: '{model_name}'")


def _multiclass_logloss(probs: NDArray[np.float32], y_idx: NDArray[np.int32]) -> float:
    """Unweighted multiclass cross-entropy with probabilities clipped to [1e-7, 1 - 1e-7]."""
    if y_idx.size == 0:
        return 0.0
    p_true = np.clip(
        probs[np.arange(len(y_idx)), y_idx].astype(np.float64),
        1e-7,
        1.0 - 1e-7,
    )
    return float(-np.mean(np.log(p_true)))


def _binary_logloss(p1: NDArray[np.float32], y_bin: NDArray[np.int32]) -> float:
    """Binary cross-entropy with probabilities clipped to [1e-7, 1 - 1e-7]."""
    if y_bin.size == 0:
        return 0.0
    p = np.clip(p1.astype(np.float64), 1e-7, 1.0 - 1e-7)
    yb = y_bin.astype(np.float64)
    return float(-np.mean(yb * np.log(p) + (1.0 - yb) * np.log(1.0 - p)))


def _prediction_churn(pred: NDArray[np.float32]) -> float:
    """Scale-invariant lag-1 prediction instability ``clip(1 - corr(z_{t-1}, z_t), 0, 2)``."""
    arr = np.asarray(pred, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3:
        return 0.0
    sd = float(np.std(arr))
    if sd <= 1e-12:
        return 0.0
    z = np.clip((arr - float(np.mean(arr))) / sd, -5.0, 5.0)
    a, b = z[:-1], z[1:]
    da = a - float(np.mean(a))
    db = b - float(np.mean(b))
    denom = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
    if denom <= 1e-12:
        return 0.0
    corr = float(np.dot(da, db) / denom)
    return float(np.clip(1.0 - corr, 0.0, 2.0))


def _directional_asymmetry(
    pred: NDArray[np.float32],
    y: NDArray[np.float32 | np.int32],
    *,
    is_binary_prob: bool = False,
) -> float:
    """Absolute recall/hit-rate gap in ``[0, 1]`` between positive and negative moves."""
    p = np.asarray(pred, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(p) & np.isfinite(yv)
    p, yv = p[ok], yv[ok]
    if p.size < 4:
        return 0.0
    if is_binary_prob:
        pos_mask = yv > 0.5
        neg_mask = ~pos_mask
        if not (np.any(pos_mask) and np.any(neg_mask)):
            return 0.0
        rec_pos = float(np.mean(p[pos_mask] >= 0.5))
        rec_neg = float(np.mean(p[neg_mask] < 0.5))
        return float(abs(rec_pos - rec_neg))
    y_med = float(np.median(yv))
    pos_mask = yv > y_med
    neg_mask = yv < y_med
    if not (np.any(pos_mask) and np.any(neg_mask)):
        return 0.0
    p_med = float(np.median(p))
    hit_pos = float(np.mean(p[pos_mask] > p_med))
    hit_neg = float(np.mean(p[neg_mask] < p_med))
    return float(abs(hit_pos - hit_neg))


def _slice_head_features(
    X: NDArray[np.float32], idx: tuple[int, ...] | None, head_name: str
) -> NDArray[np.float32]:
    if idx is None:
        return X
    n_cols = X.shape[1]
    if not idx or any(i < 0 or i >= n_cols for i in idx):
        raise InvalidDataError(
            f"DeepOptunaTuner {head_name} feature indices {idx} out of bounds for {n_cols} columns"
        )
    return np.ascontiguousarray(X[:, list(idx)], dtype=np.float32)


class DeepOptunaTuner:
    """Deep Bayesian hyperparameter tuner using Multivariate TPE and HyperbandPruner."""

    def __init__(self, cfg: ModelsConfig, task_type: TaskType) -> None:
        if task_type == TaskType.UNSUPERVISED:
            raise InvalidDataError("DeepOptunaTuner cannot be run on UNSUPERVISED tasks")
        self.cfg = cfg
        self.task_type = task_type

    def _tune_dual_head_model(
        self,
        model_name: str,
        idx: int,
        X: NDArray[np.float32],
        y: NDArray[np.float32 | np.int32],
        folds: list[tuple[NDArray[np.int64], NDArray[np.int64]]],
        regime_feature_idx: tuple[int, ...] | None,
        direction_feature_idx: tuple[int, ...] | None,
    ) -> tuple[TunedCandidate, dict[str, Any]]:
        """Run independent Regime (-LogLoss) and Direction (IC Sharpe - a*LL) Optuna studies."""
        X_arr = np.asarray(X, dtype=np.float32)
        X_reg = _slice_head_features(X_arr, regime_feature_idx, "regime")
        X_dir = _slice_head_features(X_arr, direction_feature_idx, "direction")

        n_samples = len(X_arr)
        y_int = np.asarray(y, dtype=np.int32)
        valid_all = y_int != _UNLABELED
        uniq_classes = np.unique(y_int[valid_all])
        n_classes = int(uniq_classes.size)
        mid = (n_classes - 1) // 2

        y_enc_all = np.full(n_samples, _UNLABELED, dtype=np.int32)
        y_enc_all[valid_all] = np.searchsorted(uniq_classes, y_int[valid_all]).astype(np.int32)

        z_all = np.full(n_samples, _UNLABELED, dtype=np.int32)
        z_all[valid_all] = np.abs(y_enc_all[valid_all] - mid).astype(np.int32)
        d_all = (y_enc_all > mid).astype(np.int32)

        n_reg_samples = max(20, int(np.sum(valid_all)))
        n_dir_samples = max(20, int(np.sum(valid_all & (z_all >= 1))))
        uniform_reg_ll = math.log(max(2, mid + 1))

        # --- Study 1: Regime Head (-LogLoss on Bayes-inverted q_obs) ---
        reg_sampler = optuna.samplers.TPESampler(
            multivariate=True,
            seed=self.cfg.random_state + idx * 500,
        )
        reg_pruner = optuna.pruners.HyperbandPruner(
            min_resource=1,
            max_resource=self.cfg.n_wf_folds,
            reduction_factor=3,
        )
        reg_study = optuna.create_study(
            direction="maximize",
            sampler=reg_sampler,
            pruner=reg_pruner,
        )

        def regime_objective(trial: optuna.Trial) -> float:
            reg_params = _suggest_regime_tuning_params(
                trial, model_name, n_samples=n_reg_samples
            )
            comp_reg = create_candidate(
                name=model_name,
                task_type=TaskType.MULTICLASS_CLASSIFICATION,
                params=reg_params,
                random_state=self.cfg.random_state,
                device=self.cfg.device,
                multiclass_mode="flat",
            ).complexity_score()
            fold_lls: list[float] = []
            mean_ll = uniform_reg_ll
            obj_val = -mean_ll - self.cfg.regime_complexity_penalty * comp_reg

            for step, (train_idx, test_idx) in enumerate(folds):
                tr_idx = train_idx[valid_all[train_idx]]
                te_idx = test_idx[valid_all[test_idx]]
                if len(tr_idx) >= 2 and len(te_idx) >= 1:
                    z_tr = z_all[tr_idx]
                    z_te = z_all[te_idx]
                    uniq_z_tr, z_inv_tr = np.unique(z_tr, return_inverse=True)
                    kz = int(uniq_z_tr.size)
                    if kz >= 2:
                        n_obs = float(len(z_inv_tr))
                        counts = np.bincount(z_inv_tr, minlength=kz).astype(np.float64)
                        pi = np.maximum(counts / n_obs, 1e-6)
                        raw_w = np.power(pi, -self.cfg.regime_balance_power)
                        denom = float(np.sum(pi * raw_w))
                        w_per_state = raw_w / max(denom, 1e-12)
                        regime_sw = w_per_state[z_inv_tr].astype(np.float32)
                        inv_w = (1.0 / w_per_state).astype(np.float32)

                        regime_task = (
                            TaskType.BINARY_CLASSIFICATION
                            if kz == 2
                            else TaskType.MULTICLASS_CLASSIFICATION
                        )
                        regime_head = create_candidate(
                            name=model_name,
                            task_type=regime_task,
                            params=reg_params,
                            random_state=self.cfg.random_state,
                            device=self.cfg.device,
                            multiclass_mode="flat",
                        )
                        regime_head.fit(
                            X_reg[tr_idx], z_inv_tr.astype(np.int32), sample_weight=regime_sw
                        )
                        q_tilde = regime_head.predict_proba(X_reg[te_idx]).astype(np.float32)
                        q_adj = np.maximum(q_tilde, np.float32(1e-7)) * inv_w[np.newaxis, :]
                        q_sum = np.sum(q_adj, axis=1, keepdims=True)
                        q_obs = (q_adj / np.maximum(q_sum, np.float32(1e-12))).astype(np.float32)

                        pos = np.searchsorted(uniq_z_tr, z_te)
                        seen = (pos < kz) & (uniq_z_tr[np.minimum(pos, kz - 1)] == z_te)
                        if np.any(seen):
                            fold_lls.append(
                                _multiclass_logloss(q_obs[seen], pos[seen].astype(np.int32))
                            )

                mean_ll = float(np.mean(fold_lls)) if fold_lls else uniform_reg_ll
                obj_val = -mean_ll - self.cfg.regime_complexity_penalty * comp_reg
                trial.report(obj_val, step=step)
                if step >= 1 and trial.should_prune():
                    raise optuna.TrialPruned()

            trial.set_user_attr("mean_logloss", mean_ll)
            trial.set_user_attr("complexity", comp_reg)
            return obj_val

        reg_study.optimize(regime_objective, n_trials=self.cfg.regime_tuning_trials)

        # --- Study 2: Direction Head (IC Sharpe - direction_logloss_weight * delta_LL) ---
        dir_sampler = optuna.samplers.TPESampler(
            multivariate=True,
            seed=self.cfg.random_state + idx * 500 + 250,
        )
        dir_pruner = optuna.pruners.HyperbandPruner(
            min_resource=1,
            max_resource=self.cfg.n_wf_folds,
            reduction_factor=3,
        )
        dir_study = optuna.create_study(
            direction="maximize",
            sampler=dir_sampler,
            pruner=dir_pruner,
        )

        log2 = math.log(2.0)

        def direction_objective(trial: optuna.Trial) -> float:
            dir_params = _suggest_tuning_params(trial, model_name, n_samples=n_dir_samples)
            comp_dir = create_candidate(
                name=model_name,
                task_type=TaskType.BINARY_CLASSIFICATION,
                params=dir_params,
                random_state=self.cfg.random_state + 17,
                device=self.cfg.device,
                multiclass_mode="flat",
            ).complexity_score()
            sub_ics: list[float] = []
            ll_dirs: list[float] = []
            churns: list[float] = []
            asyms: list[float] = []
            tail_invs: list[float] = []
            ic_sharpe_dir = 0.0
            mean_dir_ll = log2
            mean_churn = 0.0
            mean_asym = 0.0
            mean_tail_inv = 0.0
            obj_val = -self.cfg.complexity_penalty * comp_dir

            for step, (train_idx, test_idx) in enumerate(folds):
                tr_dir_idx = train_idx[valid_all[train_idx] & (z_all[train_idx] >= 1)]
                te_dir_idx = test_idx[valid_all[test_idx] & (z_all[test_idx] >= 1)]
                if len(tr_dir_idx) >= 2 and len(te_dir_idx) >= 1:
                    y_dir_tr = d_all[tr_dir_idx]
                    if int(np.unique(y_dir_tr).size) >= 2:
                        z_dir_tr = z_all[tr_dir_idx].astype(np.float64)
                        dir_sw = compute_direction_sample_weights(
                            z_dir_tr,
                            y_dir_tr,
                            self.cfg.direction_tier_power,
                            balance_prior=self.cfg.balance_direction_prior,
                        )
                        direction_head = create_candidate(
                            name=model_name,
                            task_type=TaskType.BINARY_CLASSIFICATION,
                            params=dir_params,
                            random_state=self.cfg.random_state + 17,
                            device=self.cfg.device,
                            multiclass_mode="flat",
                        )
                        direction_head.fit(
                            X_dir[tr_dir_idx], y_dir_tr, sample_weight=dir_sw
                        )
                        p_dir = direction_head.predict_proba(X_dir[te_dir_idx])[:, 1].astype(
                            np.float32
                        )
                        sub_ics.extend(
                            fold_subwindow_ics(
                                p_dir, y[te_dir_idx], ic_window=self.cfg.ic_window
                            )
                        )
                        ll_dirs.append(_binary_logloss(p_dir, d_all[te_dir_idx]))
                        if self.cfg.turnover_penalty > 0.0:
                            p_fold_all = direction_head.predict_proba(X_dir[test_idx])[:, 1].astype(
                                np.float32
                            )
                            churns.append(_prediction_churn(p_fold_all))
                        if self.cfg.symmetry_penalty > 0.0:
                            asyms.append(
                                _directional_asymmetry(p_dir, d_all[te_dir_idx], is_binary_prob=True)
                            )
                        if self.cfg.tail_inversion_penalty > 0.0:
                            tail_invs.append(calc_tail_inversion_penalty(p_dir, y[te_dir_idx]))

                ic_sharpe_dir = (
                    float(calc_ic_sharpe(np.array(sub_ics, dtype=np.float64)))
                    if sub_ics
                    else 0.0
                )
                mean_dir_ll = float(np.mean(ll_dirs)) if ll_dirs else log2
                mean_churn = float(np.mean(churns)) if churns else 0.0
                mean_asym = float(np.mean(asyms)) if asyms else 0.0
                mean_tail_inv = float(np.mean(tail_invs)) if tail_invs else 0.0
                obj_val = (
                    ic_sharpe_dir
                    - self.cfg.direction_logloss_weight * (mean_dir_ll - log2)
                    - self.cfg.complexity_penalty * comp_dir
                    - self.cfg.turnover_penalty * mean_churn
                    - self.cfg.symmetry_penalty * mean_asym
                    - self.cfg.tail_inversion_penalty * mean_tail_inv
                )
                trial.report(obj_val, step=step)
                if step >= 1 and trial.should_prune():
                    raise optuna.TrialPruned()

            trial.set_user_attr("ic_sharpe", ic_sharpe_dir)
            trial.set_user_attr("mean_logloss", mean_dir_ll)
            trial.set_user_attr("complexity", comp_dir)
            trial.set_user_attr("mean_churn", mean_churn)
            trial.set_user_attr("mean_asymmetry", mean_asym)
            trial.set_user_attr("mean_tail_inversion", mean_tail_inv)
            return obj_val

        dir_study.optimize(direction_objective, n_trials=self.cfg.tuning_trials)

        best_reg = dict(reg_study.best_params)
        best_dir = dict(dir_study.best_params)
        best_reg_score = float(reg_study.best_value)
        best_dir_score = float(dir_study.best_value)
        best_reg_ll = float(
            reg_study.best_trial.user_attrs.get("mean_logloss", -best_reg_score)
        )
        best_dir_ic_sharpe = float(dir_study.best_trial.user_attrs.get("ic_sharpe", 0.0))
        best_dir_ll = float(dir_study.best_trial.user_attrs.get("mean_logloss", log2))

        refitted_model = create_candidate(
            name=model_name,
            task_type=self.task_type,
            params=best_dir,
            random_state=self.cfg.random_state,
            device=self.cfg.device,
            multiclass_mode=self.cfg.multiclass_mode,
            regime_balance_power=self.cfg.regime_balance_power,
            direction_tier_power=self.cfg.direction_tier_power,
            balance_direction_prior=self.cfg.balance_direction_prior,
            regime_params=best_reg,
            direction_params=best_dir,
            regime_feature_idx=regime_feature_idx,
            direction_feature_idx=direction_feature_idx,
        )
        refitted_model.fit(X_arr, y)
        final_complexity = refitted_model.complexity_score()

        tuned = TunedCandidate(
            model_name=model_name,
            best_params={"regime": best_reg, "direction": best_dir},
            best_score=best_dir_score,
            best_ic_sharpe=best_dir_ic_sharpe,
            complexity_score=final_complexity,
            fitted_model=refitted_model,
        )

        n_reg_pruned = sum(
            1 for t in reg_study.trials if t.state == optuna.trial.TrialState.PRUNED
        )
        n_dir_pruned = sum(
            1 for t in dir_study.trials if t.state == optuna.trial.TrialState.PRUNED
        )
        summary: dict[str, Any] = {
            "mode": "dual_head",
            "n_trials": len(reg_study.trials) + len(dir_study.trials),
            "n_pruned": n_reg_pruned + n_dir_pruned,
            "best_score": best_dir_score,
            "regime": {
                "n_trials": len(reg_study.trials),
                "n_pruned": n_reg_pruned,
                "best_score": best_reg_score,
                "best_logloss": best_reg_ll,
                "best_params": best_reg,
            },
            "direction": {
                "n_trials": len(dir_study.trials),
                "n_pruned": n_dir_pruned,
                "best_score": best_dir_score,
                "best_ic_sharpe": best_dir_ic_sharpe,
                "best_logloss": best_dir_ll,
                "best_params": best_dir,
            },
        }
        return tuned, summary

    def tune(
        self,
        models_to_tune: list[str],
        X: NDArray[np.float32],
        y: NDArray[np.float32 | np.int32],
        embargo_bars: int = 0,
        *,
        regime_feature_idx: Sequence[int] | None = None,
        direction_feature_idx: Sequence[int] | None = None,
    ) -> TuningResult:
        """Run deep tuning for each model in models_to_tune.

        Evaluates on walk-forward folds, applies Hyperband pruning, and refits the
        best model on the full training segment.
        """
        if not models_to_tune:
            raise InvalidDataError("models_to_tune cannot be empty")

        n_samples = len(X)
        if n_samples < 20:
            raise InvalidDataError(f"Insufficient samples for tuning (got {n_samples})")

        reg_idx_tuple = (
            None if regime_feature_idx is None else tuple(int(i) for i in regime_feature_idx)
        )
        dir_idx_tuple = (
            None
            if direction_feature_idx is None
            else tuple(int(i) for i in direction_feature_idx)
        )

        splitter = ExpandingWalkForwardSplitter(
            n_folds=self.cfg.n_wf_folds,
            min_train_ratio=0.5,
            embargo_bars=embargo_bars,
        )
        folds = list(splitter.split(n_samples))

        use_dual = False
        if (
            self.cfg.tuning_objective == "dual_head"
            and self.task_type == TaskType.MULTICLASS_CLASSIFICATION
            and self.cfg.multiclass_mode == "factorized"
        ):
            y_int = np.asarray(y, dtype=np.int32)
            valid_all = y_int != _UNLABELED
            uniq_classes = (
                np.unique(y_int[valid_all])
                if np.any(valid_all)
                else np.empty(0, dtype=np.int32)
            )
            n_classes = int(uniq_classes.size)
            use_dual = n_classes >= 3 and n_classes % 2 == 1

        tuned_candidates: list[TunedCandidate] = []
        study_summaries: dict[str, Any] = {}

        for idx, model_name in enumerate(models_to_tune):
            if use_dual:
                tuned_cand, summary = self._tune_dual_head_model(
                    model_name,
                    idx,
                    X,
                    y,
                    folds,
                    reg_idx_tuple,
                    dir_idx_tuple,
                )
                tuned_candidates.append(tuned_cand)
                study_summaries[model_name] = summary
                continue

            sampler = optuna.samplers.TPESampler(
                multivariate=True,
                seed=self.cfg.random_state + idx * 500,
            )
            pruner = optuna.pruners.HyperbandPruner(
                min_resource=1,
                max_resource=self.cfg.n_wf_folds,
                reduction_factor=3,
            )
            study = optuna.create_study(
                direction="maximize",
                sampler=sampler,
                pruner=pruner,
            )

            def objective(trial: optuna.Trial) -> float:
                params = _suggest_tuning_params(trial, model_name, n_samples=n_samples)
                complexity = create_candidate(
                    name=model_name,
                    task_type=self.task_type,
                    params=params,
                    random_state=self.cfg.random_state,
                    device=self.cfg.device,
                    multiclass_mode=self.cfg.multiclass_mode,
                    regime_balance_power=self.cfg.regime_balance_power,
                    direction_tier_power=self.cfg.direction_tier_power,
                    regime_feature_idx=reg_idx_tuple,
                    direction_feature_idx=dir_idx_tuple,
                ).complexity_score()
                sub_ics: list[float] = []
                churns: list[float] = []
                asyms: list[float] = []
                tail_invs: list[float] = []
                ic_sharpe = 0.0
                mean_churn = 0.0
                mean_asym = 0.0
                mean_tail_inv = 0.0
                objective_val = -self.cfg.complexity_penalty * complexity

                for step, (train_idx, test_idx) in enumerate(folds):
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
                        regime_feature_idx=reg_idx_tuple,
                        direction_feature_idx=dir_idx_tuple,
                    )
                    candidate.fit(X[train_idx], y[train_idx])
                    pred = candidate.predict(X[test_idx])
                    sub_ics.extend(
                        fold_subwindow_ics(pred, y[test_idx], ic_window=self.cfg.ic_window)
                    )
                    if self.cfg.turnover_penalty > 0.0:
                        churns.append(_prediction_churn(pred))
                    if self.cfg.symmetry_penalty > 0.0:
                        asyms.append(
                            _directional_asymmetry(
                                pred,
                                y[test_idx],
                                is_binary_prob=(self.task_type == TaskType.BINARY_CLASSIFICATION),
                            )
                        )
                    if self.cfg.tail_inversion_penalty > 0.0:
                        y_te_arr = np.asarray(y[test_idx])
                        if np.issubdtype(y_te_arr.dtype, np.integer) and np.any(y_te_arr == _UNLABELED):
                            lbl_m = y_te_arr != _UNLABELED
                            tail_invs.append(
                                calc_tail_inversion_penalty(pred[lbl_m], y_te_arr[lbl_m])
                            )
                        else:
                            tail_invs.append(calc_tail_inversion_penalty(pred, y_te_arr))

                    ic_sharpe = float(calc_ic_sharpe(np.array(sub_ics, dtype=np.float64)))
                    mean_churn = float(np.mean(churns)) if churns else 0.0
                    mean_asym = float(np.mean(asyms)) if asyms else 0.0
                    mean_tail_inv = float(np.mean(tail_invs)) if tail_invs else 0.0
                    objective_val = (
                        ic_sharpe
                        - self.cfg.complexity_penalty * complexity
                        - self.cfg.turnover_penalty * mean_churn
                        - self.cfg.symmetry_penalty * mean_asym
                        - self.cfg.tail_inversion_penalty * mean_tail_inv
                    )
                    # Report intermediate progress on the exact same scale as final objective
                    trial.report(objective_val, step=step)

                    if step >= 1 and trial.should_prune():
                        raise optuna.TrialPruned()

                trial.set_user_attr("ic_sharpe", ic_sharpe)
                trial.set_user_attr("complexity", complexity)
                trial.set_user_attr("mean_churn", mean_churn)
                trial.set_user_attr("mean_asymmetry", mean_asym)
                trial.set_user_attr("mean_tail_inversion", mean_tail_inv)
                return objective_val

            study.optimize(objective, n_trials=self.cfg.tuning_trials)

            best_params = study.best_params
            best_score = float(study.best_value)
            raw_ic_sharpe = float(
                study.best_trial.user_attrs.get("ic_sharpe", best_score)
            )

            # Refit on the full training segment
            refitted_model = create_candidate(
                name=model_name,
                task_type=self.task_type,
                params=best_params,
                random_state=self.cfg.random_state,
                device=self.cfg.device,
                multiclass_mode=self.cfg.multiclass_mode,
                regime_balance_power=self.cfg.regime_balance_power,
                direction_tier_power=self.cfg.direction_tier_power,
                balance_direction_prior=self.cfg.balance_direction_prior,
                regime_feature_idx=reg_idx_tuple,
                direction_feature_idx=dir_idx_tuple,
            )
            refitted_model.fit(X, y)
            final_complexity = refitted_model.complexity_score()

            tuned_candidates.append(
                TunedCandidate(
                    model_name=model_name,
                    best_params=best_params,
                    best_score=best_score,
                    best_ic_sharpe=raw_ic_sharpe,
                    complexity_score=final_complexity,
                    fitted_model=refitted_model,
                )
            )

            n_pruned = len(
                [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
            )
            study_summaries[model_name] = {
                "n_trials": len(study.trials),
                "n_pruned": n_pruned,
                "best_score": best_score,
                "best_params": best_params,
            }

        return TuningResult(
            tuned_candidates=tuned_candidates,
            study_summaries=study_summaries,
        )
