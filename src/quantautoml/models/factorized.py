"""Factorized 2-Head GBDT Candidate: Barrier-Regime Head x Clean Direction Head."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.exceptions import InvalidDataError, ModelError
from quantautoml.common.types import TaskType
from quantautoml.models.candidates import BaseGBDCandidate, create_candidate

_UNLABELED = -1


def compute_direction_sample_weights(
    z_dir: NDArray[np.int32] | NDArray[np.float64],
    y_dir: NDArray[np.int32],
    tier_power: float = 1.0,
    *,
    balance_prior: bool = True,
) -> NDArray[np.float32]:
    """Compute tier-weighted (and optionally per-tier 50/50 prior-balanced) direction weights.

    When ``balance_prior=True``, within each barrier magnitude tier ``z`` containing both positive
    (``y_dir == 1``) and negative (``y_dir == 0``) samples, positive and negative weights are
    rescaled to equal 50/50 mass while preserving relative tier importance ``z ** tier_power``.
    """
    z_f = np.asarray(z_dir, dtype=np.float64)
    if z_f.size == 0:
        return np.empty(0, dtype=np.float32)
    w = np.power(np.maximum(z_f, 1e-6), float(tier_power))
    if balance_prior:
        y_b = np.asarray(y_dir, dtype=np.int32)
        z_int = np.rint(z_f).astype(np.int32)
        for tier in np.unique(z_int):
            t_mask = z_int == tier
            pos_mask = t_mask & (y_b == 1)
            neg_mask = t_mask & (y_b == 0)
            n_pos = int(np.sum(pos_mask))
            n_neg = int(np.sum(neg_mask))
            if n_pos > 0 and n_neg > 0:
                n_tot = float(n_pos + n_neg)
                w[pos_mask] *= 0.5 * n_tot / float(n_pos)
                w[neg_mask] *= 0.5 * n_tot / float(n_neg)
    mean_w = float(np.mean(w))
    return (w / max(mean_w, 1e-12)).astype(np.float32)


def _validate_and_slice(
    X: NDArray[np.float32], idx: tuple[int, ...] | None, head_name: str
) -> NDArray[np.float32]:
    if idx is None:
        return X
    n_cols = X.shape[1]
    if not idx or any(i < 0 or i >= n_cols for i in idx):
        raise InvalidDataError(
            f"FactorizedGBDCandidate {head_name} feature indices {idx} out of bounds for {n_cols} columns"
        )
    return np.ascontiguousarray(X[:, list(idx)], dtype=np.float32)


class FactorizedGBDCandidate(BaseGBDCandidate):
    """Wraps any base GBDT family into a 2-head factorized multiclass model.

    For odd C = 2M + 1 >= 3 classes centered at m = (C - 1) // 2:
      - ``regime_head_`` predicts barrier-regime state z = |y_enc - m| in {0..M} with
        power-balanced sample weights w_z ~ pi_z^(-alpha) and exact Bayes prior-shift
        inversion at inference (q_hat_z ~ q_tilde_z / w_z).
      - ``direction_head_`` predicts clean binary direction d = I(y_enc > m) on the
        non-neutral subset {z >= 1} with tier weights w_dir ~ z^gamma.

    Automatically falls back to a standard flat base candidate (``is_factorized_ = False``)
    when the task is binary, C is even, or a fold lacks regime/direction support.
    """

    def __init__(
        self,
        base_name: str,
        task_type: TaskType,
        params: dict[str, Any] | None = None,
        random_state: int = 42,
        device: str = "cpu",
        *,
        regime_balance_power: float = 0.5,
        direction_tier_power: float = 1.0,
        balance_direction_prior: bool = True,
        regime_params: dict[str, Any] | None = None,
        direction_params: dict[str, Any] | None = None,
        regime_feature_idx: Sequence[int] | None = None,
        direction_feature_idx: Sequence[int] | None = None,
    ) -> None:
        self.name = base_name
        super().__init__(
            task_type=task_type,
            params=params,
            random_state=random_state,
            device=device,
        )
        self.regime_balance_power = float(regime_balance_power)
        self.direction_tier_power = float(direction_tier_power)
        self.balance_direction_prior = bool(balance_direction_prior)
        self.regime_params_: dict[str, Any] = dict(
            regime_params if regime_params is not None else self.params
        )
        self.direction_params_: dict[str, Any] = dict(
            direction_params if direction_params is not None else self.params
        )
        self.regime_feature_idx_: tuple[int, ...] | None = (
            None if regime_feature_idx is None else tuple(int(i) for i in regime_feature_idx)
        )
        self.direction_feature_idx_: tuple[int, ...] | None = (
            None
            if direction_feature_idx is None
            else tuple(int(i) for i in direction_feature_idx)
        )
        self.is_factorized_: bool = False
        self.regime_head_: BaseGBDCandidate | None = None
        self.direction_head_: BaseGBDCandidate | None = None
        self.flat_head_: BaseGBDCandidate | None = None
        self.regime_states_: list[int] = []
        self.inv_regime_weights_: NDArray[np.float32] = np.empty(0, dtype=np.float32)

    def _fit_flat_fallback(
        self,
        X_arr: NDArray[np.float32],
        y_raw: NDArray[np.int32],
        sample_weight: NDArray[np.float32] | None,
    ) -> Self:
        flat = create_candidate(
            self.name,
            self.task_type,
            params=self.params,
            random_state=self.random_state,
            device=self.device,
            multiclass_mode="flat",
        )
        flat.fit(X_arr, y_raw, sample_weight=sample_weight)
        self.is_factorized_ = False
        self.flat_head_ = flat
        self.estimator_ = flat.estimator_
        self.classes_ = flat.classes_
        self.regime_head_ = None
        self.direction_head_ = None
        self.regime_states_ = []
        self.inv_regime_weights_ = np.empty(0, dtype=np.float32)
        return self

    def fit(
        self,
        X: NDArray[np.float32],
        y: NDArray[np.float32 | np.int32],
        sample_weight: NDArray[np.float32] | None = None,
    ) -> Self:
        X_arr = np.asarray(X, dtype=np.float32)
        y_int = np.asarray(y, dtype=np.int32)
        valid = y_int != _UNLABELED
        if not np.all(valid):
            X_arr = X_arr[valid]
            y_int = y_int[valid]
            if sample_weight is not None:
                sample_weight = np.asarray(sample_weight, dtype=np.float32)[valid]

        y_enc = self._encode_labels(y_int)
        assert self.classes_ is not None
        n_classes = int(len(self.classes_))

        if (
            self.task_type != TaskType.MULTICLASS_CLASSIFICATION
            or n_classes < 3
            or n_classes % 2 == 0
        ):
            return self._fit_flat_fallback(X_arr, y_int, sample_weight)

        mid = (n_classes - 1) // 2
        z_raw = np.abs(y_enc - mid).astype(np.int32)
        uniq_z, z_inv = np.unique(z_raw, return_inverse=True)
        kz = int(uniq_z.size)
        dir_mask = z_raw >= 1
        y_dir_all = (y_enc > mid).astype(np.int32)
        if kz < 2 or int(dir_mask.sum()) < 2 or int(np.unique(y_dir_all[dir_mask]).size) < 2:
            return self._fit_flat_fallback(X_arr, y_int, sample_weight)

        # Validate & slice per-head feature subsets before fitting either head
        X_reg = _validate_and_slice(X_arr, self.regime_feature_idx_, "regime")
        X_dir = _validate_and_slice(X_arr[dir_mask], self.direction_feature_idx_, "direction")

        # 1. Regime Head on observed states 0..kz-1 (BINARY when kz == 2, MULTICLASS when kz >= 3)
        n_obs = float(len(z_inv))
        counts = np.bincount(z_inv, minlength=kz).astype(np.float64)
        pi = np.maximum(counts / n_obs, 1e-6)
        raw_w = np.power(pi, -self.regime_balance_power)
        denom = float(np.sum(pi * raw_w))
        w_per_state = raw_w / max(denom, 1e-12)
        regime_sw = w_per_state[z_inv].astype(np.float32)
        if sample_weight is not None:
            regime_sw = (regime_sw * np.asarray(sample_weight, dtype=np.float32)).astype(
                np.float32
            )

        regime_task = (
            TaskType.BINARY_CLASSIFICATION if kz == 2 else TaskType.MULTICLASS_CLASSIFICATION
        )
        regime_head = create_candidate(
            self.name,
            regime_task,
            params=self.regime_params_,
            random_state=self.random_state,
            device=self.device,
            multiclass_mode="flat",
        )
        regime_head.fit(X_reg, z_inv.astype(np.int32), sample_weight=regime_sw)

        # 2. Clean Direction Head on non-neutral subset {z >= 1}
        y_dir = y_dir_all[dir_mask]
        z_dir = z_raw[dir_mask].astype(np.float64)
        dir_sw = compute_direction_sample_weights(
            z_dir,
            y_dir,
            self.direction_tier_power,
            balance_prior=self.balance_direction_prior,
        )
        if sample_weight is not None:
            dir_sw = (dir_sw * np.asarray(sample_weight, dtype=np.float32)[dir_mask]).astype(
                np.float32
            )

        direction_head = create_candidate(
            self.name,
            TaskType.BINARY_CLASSIFICATION,
            params=self.direction_params_,
            random_state=self.random_state + 17,
            device=self.device,
            multiclass_mode="flat",
        )
        direction_head.fit(X_dir, y_dir, sample_weight=dir_sw)

        self.is_factorized_ = True
        self.regime_head_ = regime_head
        self.direction_head_ = direction_head
        self.flat_head_ = None
        self.estimator_ = regime_head.estimator_
        self.regime_states_ = [int(s) for s in uniq_z.tolist()]
        self.inv_regime_weights_ = (1.0 / w_per_state).astype(np.float32)
        return self

    def predict_proba(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        if not self.is_factorized_:
            if self.flat_head_ is None:
                raise ModelError(f"Candidate '{self.name}' has not been fitted yet")
            return self.flat_head_.predict_proba(X)

        if self.regime_head_ is None or self.direction_head_ is None or self.classes_ is None:
            raise ModelError(f"Factorized candidate '{self.name}' has not been fitted yet")

        X_arr = np.asarray(X, dtype=np.float32)
        X_reg = _validate_and_slice(X_arr, self.regime_feature_idx_, "regime")
        X_dir = _validate_and_slice(X_arr, self.direction_feature_idx_, "direction")
        q_tilde = self.regime_head_.predict_proba(X_reg).astype(np.float32)
        q_adj = np.maximum(q_tilde, np.float32(1e-7)) * self.inv_regime_weights_[np.newaxis, :]
        q_sum = np.sum(q_adj, axis=1, keepdims=True)
        q_obs = (q_adj / np.maximum(q_sum, np.float32(1e-12))).astype(np.float32)

        d_pos = self.direction_head_.predict_proba(X_dir)[:, 1].astype(np.float32)
        d_neg = (np.float32(1.0) - d_pos).astype(np.float32)

        n_samples = X_arr.shape[0]
        n_classes = int(len(self.classes_))
        mid = (n_classes - 1) // 2
        out = np.zeros((n_samples, n_classes), dtype=np.float32)
        for u, state in enumerate(self.regime_states_):
            q_s = q_obs[:, u]
            if state == 0:
                out[:, mid] = q_s
            else:
                out[:, mid - state] = (q_s * d_neg).astype(np.float32)
                out[:, mid + state] = (q_s * d_pos).astype(np.float32)
        return out

    def complexity_score(self) -> float:
        reg = create_candidate(
            self.name,
            self.task_type,
            params=self.regime_params_,
            random_state=self.random_state,
            device=self.device,
            multiclass_mode="flat",
        )
        direction = create_candidate(
            self.name,
            self.task_type,
            params=self.direction_params_,
            random_state=self.random_state,
            device=self.device,
            multiclass_mode="flat",
        )
        return 0.5 * (reg.complexity_score() + direction.complexity_score())
