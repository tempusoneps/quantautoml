"""Temperature Scaling Probability Calibration with Strict Rank Invariance."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp
from scipy.stats import spearmanr

from quantautoml.common.exceptions import CalibrationError
from quantautoml.common.types import TaskType
from quantautoml.metrics.calibration import calc_ece

_UNLABELED = -1


def _macro_f1_bal_acc_acc(
    y_true: NDArray[np.int32], y_pred: NDArray[np.int32], n_classes: int
) -> tuple[float, float, float]:
    """Compute (macro_f1, balanced_accuracy, accuracy) on integer indices 0..C-1."""
    n = int(y_true.size)
    if n == 0:
        return 0.0, 0.0, 0.0
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    acc = float(np.trace(cm) / n)
    f1s: list[float] = []
    recalls: list[float] = []
    for c in range(n_classes):
        tp = int(cm[c, c])
        supp = int(cm[c, :].sum())
        pred_cnt = int(cm[:, c].sum())
        prec = tp / pred_cnt if pred_cnt > 0 else 0.0
        rec = tp / supp if supp > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        f1s.append(f1)
        if supp > 0:
            recalls.append(rec)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    bal_acc = float(np.mean(recalls)) if recalls else 0.0
    return macro_f1, bal_acc, acc


def tune_prior_power_multipliers(
    probs_cal: NDArray[np.float32],
    y_cal: NDArray[np.int32 | np.float32],
    y_train: NDArray[np.int32 | np.float32],
    *,
    max_accuracy_drop: float = 0.02,
) -> tuple[list[float], float]:
    """Tune deterministic prior-power multipliers m_c(beta) ~ pi_c^(-beta) on Cal-B.

    Only affects hard class decoding (predict_class), leaving predict_proba and Rank IC
    strictly untouched.
    """
    probs = np.asarray(probs_cal, dtype=np.float32)
    if probs.ndim != 2 or probs.shape[1] < 3:
        c = 1 if probs.ndim < 2 else probs.shape[1]
        return [1.0] * c, 0.0
    n_classes = int(probs.shape[1])

    yt_tr = np.asarray(y_train, dtype=np.int32).ravel()
    yt_tr = yt_tr[yt_tr >= 0]
    if yt_tr.size == 0:
        return [1.0] * n_classes, 0.0
    counts = np.array([int(np.sum(yt_tr == c)) for c in range(n_classes)], dtype=np.float64)
    pi = np.maximum(counts / float(yt_tr.size), 1e-6)

    yc_all = np.asarray(y_cal, dtype=np.int32).ravel()
    valid = (yc_all >= 0) & (yc_all < n_classes)
    if not np.any(valid):
        return [1.0] * n_classes, 0.0
    p_val = probs[valid]
    y_val = yc_all[valid]

    pred0 = np.argmax(p_val, axis=1).astype(np.int32)
    mf1_0, ba_0, acc_0 = _macro_f1_bal_acc_acc(y_val, pred0, n_classes)
    best_obj = 0.5 * mf1_0 + 0.5 * ba_0
    best_beta = 0.0
    best_mult = np.ones(n_classes, dtype=np.float64)

    for step in range(1, 21):
        beta = round(step * 0.05, 2)
        raw_m = np.power(pi, -beta)
        mult = raw_m / float(np.max(raw_m))
        pred_b = np.argmax(p_val * mult.astype(np.float32)[np.newaxis, :], axis=1).astype(np.int32)
        mf1, ba, acc = _macro_f1_bal_acc_acc(y_val, pred_b, n_classes)
        obj = 0.5 * mf1 + 0.5 * ba
        if acc >= acc_0 - max_accuracy_drop - 1e-12 and obj > best_obj + 1e-12:
            best_obj = obj
            best_beta = beta
            best_mult = mult

    return [float(x) for x in best_mult.tolist()], float(best_beta)


class CalibrationResult(BaseModel):
    """Result of probability calibration."""

    model_config = ConfigDict(frozen=True)

    temperature: float
    uncalibrated_ece: float
    calibrated_ece: float
    rank_ic_preserved: bool
    method: str = "temperature_scaling"
    class_multipliers: list[float] = Field(default_factory=list)
    prior_power_beta: float = 0.0


class TemperatureCalibrator:
    """Probability calibration via Temperature Scaling.

    Guarantees 100% preservation of ranking order (Rank Invariance) because
    scalar division T > 0 on log-odds is a strictly monotonic transformation.

    Parameters
    ----------
    task_type : TaskType, default=TaskType.BINARY
        Type of classification task.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(
        self,
        task_type: TaskType = TaskType.BINARY_CLASSIFICATION,
        random_state: int = 42,
        max_ece_threshold: float | None = None,
        min_temperature: float = 0.01,
    ) -> None:
        if min_temperature <= 0.0 or min_temperature > 1.0:
            raise ValueError("min_temperature must be in (0.0, 1.0]")
        self.task_type = task_type
        self.random_state = int(random_state)
        self.max_ece_threshold = max_ece_threshold
        self.min_temperature = float(min_temperature)
        self.temperature_: float = 1.0
        self.result_: CalibrationResult | None = None

    def fit(
        self,
        logits_or_probs: NDArray[np.float32],
        y_true: NDArray[np.int32 | np.float32],
    ) -> Self:
        """Fit optimal temperature scalar T > 0 on Cal-B (chronologically after Ensemble).

        Parameters
        ----------
        logits_or_probs : NDArray[np.float32]
            1D array of probabilities (or logits) for binary, or 2D array of shape (N, C).
        y_true : NDArray[np.int32 | np.float32]
            1D array of ground truth class labels.
        """
        arr = np.asarray(logits_or_probs, dtype=np.float32)
        target = np.asarray(y_true, dtype=np.int32)

        if arr.size == 0 or target.size == 0:
            raise ValueError("Input logits/probs or target cannot be empty.")
        if arr.shape[0] != target.shape[0]:
            raise ValueError(
                f"Shape mismatch: logits_or_probs has {arr.shape[0]} rows but target has {target.shape[0]}."
            )

        valid_mask = target.ravel() != _UNLABELED
        if not np.all(valid_mask):
            arr = arr[valid_mask]
            target = target.ravel()[valid_mask]
            if arr.shape[0] == 0:
                raise ValueError("No labeled rows remaining for TemperatureCalibrator.fit().")

        n_samples = arr.shape[0]
        nll_fn = None

        if (
            self.task_type == TaskType.BINARY_CLASSIFICATION
            or arr.ndim == 1
            or (arr.ndim == 2 and arr.shape[1] == 1)
        ):
            p = arr.ravel()
            p_safe = np.clip(p, 1e-7, 1.0 - 1e-7)
            z = np.log(p_safe / (1.0 - p_safe))
            y_bin = target.ravel()

            def nll_binary(t: float) -> float:
                if t <= 0:
                    return 1e9
                p_cal = expit(z / t)
                p_cal = np.clip(p_cal, 1e-9, 1.0 - 1e-9)
                loss = -np.mean(y_bin * np.log(p_cal) + (1 - y_bin) * np.log(1.0 - p_cal))
                return float(loss)

            nll_fn = nll_binary
            res = minimize_scalar(nll_binary, bounds=(self.min_temperature, 10.0), method="bounded")
            self.temperature_ = float(res.x) if res.success else 1.0

        elif (
            self.task_type == TaskType.MULTICLASS_CLASSIFICATION
            or (arr.ndim == 2 and arr.shape[1] > 1)
        ):
            P = arr
            P_safe = np.clip(P, 1e-7, 1.0)
            Z = np.log(P_safe)
            y_cls = target.ravel()

            def nll_multiclass(t: float) -> float:
                if t <= 0:
                    return 1e9
                scaled_Z = Z / t
                lse = logsumexp(scaled_Z, axis=1)
                correct_logits = scaled_Z[np.arange(n_samples), y_cls]
                loss = -np.mean(correct_logits - lse)
                return float(loss)

            nll_fn = nll_multiclass
            res = minimize_scalar(nll_multiclass, bounds=(self.min_temperature, 10.0), method="bounded")
            self.temperature_ = float(res.x) if res.success else 1.0

        else:
            self.temperature_ = 1.0

        calibrated = self.calibrate(arr)
        raw_ece = calc_ece(target, arr if arr.ndim <= 2 else arr.ravel())
        cal_ece = calc_ece(target, calibrated)

        # ECE non-degradation guard:
        # 1) Never allow T < 1.0 sharpening to make ECE worse than raw_ece (even if still <= max_ece_threshold).
        # 2) Never allow any T to push ECE above both raw_ece and max_ece_threshold.
        sharpening_degraded = self.temperature_ < 1.0 and cal_ece > raw_ece + 1e-12
        threshold_breached = cal_ece > raw_ece + 1e-12 and cal_ece > (self.max_ece_threshold or 0.0)
        if self.max_ece_threshold is not None and (sharpening_degraded or threshold_breached):
            if nll_fn is not None and self.temperature_ < 1.0:
                res_smooth = minimize_scalar(nll_fn, bounds=(1.0, 10.0), method="bounded")
                if res_smooth.success:
                    self.temperature_ = float(res_smooth.x)
                    calibrated = self.calibrate(arr)
                    cal_ece = calc_ece(target, calibrated)
            if cal_ece > raw_ece + 1e-12:
                self.temperature_ = 1.0
                calibrated = self.calibrate(arr)
                cal_ece = calc_ece(target, calibrated)

        rank_ok = self.verify_rank_invariance(arr, calibrated)

        self.result_ = CalibrationResult(
            temperature=self.temperature_,
            uncalibrated_ece=float(raw_ece),
            calibrated_ece=float(cal_ece),
            rank_ic_preserved=rank_ok,
            method="temperature_scaling",
        )
        return self

    def calibrate(self, logits_or_probs: NDArray[np.float32]) -> NDArray[np.float32]:
        """Apply learned temperature scaling to input probabilities.

        Parameters
        ----------
        logits_or_probs : NDArray[np.float32]
            1D or 2D array of predictions.

        Returns
        -------
        NDArray[np.float32]
            Calibrated probabilities of the exact same shape and dtype np.float32.
        """
        arr = np.asarray(logits_or_probs, dtype=np.float32)
        t = max(self.temperature_, 1e-4)

        if (
            self.task_type == TaskType.BINARY_CLASSIFICATION
            or arr.ndim == 1
            or (arr.ndim == 2 and arr.shape[1] == 1)
        ):
            p = np.clip(arr, 1e-7, 1.0 - 1e-7)
            z = np.log(p / (1.0 - p))
            cal = expit(z / t)
            return cal.astype(np.float32)

        elif (
            self.task_type == TaskType.MULTICLASS_CLASSIFICATION
            or (arr.ndim == 2 and arr.shape[1] > 1)
        ):
            P = np.clip(arr, 1e-7, 1.0)
            Z = np.log(P)
            scaled = Z / t
            exp_z = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
            cal = exp_z / np.sum(exp_z, axis=1, keepdims=True)
            return cal.astype(np.float32)

        return arr.astype(np.float32)

    def verify_rank_invariance(
        self,
        y_raw: NDArray[np.float32],
        y_calibrated: NDArray[np.float32],
    ) -> bool:
        """Verify that temperature calibration strictly preserved 100% of ranking order.

        Parameters
        ----------
        y_raw : NDArray[np.float32]
            Raw predictions before calibration.
        y_calibrated : NDArray[np.float32]
            Calibrated predictions.

        Returns
        -------
        bool
            True if rank correlation is 1.0 within numerical precision.
        """
        raw = np.asarray(y_raw, dtype=np.float32)
        cal = np.asarray(y_calibrated, dtype=np.float32)

        if raw.ndim <= 1 or (raw.ndim == 2 and raw.shape[1] == 1):
            rho, _ = spearmanr(raw.ravel(), cal.ravel())
            return bool(rho >= 1.0 - 1e-5)
        elif raw.ndim == 2:
            raw_top = np.argmax(raw, axis=1)
            cal_top = np.argmax(cal, axis=1)
            return bool(np.array_equal(raw_top, cal_top))

        return True

    def get_result(self) -> CalibrationResult:
        """Return the CalibrationResult summary."""
        if self.result_ is None:
            raise CalibrationError("Calibrator has not been fitted yet.")
        return self.result_
