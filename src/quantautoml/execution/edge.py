"""Stage 1: Convert calibrated class probabilities [N, C] into expected edge (bps) & confidence."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.exceptions import ExecutionError


def entropy_confidence(proba: NDArray[np.float32] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalized certainty ``1 - H(p)/log(C)`` in ``[0, 1]`` for each row of ``proba``."""
    p = np.asarray(proba, dtype=np.float64)
    if p.ndim == 1:
        p = p[np.newaxis, :]
    c = p.shape[1]
    if c <= 1:
        return np.ones(p.shape[0], dtype=np.float64)
    p_safe = np.clip(p, 1e-12, 1.0)
    p_safe = p_safe / p_safe.sum(axis=1, keepdims=True)
    entropy = -np.sum(p_safe * np.log(p_safe), axis=1)
    conf = 1.0 - entropy / np.log(float(c))
    return np.clip(conf, 0.0, 1.0)


class ExpectedReturnEdge:
    """Maps ``predict_proba`` to expected forward return in bps: ``sum_c p_c * mu_c``.

    ``mu_c`` is fitted strictly on Train/Cal, never on Val/OOS.
    """

    def __init__(self, horizon: int = 21) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.horizon = int(horizon)
        self._class_means_bps: tuple[float, ...] | None = None
        self._class_vars_bps2: tuple[float, ...] | None = None

    @classmethod
    def from_means(cls, class_means_bps: Sequence[float], horizon: int = 21) -> ExpectedReturnEdge:
        return cls.from_moments(class_means_bps, None, horizon=horizon)

    @classmethod
    def from_moments(
        cls,
        class_means_bps: Sequence[float],
        class_vars_bps2: Sequence[float] | None = None,
        horizon: int = 21,
    ) -> ExpectedReturnEdge:
        inst = cls(horizon=horizon)
        inst._class_means_bps = tuple(float(x) for x in class_means_bps)
        if class_vars_bps2 is not None and len(class_vars_bps2) == len(inst._class_means_bps):
            inst._class_vars_bps2 = tuple(max(float(v), 1.0) for v in class_vars_bps2)
        else:
            inst._class_vars_bps2 = tuple(1.0 for _ in inst._class_means_bps)
        return inst

    @property
    def class_means_bps(self) -> tuple[float, ...]:
        if self._class_means_bps is None:
            raise ExecutionError("ExpectedReturnEdge must be fitted before accessing class_means_bps")
        return self._class_means_bps

    @property
    def class_vars_bps2(self) -> tuple[float, ...]:
        if self._class_vars_bps2 is None:
            raise ExecutionError("ExpectedReturnEdge must be fitted before accessing class_vars_bps2")
        return self._class_vars_bps2

    def fit_segments(
        self,
        segments: Sequence[
            tuple[
                NDArray[np.int32] | NDArray[np.float64] | NDArray[np.float32],
                NDArray[np.float64],
            ]
        ],
        classes: Sequence[float],
    ) -> Self:
        """Estimate conditional mean & variance of ``horizon``-bar forward return per class across disjoint segments."""
        if not segments:
            raise ExecutionError("ExpectedReturnEdge.fit_segments requires at least one segment")
        h = self.horizon
        fwd_parts: list[NDArray[np.float64]] = []
        y_parts: list[NDArray[np.float64]] = []
        max_len = 0
        for y_seg, close_seg in segments:
            if len(y_seg) != len(close_seg):
                raise ExecutionError(
                    f"y length ({len(y_seg)}) != close_px length ({len(close_seg)})"
                )
            max_len = max(max_len, len(close_seg))
            if len(close_seg) <= h:
                continue
            close_arr = np.asarray(close_seg, dtype=np.float64)
            fwd_parts.append((close_arr[h:] / close_arr[:-h] - 1.0) * 1e4)
            y_parts.append(np.asarray(y_seg[:-h], dtype=np.float64))

        if not fwd_parts:
            raise ExecutionError(f"need > {h} bars to fit horizon={h} edge, got {max_len}")

        fwd_bps = np.concatenate(fwd_parts)
        y_head = np.concatenate(y_parts)
        # Support both raw class values (e.g. -2..+2) and encoded indices (0..C-1)
        cls_arr = np.asarray(classes, dtype=np.float64)
        valid_y = (
            y_head[np.isfinite(y_head) & (y_head != -1.0)]
            if (-1.0 not in cls_arr.tolist())
            else y_head[np.isfinite(y_head)]
        )
        unique_y = set(np.unique(valid_y).tolist())
        use_indices = (
            bool(unique_y)
            and not unique_y.issubset(set(cls_arr.tolist()))
            and unique_y.issubset({float(i) for i in range(len(cls_arr))})
        )

        means: list[float] = []
        vars_list: list[float] = []
        fin_mask = np.isfinite(fwd_bps)
        global_mean = float(np.mean(fwd_bps[fin_mask])) if np.any(fin_mask) else 0.0
        global_var = max(float(np.var(fwd_bps[fin_mask])), 1.0) if int(fin_mask.sum()) >= 2 else 1.0
        for idx, cls_val in enumerate(cls_arr):
            target_val = float(idx) if use_indices else float(cls_val)
            mask = (y_head == target_val) & fin_mask
            cnt = int(mask.sum())
            means.append(float(np.mean(fwd_bps[mask])) if cnt >= 1 else global_mean)
            vars_list.append(max(float(np.var(fwd_bps[mask])), 1.0) if cnt >= 2 else global_var)

        # Center around zero so pure market drift in Train/Cal does not create permanent long bias
        center = float(np.mean(means))
        self._class_means_bps = tuple(m - center for m in means)
        self._class_vars_bps2 = tuple(vars_list)
        return self

    def fit(
        self,
        *,
        y: NDArray[np.int32] | NDArray[np.float64] | NDArray[np.float32],
        close_px: NDArray[np.float64],
        classes: Sequence[float],
    ) -> Self:
        """Estimate conditional mean & variance of ``horizon``-bar forward return (bps) per class."""
        return self.fit_segments([(y, close_px)], classes=classes)

    def transform(self, proba: NDArray[np.float32] | NDArray[np.float64]) -> NDArray[np.float64]:
        means = np.asarray(self.class_means_bps, dtype=np.float64)
        p = np.asarray(proba, dtype=np.float64)
        if p.ndim == 1:
            return np.asarray([float(p @ means)], dtype=np.float64)
        if p.shape[1] != len(means):
            raise ExecutionError(
                f"proba has {p.shape[1]} classes, expected {len(means)}"
            )
        return (p @ means).astype(np.float64)

    def transform_std(self, proba: NDArray[np.float32] | NDArray[np.float64]) -> NDArray[np.float64]:
        """Law-of-total-variance mixture std (bps) at each bar."""
        means = np.asarray(self.class_means_bps, dtype=np.float64)
        vars_ = np.asarray(self.class_vars_bps2, dtype=np.float64)
        p = np.asarray(proba, dtype=np.float64)
        if p.ndim == 1:
            p = p[np.newaxis, :]
        if p.shape[1] != len(means):
            raise ExecutionError(
                f"proba has {p.shape[1]} classes, expected {len(means)}"
            )
        mu = p @ means
        var_t = np.sum(p * (vars_[np.newaxis, :] + (means[np.newaxis, :] - mu[:, np.newaxis]) ** 2), axis=1)
        return np.sqrt(np.maximum(var_t, 1.0)).astype(np.float64)

    def step(self, proba_t: NDArray[np.float32] | NDArray[np.float64]) -> float:
        means = np.asarray(self.class_means_bps, dtype=np.float64)
        return float(np.asarray(proba_t, dtype=np.float64) @ means)

    def step_std(self, proba_t: NDArray[np.float32] | NDArray[np.float64]) -> float:
        means = np.asarray(self.class_means_bps, dtype=np.float64)
        vars_ = np.asarray(self.class_vars_bps2, dtype=np.float64)
        p = np.asarray(proba_t, dtype=np.float64)
        mu = float(p @ means)
        var_t = float(np.sum(p * (vars_ + (means - mu) ** 2)))
        return float(np.sqrt(max(var_t, 1.0)))
