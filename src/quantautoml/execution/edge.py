"""Stage 1: Convert calibrated class probabilities [N, C] into expected edge (bps) & confidence."""

from __future__ import annotations

from collections.abc import Sequence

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

    ``mu_c`` is fitted strictly on Train/Cal (RULE-01), never on Val/OOS.
    """

    def __init__(self, horizon: int = 21) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.horizon = int(horizon)
        self._class_means_bps: tuple[float, ...] | None = None

    @classmethod
    def from_means(cls, class_means_bps: Sequence[float], horizon: int = 21) -> ExpectedReturnEdge:
        inst = cls(horizon=horizon)
        inst._class_means_bps = tuple(float(x) for x in class_means_bps)
        return inst

    @property
    def class_means_bps(self) -> tuple[float, ...]:
        if self._class_means_bps is None:
            raise ExecutionError("ExpectedReturnEdge must be fitted before accessing class_means_bps")
        return self._class_means_bps

    def fit(
        self,
        *,
        y: NDArray[np.int32] | NDArray[np.float64] | NDArray[np.float32],
        close_px: NDArray[np.float64],
        classes: Sequence[float],
    ) -> ExpectedReturnEdge:
        """Estimate conditional mean ``horizon``-bar forward return (bps) per class."""
        h = self.horizon
        if len(y) != len(close_px):
            raise ExecutionError(f"y length ({len(y)}) != close_px length ({len(close_px)})")
        if len(close_px) <= h:
            raise ExecutionError(f"need > {h} bars to fit horizon={h} edge, got {len(close_px)}")
        fwd_bps = (close_px[h:] / close_px[:-h] - 1.0) * 1e4
        y_head = np.asarray(y[:-h], dtype=np.float64)
        # Support both raw class values (e.g. -2..+2) and encoded indices (0..C-1)
        cls_arr = np.asarray(classes, dtype=np.float64)
        unique_y = set(np.unique(y_head).tolist())
        use_indices = not unique_y.issubset(set(cls_arr.tolist())) and unique_y.issubset(
            set(float(i) for i in range(len(cls_arr)))
        )

        means: list[float] = []
        global_mean = float(np.nanmean(fwd_bps)) if np.isfinite(fwd_bps).any() else 0.0
        for idx, cls_val in enumerate(cls_arr):
            target_val = float(idx) if use_indices else float(cls_val)
            mask = (y_head == target_val) & np.isfinite(fwd_bps)
            means.append(float(np.mean(fwd_bps[mask])) if np.any(mask) else global_mean)

        # Center around zero so pure market drift in Train/Cal does not create permanent long bias
        center = float(np.mean(means))
        self._class_means_bps = tuple(m - center for m in means)
        return self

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

    def step(self, proba_t: NDArray[np.float32] | NDArray[np.float64]) -> float:
        means = np.asarray(self.class_means_bps, dtype=np.float64)
        return float(np.asarray(proba_t, dtype=np.float64) @ means)
