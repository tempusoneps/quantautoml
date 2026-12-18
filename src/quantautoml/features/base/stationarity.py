"""F2: Train-only stationarity filter (lag-1 autocorrelation + temporal mean drift)."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.types import FilterReport
from quantautoml.features.base import BaseFeatureFilter, FitContext

_EPS = 1e-12


class StationarityFilter(BaseFeatureFilter):
    """Drop non-stationary level/cumulative features using an AND gate on Train only.

    ``metrics_[name] = (lag1_autocorr, temporal_drift)`` where:
      * ``lag1_autocorr`` is the Pearson correlation between contiguous finite adjacent
        observations ``(x[t], x[t+1])`` on Train (unit-root / persistence proxy).
      * ``temporal_drift`` is ``(max_k mean_k - min_k mean_k) / std_train`` across
        ``cfg.stationarity_blocks`` contiguous chronological blocks on Train.

    A column is dropped only when BOTH ``lag1_autocorr > cfg.max_lag1_autocorr`` AND
    ``temporal_drift > cfg.max_temporal_drift``. This catches non-stationary price levels
    and cumulative indices (e.g., ``prev_day_close``, ``pvi``, ``obv``) while preserving
    bounded slow-moving oscillators (e.g., ``ulcer_index``, ``long_moment``).

    Setting ``cfg.max_temporal_drift = None`` disables the filter (keeps all columns).
    """

    name: ClassVar[str] = "f2_stationarity"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.metrics_: dict[str, tuple[float, float]] = {}
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        max_drift = self.cfg.max_temporal_drift
        max_uncond_drift = self.cfg.max_unconditional_drift
        max_std_ratio = self.cfg.max_block_std_ratio
        max_adj_eq = self.cfg.max_adjacent_equal_ratio
        max_eta2 = self.cfg.max_temporal_eta2
        if (
            max_drift is None
            and max_uncond_drift is None
            and max_std_ratio is None
            and max_adj_eq is None
            and max_eta2 is None
        ):
            self.metrics_ = {}
            self._keep_idx = np.arange(len(names), dtype=np.intp)
            self.output_names_ = tuple(names)
            self.report_ = FilterReport(
                stage=self.name,
                n_in=len(names),
                n_out=len(names),
                dropped={},
                notes=("disabled: all stationarity/drift gates are None",),
            )
            return

        max_rho = self.cfg.max_lag1_autocorr
        n_blocks = self.cfg.stationarity_blocks
        eta2_blocks = self.cfg.temporal_eta2_blocks
        metrics: dict[str, tuple[float, float]] = {}
        dropped: dict[str, str] = {}
        keep: list[int] = []

        for j, name in enumerate(names):
            col = X[:, j].astype(np.float64, copy=False)
            fin = np.isfinite(col)
            if int(fin.sum()) < 2:
                metrics[name] = (0.0, 0.0)
                keep.append(j)
                continue

            valid = col[fin]
            std = float(valid.std(dtype=np.float64))
            if not np.isfinite(std) or std < _EPS:
                metrics[name] = (0.0, 0.0)
                keep.append(j)
                continue

            rho1 = _lag1_autocorr(col, fin)
            drift = _temporal_drift(col, std, n_blocks)
            metrics[name] = (rho1, drift)

            if max_adj_eq is not None:
                adj_eq = _adjacent_equal_ratio(col, fin)
                if adj_eq > max_adj_eq:
                    dropped[name] = (
                        f"step-function: adjacent_equal_ratio={adj_eq:.4f} > {max_adj_eq}"
                    )
                    continue
            if max_uncond_drift is not None and drift > max_uncond_drift:
                dropped[name] = f"mean drift: temporal_drift={drift:.3f} > {max_uncond_drift}"
                continue
            if max_drift is not None and rho1 > max_rho and drift > max_drift:
                dropped[name] = (
                    f"non-stationary: lag1_autocorr={rho1:.5f} > {max_rho} "
                    f"and temporal_drift={drift:.3f} > {max_drift}"
                )
                continue
            if max_std_ratio is not None:
                std_ratio = _block_std_ratio(col, n_blocks)
                if std_ratio > max_std_ratio:
                    dropped[name] = (
                        f"variance drift: block_std_ratio={std_ratio:.3f} > {max_std_ratio}"
                    )
                    continue
            if max_eta2 is not None:
                eta2 = calc_temporal_eta2(col, eta2_blocks)
                if eta2 > max_eta2:
                    dropped[name] = f"time-proxy: temporal_eta2={eta2:.4f} > {max_eta2}"
                    continue
            keep.append(j)

        self.metrics_ = metrics
        self._keep_idx = np.asarray(keep, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in keep)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=len(names),
            n_out=len(self.output_names_),
            dropped=dropped,
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)


def _lag1_autocorr(col: NDArray[np.float64], fin: NDArray[np.bool_]) -> float:
    """Pearson correlation of contiguous finite adjacent pairs (col[:-1], col[1:])."""
    pair_ok = fin[:-1] & fin[1:]
    if int(pair_ok.sum()) < 2:
        return 0.0
    x0 = col[:-1][pair_ok]
    x1 = col[1:][pair_ok]
    c0 = x0 - x0.mean()
    c1 = x1 - x1.mean()
    denom = float(np.sqrt(np.dot(c0, c0) * np.dot(c1, c1)))
    if not np.isfinite(denom) or denom < _EPS:
        return 0.0
    return float(np.dot(c0, c1) / denom)


def _temporal_drift(col: NDArray[np.float64], std: float, n_blocks: int) -> float:
    """Range of contiguous chronological block means normalized by full-Train std."""
    means: list[float] = []
    for block in np.array_split(col, n_blocks):
        fin = np.isfinite(block)
        if fin.any():
            means.append(float(block[fin].mean()))
    if len(means) < 2:
        return 0.0
    return float((max(means) - min(means)) / std)


def _block_std_ratio(col: NDArray[np.float64], n_blocks: int) -> float:
    """Max-to-min standard deviation ratio across contiguous chronological blocks."""
    stds: list[float] = []
    for block in np.array_split(col, n_blocks):
        fin = np.isfinite(block)
        if int(fin.sum()) >= 2:
            s = float(block[fin].std(dtype=np.float64))
            if np.isfinite(s):
                stds.append(s)
    if len(stds) < 2:
        return 1.0
    mx = max(stds)
    mn = min(stds)
    if mx < _EPS:
        return 1.0
    return float(mx / max(mn, _EPS))


def _adjacent_equal_ratio(col: NDArray[np.float64], fin: NDArray[np.bool_]) -> float:
    """Fraction of contiguous finite adjacent pairs with ``|x[t] - x[t-1]| <= _EPS``."""
    pair_ok = fin[:-1] & fin[1:]
    n_pairs = int(pair_ok.sum())
    if n_pairs < 1:
        return 0.0
    return float(np.mean(np.abs(col[1:][pair_ok] - col[:-1][pair_ok]) <= _EPS))


def calc_temporal_eta2(col: NDArray[np.float64], n_blocks: int = 8) -> float:
    """ANOVA eta^2 (between-block variance / total variance) across chronological blocks."""
    fin = np.isfinite(col)
    valid = col[fin]
    if valid.size < 2:
        return 0.0
    mu = float(valid.mean())
    var = float(valid.var(dtype=np.float64))
    if not np.isfinite(var) or var < _EPS * _EPS:
        return 0.0
    ss_between = 0.0
    n_tot = 0
    for block in np.array_split(col, max(int(n_blocks), 2)):
        bf = block[np.isfinite(block)]
        if bf.size > 0:
            ss_between += float(bf.size) * (float(bf.mean()) - mu) ** 2
            n_tot += int(bf.size)
    if n_tot < 2:
        return 0.0
    return float(np.clip(ss_between / max(float(n_tot) * var, _EPS * _EPS), 0.0, 1.0))
