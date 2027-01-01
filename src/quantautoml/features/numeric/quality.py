"""F2_num: numeric branch degenerate-variance and stationarity filter."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import FilterReport
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext

_EPS = 1e-12
_PEAK_PERCENTILE = 90.0


class NumericQualityFilter(BaseFeatureFilter):
    """Drop degenerate and non-stationary numeric columns on Train only.

    Combines multi-metric variance checks (constant, near-constant ``top_freq_ratio``,
    ``unique_ratio``, ``|CV|``, ``peak_var_ratio``) with stationarity checks (unit-root
    AND gate on ``lag1_autocorr`` and ``temporal_drift``, plus opt-in gates for
    ``max_adjacent_equal_ratio``, ``max_unconditional_drift``, ``max_block_std_ratio``,
    and ``max_temporal_eta2``).
    """

    name: ClassVar[str] = "f2_num"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self.variance_metrics_: dict[str, tuple[float, float, float]] = {}
        self.stationarity_metrics_: dict[str, tuple[float, float]] = {}

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        if not names:
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.variance_metrics_ = {}
            self.stationarity_metrics_ = {}
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name,
                n_in=0,
                n_out=0,
                dropped={},
                notes=("skipped: no features left",),
            )
            return

        window = self.cfg.rolling_window
        n = X.shape[0]
        if n < window:
            raise InvalidDataError(
                f"{self.name}: Train has {n} rows, fewer than rolling_window={window}"
            )

        cfg = self.cfg
        max_drift = cfg.max_temporal_drift
        max_uncond_drift = cfg.max_unconditional_drift
        max_std_ratio = cfg.max_block_std_ratio
        max_adj_eq = cfg.max_adjacent_equal_ratio
        max_eta2 = cfg.max_temporal_eta2
        use_stationarity = any(
            g is not None
            for g in (max_drift, max_uncond_drift, max_std_ratio, max_adj_eq, max_eta2)
        )

        peak = _peak_var_ratio(X, window)
        var_metrics: dict[str, tuple[float, float, float]] = {}
        stat_metrics: dict[str, tuple[float, float]] = {}
        dropped: dict[str, str] = {}
        keep: list[int] = []

        for j, name in enumerate(names):
            col = X[:, j]
            valid = col[~np.isnan(col)]
            if valid.size == 0:
                var_metrics[name] = (float("nan"), float("nan"), 0.0)
                stat_metrics[name] = (0.0, 0.0)
                dropped[name] = "all NaN"
                continue

            _, counts = np.unique(valid, return_counts=True)
            n_unique = int(counts.size)
            unique_ratio = n_unique / valid.size
            top_freq_ratio = float(counts.max()) / valid.size
            mean = float(valid.mean(dtype=np.float64))
            std = float(valid.std(dtype=np.float64))
            cv = std / max(abs(mean), _EPS)
            var_metrics[name] = (cv, float(peak[j]), unique_ratio)

            var_reason = self._check_variance(n_unique, unique_ratio, top_freq_ratio, cv, float(peak[j]))
            if var_reason is not None:
                dropped[name] = var_reason
                continue

            if use_stationarity:
                col64 = col.astype(np.float64, copy=False)
                fin = np.isfinite(col64)
                if int(fin.sum()) < 2:
                    stat_metrics[name] = (0.0, 0.0)
                    keep.append(j)
                    continue
                std_fin = float(col64[fin].std(dtype=np.float64))
                if not np.isfinite(std_fin) or std_fin < _EPS:
                    stat_metrics[name] = (0.0, 0.0)
                    keep.append(j)
                    continue
                rho1 = _lag1_autocorr(col64, fin)
                drift = _temporal_drift(col64, std_fin, cfg.stationarity_blocks)
                stat_metrics[name] = (rho1, drift)
                stat_reason = self._check_stationarity(col64, fin, rho1, drift)
                if stat_reason is not None:
                    dropped[name] = stat_reason
                    continue

            keep.append(j)

        self.variance_metrics_ = var_metrics
        self.stationarity_metrics_ = stat_metrics
        self._keep_idx = np.asarray(keep, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in keep)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=len(names),
            n_out=len(self.output_names_),
            dropped=dropped,
        )

    def _check_variance(
        self,
        n_unique: int,
        unique_ratio: float,
        top_freq_ratio: float,
        cv: float,
        peak_ratio: float,
    ) -> str | None:
        cfg = self.cfg
        if n_unique < 2:
            return f"n_unique {n_unique} < 2"
        if top_freq_ratio > cfg.max_top_freq_ratio:
            return (
                f"top_freq_ratio {top_freq_ratio:.4g} > max_top_freq_ratio "
                f"{cfg.max_top_freq_ratio}"
            )
        if cfg.min_unique_ratio > 0.0 and n_unique > 2 and unique_ratio < cfg.min_unique_ratio:
            return (
                f"unique_ratio {unique_ratio:.4g} < min_unique_ratio {cfg.min_unique_ratio}"
            )
        if abs(cv) < cfg.min_cv:
            return f"|cv| {abs(cv):.4g} < min_cv {cfg.min_cv}"
        if cfg.max_peak_var_ratio is not None and peak_ratio > cfg.max_peak_var_ratio:
            return (
                f"peak_var_ratio {peak_ratio:.4g} > max_peak_var_ratio "
                f"{cfg.max_peak_var_ratio}"
            )
        return None

    def _check_stationarity(
        self,
        col64: NDArray[np.float64],
        fin: NDArray[np.bool_],
        rho1: float,
        drift: float,
    ) -> str | None:
        cfg = self.cfg
        if cfg.max_adjacent_equal_ratio is not None:
            adj_eq = _adjacent_equal_ratio(col64, fin)
            if adj_eq > cfg.max_adjacent_equal_ratio:
                return (
                    f"step-function: adjacent_equal_ratio={adj_eq:.4f} > "
                    f"{cfg.max_adjacent_equal_ratio}"
                )
        if cfg.max_unconditional_drift is not None and drift > cfg.max_unconditional_drift:
            return f"mean drift: temporal_drift={drift:.3f} > {cfg.max_unconditional_drift}"
        if (
            cfg.max_temporal_drift is not None
            and rho1 > cfg.max_lag1_autocorr
            and drift > cfg.max_temporal_drift
        ):
            return (
                f"non-stationary: lag1_autocorr={rho1:.5f} > {cfg.max_lag1_autocorr} "
                f"and temporal_drift={drift:.3f} > {cfg.max_temporal_drift}"
            )
        if cfg.max_block_std_ratio is not None:
            std_ratio = _block_std_ratio(col64, cfg.stationarity_blocks)
            if std_ratio > cfg.max_block_std_ratio:
                return (
                    f"variance drift: block_std_ratio={std_ratio:.3f} > "
                    f"{cfg.max_block_std_ratio}"
                )
        if cfg.max_temporal_eta2 is not None:
            eta2 = _temporal_eta2(col64, cfg.temporal_eta2_blocks)
            if eta2 > cfg.max_temporal_eta2:
                return f"time-proxy: temporal_eta2={eta2:.4f} > {cfg.max_temporal_eta2}"
        return None

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)


def _peak_var_ratio(X: NDArray[np.float32], window: int) -> NDArray[np.float64]:
    """P90 of rolling variance / full variance per column via O(N) working memory."""
    n, p = X.shape
    out = np.zeros(p, dtype=np.float64)
    if n < window or window < 1:
        return out
    s1 = np.empty(n + 1, dtype=np.float64)
    s2 = np.empty(n + 1, dtype=np.float64)
    cnt = np.empty(n + 1, dtype=np.float64)
    s1[0] = 0.0
    s2[0] = 0.0
    cnt[0] = 0.0
    for j in range(p):
        col = X[:, j].astype(np.float64)
        isnan = np.isnan(col)
        valid_mask = ~isnan
        if not valid_mask.any():
            continue
        vals = col[valid_mask]
        center = float(vals.mean())
        full_var = float(np.var(vals))
        if full_var <= 0.0:
            continue
        z = np.where(isnan, 0.0, col - center)
        np.cumsum(z, out=s1[1:])
        np.cumsum(z * z, out=s2[1:])
        np.cumsum(isnan, out=cnt[1:], dtype=np.float64)
        valid_cnt = window - (cnt[window:] - cnt[:-window])
        ok = valid_cnt >= 2.0
        if not ok.any():
            continue
        m = valid_cnt[ok]
        w1 = (s1[window:] - s1[:-window])[ok]
        w2 = (s2[window:] - s2[:-window])[ok]
        rv = np.maximum(w2 / m - (w1 / m) ** 2, 0.0)
        out[j] = float(np.percentile(rv, _PEAK_PERCENTILE) / full_var)
    return out


def _lag1_autocorr(col: NDArray[np.float64], fin: NDArray[np.bool_]) -> float:
    """Pearson correlation of contiguous finite adjacent pairs ``(col[:-1], col[1:])``."""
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
    if int(pair_ok.sum()) < 1:
        return 0.0
    return float(np.mean(np.abs(col[1:][pair_ok] - col[:-1][pair_ok]) <= _EPS))


def _temporal_eta2(col: NDArray[np.float64], n_blocks: int = 8) -> float:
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
