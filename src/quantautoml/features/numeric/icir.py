"""F3_num: rolling Rank-IC stability, BH-FDR, sign consistency, and monotonic decay."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.stats import ttest_1samp

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import FilterReport
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext
from quantautoml.metrics.fdr import apply_fdr_correction
from quantautoml.metrics.ic import calc_icir, calc_rank_ic, calc_rolling_ic_matrix


def _rolling_ic_pvalue(series: NDArray[np.float64]) -> float:
    """Two-sided 1-sample t-test p-value of non-overlapping rolling Rank ICs vs 0."""
    valid = series[~np.isnan(series)]
    if valid.size < 2 or np.ptp(valid) == 0.0 or float(np.std(valid, ddof=1)) <= 1e-12:
        return 1.0
    p = float(ttest_1samp(valid, 0.0).pvalue)
    return 1.0 if np.isnan(p) else p


def _block_ic_sign_consistency(
    series: NDArray[np.float64],
    overall_mean: float,
    n_blocks: int,
) -> float:
    """Fraction of chronological rolling-IC blocks whose mean matches ``sign(overall_mean)``."""
    if not np.isfinite(overall_mean) or overall_mean == 0.0 or series.size == 0:
        return 0.0
    same = 0
    total = 0
    for chunk in np.array_split(series, max(int(n_blocks), 2)):
        valid = chunk[~np.isnan(chunk)]
        if valid.size == 0:
            continue
        m = float(valid.mean())
        if not np.isfinite(m) or m == 0.0:
            continue
        total += 1
        if m * overall_mean > 0.0:
            same += 1
    if total < 2:
        return 1.0 if same == total and total > 0 else 0.0
    return float(same) / float(total)


class NumericICIRFilter(BaseFeatureFilter):
    """Keep numeric features with stable, significant, monotonically decaying Rank IC.

    Pure directional/ICIR gate on Train only (no barrier-regime rescue track in v1.9).
    Populates ``icir_`` (target-horizon ICIR), ``rank_ic_`` (full-Train Spearman Rank IC
    at target horizon), and ``p_values_`` for downstream reuse in ``F4_num``.
    """

    name: ClassVar[str] = "f3_num"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self.icir_: dict[str, float] = {}
        self.rank_ic_: dict[str, float] = {}
        self.p_values_: dict[str, float] = {}

    def _labels(self, ctx: FitContext, n: int) -> dict[int, NDArray[np.float32]]:
        labels: dict[int, NDArray[np.float32]] = {}
        for h in sorted(self.cfg.ic_horizons):
            col = self.cfg.ic_horizons[h]
            if col not in ctx.labels_aux:
                raise InvalidDataError(
                    f"{self.name}: labels_aux is missing column '{col}' for horizon {h}"
                )
            arr = np.asarray(ctx.labels_aux[col], dtype=np.float32)
            if arr.shape != (n,):
                raise InvalidDataError(
                    f"{self.name}: labels_aux['{col}'] has shape {arr.shape}, expected ({n},)"
                )
            labels[h] = arr
        return labels

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        cfg, names = self.cfg, ctx.feature_names
        if not names:
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.icir_ = {}
            self.rank_ic_ = {}
            self.p_values_ = {}
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name,
                n_in=0,
                n_out=0,
                dropped={},
                notes=("skipped: no features left",),
            )
            return

        n, p = X.shape
        if n < 2 * cfg.rolling_window:
            raise InvalidDataError(
                f"{self.name}: Train has {n} rows, fewer than 2 * rolling_window="
                f"{2 * cfg.rolling_window}"
            )
        if cfg.target_horizon is None:
            raise InvalidDataError(f"{self.name}: target_horizon must not be None")

        labels = self._labels(ctx, n)
        horizons = list(labels)
        t = horizons.index(cfg.target_horizon)
        target_labels = labels[cfg.target_horizon]

        icir = np.zeros((len(horizons), p), dtype=np.float64)
        mean_ic = np.zeros((len(horizons), p), dtype=np.float64)
        p_vals = np.ones(p, dtype=np.float64)
        rank_ic = np.zeros(p, dtype=np.float64)
        block_sign_cons = np.ones(p, dtype=np.float64)

        for k, h in enumerate(horizons):
            roll = calc_rolling_ic_matrix(X, labels[h], cfg.rolling_window)
            for j in range(p):
                series = roll[:, j]
                valid = series[~np.isnan(series)]
                mean_ic[k, j] = float(valid.mean()) if valid.size else 0.0
                icir[k, j] = calc_icir(series)
                if k == t:
                    p_vals[j] = _rolling_ic_pvalue(series)
                    rank_ic[j] = calc_rank_ic(X[:, j], target_labels)[0]
                    if cfg.min_ic_sign_consistency is not None:
                        block_sign_cons[j] = _block_ic_sign_consistency(
                            series, mean_ic[k, j], cfg.stationarity_blocks
                        )

        fdr_ok = apply_fdr_correction(p_vals, cfg.fdr_alpha)
        abs_icir = np.abs(icir)
        signs = np.sign(mean_ic)
        icir_ok = abs_icir[t] > cfg.icir_min
        sign_ok = ~((signs > 0).any(axis=0) & (signs < 0).any(axis=0))
        mono_ok = np.all(abs_icir[t:-1] >= abs_icir[t + 1 :] - cfg.monotonic_tolerance, axis=0)
        block_sign_ok = (
            block_sign_cons >= cfg.min_ic_sign_consistency
            if cfg.min_ic_sign_consistency is not None
            else np.ones(p, dtype=np.bool_)
        )
        passed = icir_ok & sign_ok & fdr_ok & mono_ok & block_sign_ok

        dropped: dict[str, str] = {}
        keep: list[int] = []
        for j, name in enumerate(names):
            if passed[j]:
                keep.append(j)
                continue
            failed: list[str] = []
            if not icir_ok[j]:
                failed.append(f"icir |{icir[t, j]:.4g}| <= icir_min {cfg.icir_min}")
            if not sign_ok[j]:
                failed.append("sign: mean rolling IC changes sign across horizons")
            if not fdr_ok[j]:
                failed.append(f"fdr: p={p_vals[j]:.4g} rejected by BH at alpha={cfg.fdr_alpha}")
            if not mono_ok[j]:
                failed.append("monotonic: |ICIR| increases across horizons beyond tolerance")
            if not block_sign_ok[j]:
                failed.append(
                    f"block_sign_consistency {block_sign_cons[j]:.2f} < "
                    f"{cfg.min_ic_sign_consistency}"
                )
            dropped[name] = "; ".join(failed)

        self.icir_ = {name: float(icir[t, j]) for j, name in enumerate(names)}
        self.rank_ic_ = {name: float(rank_ic[j]) for j, name in enumerate(names)}
        self.p_values_ = {name: float(p_vals[j]) for j, name in enumerate(names)}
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
