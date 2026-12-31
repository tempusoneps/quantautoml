"""F3: rolling Rank-IC stability, BH-FDR gate and IC term-structure monotonicity."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.stats import ttest_1samp

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import FilterReport, TaskType
from quantautoml.features.funnel_8.barrier_regime import score_barrier_regime_features
from quantautoml.features.base import BaseFeatureFilter, FitContext
from quantautoml.metrics.fdr import apply_fdr_correction
from quantautoml.metrics.ic import calc_icir, calc_rolling_ic_matrix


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


class ICStabilityFilter(BaseFeatureFilter):
    """Keep features with stable, significant, monotonically decaying Rank IC (Train only).

    For each horizon ``h`` in ``sorted(cfg.ic_horizons)`` the label is
    ``ctx.labels_aux[cfg.ic_horizons[h]]`` (forward returns; NaN pairs are masked,
    ``y`` is never used). Rolling Rank IC uses non-overlapping windows of
    ``cfg.rolling_window`` rows; ``ICIR(h) = mean / std`` of that series.

    A feature is kept only if all gates hold:
      1. ``icir``: ``|ICIR(h_target)| > cfg.icir_min``; and ``sign``: the mean rolling IC
         has the same sign at every horizon whose mean rolling IC is non-zero
         (horizons with mean exactly 0.0, e.g. all windows degenerate, are ignored).
      2. ``fdr``: the full-Train Rank-IC p-value at ``h_target`` is accepted by one
         Benjamini-Hochberg call (``alpha = cfg.fdr_alpha``) over every tested feature,
         degenerate ones included with ``p = 1.0``.
      3. ``monotonic``: ``|ICIR(h_i)| >= |ICIR(h_{i+1})| - cfg.monotonic_tolerance``
         for consecutive horizons sorted ascending.

    ``report_.dropped[name]`` lists the failed gate(s). Transform only selects columns.

    Raises:
        InvalidDataError: at fit if a horizon's label column is missing or misaligned,
            or Train has fewer than ``2 * cfg.rolling_window`` rows.
    """

    name: ClassVar[str] = "f3_ic_stability"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.icir_by_horizon_: dict[str, dict[int, float]] = {}
        self.p_values_: dict[str, float] = {}
        self.regime_only_features_: tuple[str, ...] = ()
        self.regime_mi_: dict[str, float] = {}
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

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
        n, p = X.shape
        if n < 2 * cfg.rolling_window:
            raise InvalidDataError(
                f"{self.name}: Train has {n} rows, fewer than 2 * rolling_window="
                f"{2 * cfg.rolling_window}"
            )
        labels = self._labels(ctx, n)
        horizons = list(labels)

        icir = np.zeros((len(horizons), p), dtype=np.float64)
        mean_ic = np.zeros((len(horizons), p), dtype=np.float64)
        t = horizons.index(cfg.target_horizon)
        p_vals = np.ones(p, dtype=np.float64)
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
                    if cfg.min_ic_sign_consistency is not None:
                        block_sign_cons[j] = _block_ic_sign_consistency(
                            series, mean_ic[k, j], cfg.stationarity_blocks
                        )

        fdr_ok = apply_fdr_correction(p_vals, cfg.fdr_alpha)

        abs_icir = np.abs(icir)
        signs = np.sign(mean_ic)
        icir_ok = abs_icir[t] > cfg.icir_min
        sign_ok = ~((signs > 0).any(axis=0) & (signs < 0).any(axis=0))
        # Check monotonic decay from target_horizon onward (noisy h < target_horizon is allowed)
        mono_ok = np.all(abs_icir[t:-1] >= abs_icir[t + 1 :] - cfg.monotonic_tolerance, axis=0)
        block_sign_ok = (
            block_sign_cons >= cfg.min_ic_sign_consistency
            if cfg.min_ic_sign_consistency is not None
            else np.ones(p, dtype=np.bool_)
        )
        dir_ok = icir_ok & sign_ok & fdr_ok & mono_ok & block_sign_ok

        # Track 2: Barrier-Regime Debiased MI-IR + BH-FDR (multiclass only, opt-out via 0.0)
        n_base = ctx.n_initial_features if ctx.n_initial_features is not None else p
        use_regime = (
            ctx.task_type == TaskType.MULTICLASS_CLASSIFICATION and cfg.regime_max_ratio > 0.0
        )
        if use_regime:
            reg = score_barrier_regime_features(
                X,
                y,
                n_classes=ctx.n_classes,
                rolling_window=cfg.rolling_window,
                fdr_alpha=cfg.fdr_alpha,
                mi_ir_min=cfg.regime_mi_ir_min,
            )
            reg_ok = reg.passed_mask
            reg_mi = reg.mi_scores
            reg_mi_ir = reg.mi_ir
        else:
            reg_ok = np.zeros(p, dtype=np.bool_)
            reg_mi = np.zeros(p, dtype=np.float64)
            reg_mi_ir = np.zeros(p, dtype=np.float64)

        regime_f3_cap: int | None
        if cfg.regime_f3_max_ratio is None:
            regime_f3_cap = None
        elif cfg.regime_f3_max_ratio == 0.0:
            regime_f3_cap = 0
        else:
            regime_f3_cap = max(1, int(round(n_base * cfg.regime_f3_max_ratio)))

        rescue_candidates = [j for j in range(p) if not dir_ok[j] and reg_ok[j]]
        rescue_capped = regime_f3_cap is not None and len(rescue_candidates) > regime_f3_cap
        if rescue_capped:
            assert regime_f3_cap is not None
            ranked = sorted(
                rescue_candidates,
                key=lambda j: (-float(reg_mi_ir[j]), -float(reg_mi[j]), j),
            )
            rescued_set = set(ranked[:regime_f3_cap])
        else:
            rescued_set = set(rescue_candidates)

        dropped: dict[str, str] = {}
        keep: list[int] = []
        regime_only: list[str] = []
        for j, name in enumerate(names):
            if dir_ok[j]:
                keep.append(j)
                continue
            if j in rescued_set:
                keep.append(j)
                regime_only.append(name)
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
            if reg_ok[j] and rescue_capped:
                failed.append(
                    f"regime_f3_max_ratio={cfg.regime_f3_max_ratio}: ranked outside top "
                    f"{regime_f3_cap} (mi_ir={reg_mi_ir[j]:.4g}, mi={reg_mi[j]:.4g})"
                )
            dropped[name] = "; ".join(failed)

        self.icir_by_horizon_ = {
            name: {h: float(icir[k, j]) for k, h in enumerate(horizons)}
            for j, name in enumerate(names)
        }
        self.p_values_ = {name: float(p_vals[j]) for j, name in enumerate(names)}
        self.regime_only_features_ = tuple(regime_only)
        self.regime_mi_ = {names[j]: float(reg_mi[j]) for j in keep}
        self._keep_idx = np.asarray(keep, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in keep)
        notes: tuple[str, ...]
        if rescue_capped:
            notes = (
                f"barrier-regime track rescued {len(regime_only)}/{len(rescue_candidates)} "
                f"non-directional feature(s) (capped at {regime_f3_cap} via "
                f"regime_f3_max_ratio={cfg.regime_f3_max_ratio}, n_initial={n_base})",
            )
        elif regime_only:
            notes = (
                f"barrier-regime track rescued {len(regime_only)} non-directional feature(s)",
            )
        else:
            notes = ()
        self.report_ = FilterReport(
            stage=self.name,
            n_in=len(names),
            n_out=len(self.output_names_),
            dropped=dropped,
            notes=notes,
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)
