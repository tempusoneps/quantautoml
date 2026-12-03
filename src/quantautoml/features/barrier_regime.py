"""Barrier-regime non-directional feature scorer (analytical G-test BH-FDR + Debiased MI-IR)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from quantautoml.features._binning import contingency_mi
from quantautoml.metrics.fdr import apply_fdr_correction

_UNLABELED = -1
_MIN_WINDOW_VALID = 10


@dataclass(frozen=True)
class BarrierRegimeResult:
    """Per-feature barrier-regime dependence & stability scores on Train."""

    passed_mask: NDArray[np.bool_]
    mi_scores: NDArray[np.float64]
    p_values: NDArray[np.float64]
    mi_ir: NDArray[np.float64]
    fdr_ok: NDArray[np.bool_]


def _build_regime_state(
    y: NDArray[np.int32], n_classes: int | None
) -> tuple[NDArray[np.intp], int]:
    """Map labeled rows (y >= 0) to contiguous barrier-regime state codes 0..K_z-1.

    For odd C = 2M + 1 >= 3 (e.g. {-2,-1,0,+1,+2} encoded as 0..4), folds symmetrically
    around neutral center m = (C - 1) // 2 via z = |y - m|. For even C >= 4, uses z = y.
    """
    n = y.shape[0]
    labeled = y >= 0
    if not np.any(labeled):
        return np.full(n, -1, dtype=np.intp), 0

    c_total = int(n_classes) if n_classes is not None else int(y[labeled].max()) + 1
    if c_total < 3:
        return np.full(n, -1, dtype=np.intp), 0

    y_lab = y[labeled].astype(np.int64)
    if c_total % 2 == 1:
        mid = (c_total - 1) // 2
        z_raw = np.abs(y_lab - mid)
    else:
        z_raw = y_lab

    uniq, inv = np.unique(z_raw, return_inverse=True)
    if uniq.size < 2:
        return np.full(n, -1, dtype=np.intp), int(uniq.size)

    z_full = np.full(n, -1, dtype=np.intp)
    z_full[labeled] = inv.astype(np.intp)
    return z_full, int(uniq.size)


def score_barrier_regime_features(
    X: NDArray[np.float32],
    y: NDArray[np.int32],
    *,
    n_classes: int | None,
    rolling_window: int,
    fdr_alpha: float,
    mi_ir_min: float,
    n_bins: int = 10,
) -> BarrierRegimeResult:
    """Evaluate non-directional barrier-regime dependence & Miller-Madow debiased MI-IR.

    Strictly operates on Train rows (RULE-01):
      1. Computes pairwise-finite quantile bin edges (<= n_bins) per column on Train.
      2. Runs analytical G-test (G = 2 * N_valid * MI ~ chi2((B_eff-1)(K_eff-1))) + BH-FDR (RULE-08).
      3. Computes Miller-Madow debiased MI in non-overlapping rolling_window slices:
         delta_MI_w = MI_w - (B_w - 1)(K_w - 1) / (2 * N_w),
         requiring >= 2 valid windows, mean(delta_MI_w) > 0, std > 1e-12, and
         MI-IR = mean / std >= mi_ir_min.
    """
    n, p = X.shape
    mi_scores = np.zeros(p, dtype=np.float64)
    p_values = np.ones(p, dtype=np.float64)
    mi_ir = np.zeros(p, dtype=np.float64)
    empty_bool = np.zeros(p, dtype=np.bool_)

    if p == 0 or n < 2 * rolling_window:
        return BarrierRegimeResult(empty_bool, mi_scores, p_values, mi_ir, empty_bool)

    z_full, kz = _build_regime_state(y, n_classes)
    if kz < 2:
        return BarrierRegimeResult(empty_bool, mi_scores, p_values, mi_ir, empty_bool)

    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    n_bins_roll = min(n_bins, 5, max(2, rolling_window // (3 * kz)))
    qs_roll = np.linspace(0.0, 1.0, n_bins_roll + 1)[1:-1]
    n_windows = n // rolling_window
    labeled = z_full >= 0

    for j in range(p):
        col = X[:, j]
        mask_j = labeled & np.isfinite(col)
        n_valid = int(mask_j.sum())
        if n_valid < 2 * rolling_window:
            continue

        x_valid = col[mask_j].astype(np.float64)
        z_valid = z_full[mask_j]
        edges = np.unique(np.quantile(x_valid, qs))
        n_b = int(edges.size + 1)
        if n_b < 2:
            continue

        x_bin = np.searchsorted(edges, x_valid, side="right").astype(np.intp)
        b_eff = int(np.unique(x_bin).size)
        k_eff = int(np.unique(z_valid).size)
        if b_eff < 2 or k_eff < 2:
            continue

        mi_val = contingency_mi(x_bin, n_b, z_valid, kz)
        mi_scores[j] = mi_val
        df = (b_eff - 1) * (k_eff - 1)
        g_stat = 2.0 * float(n_valid) * mi_val
        pval = float(chi2.sf(g_stat, df))
        p_values[j] = 1.0 if not np.isfinite(pval) else pval

        # Non-overlapping chronological windows with Miller-Madow finite-sample debiasing
        # Uses adaptive bin count (<= rolling_window / (3*kz)) to avoid sparse-cell bias.
        edges_roll = (
            edges if n_bins_roll == n_bins else np.unique(np.quantile(x_valid, qs_roll))
        )
        n_b_roll = int(edges_roll.size + 1)
        if n_b_roll < 2:
            continue

        debiased_vals: list[float] = []
        for w in range(n_windows):
            lo = w * rolling_window
            hi = lo + rolling_window
            mw = mask_j[lo:hi]
            nw = int(mw.sum())
            if nw < _MIN_WINDOW_VALID:
                continue
            xw = col[lo:hi][mw].astype(np.float64)
            zw = z_full[lo:hi][mw]
            bw_codes = np.searchsorted(edges_roll, xw, side="right").astype(np.intp)
            bw_eff = int(np.unique(bw_codes).size)
            kw_eff = int(np.unique(zw).size)
            if bw_eff < 2 or kw_eff < 2:
                continue
            mi_w = contingency_mi(bw_codes, n_b_roll, zw, kz)
            mm_bias = float((bw_eff - 1) * (kw_eff - 1)) / (2.0 * float(nw))
            debiased_vals.append(mi_w - mm_bias)

        if len(debiased_vals) >= 2:
            arr = np.asarray(debiased_vals, dtype=np.float64)
            mean_d = float(arr.mean())
            std_d = float(arr.std(ddof=1))
            if std_d > 1e-12 and np.isfinite(mean_d):
                mi_ir[j] = mean_d / std_d

    fdr_ok = apply_fdr_correction(p_values, fdr_alpha)
    passed = fdr_ok & (mi_ir >= mi_ir_min) & (mi_ir > 0.0)
    return BarrierRegimeResult(
        passed_mask=passed,
        mi_scores=mi_scores,
        p_values=p_values,
        mi_ir=mi_ir,
        fdr_ok=fdr_ok,
    )
