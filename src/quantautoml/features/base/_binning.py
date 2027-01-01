"""Shared discretization and information-theoretic helpers for F4, F5, and F6."""

from __future__ import annotations

from math import log

import numpy as np
from numpy.typing import NDArray


def quantile_bin_codes(
    X: NDArray[np.float32], n_bins: int
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Per-column ``n_bins``-quantile bin codes with median-imputed NaNs.

    Kept temporarily as a compatibility helper for legacy v1.8 modules until cleanup.
    """
    Xc = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
    codes = np.zeros(Xc.shape, dtype=np.intp)
    n_per_col = np.ones(Xc.shape[1], dtype=np.intp)
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    for j in range(Xc.shape[1]):
        col = Xc[:, j]
        nan = np.isnan(col)
        if nan.all():
            continue
        col = np.where(nan, float(np.median(col[~nan])), col)
        edges = np.unique(np.quantile(col, qs))
        codes[:, j] = np.searchsorted(edges, col, side="right")
        n_per_col[j] = edges.size + 1
    return codes, n_per_col


def quantile_bin_codes_with_missing(
    X: NDArray[np.float32], n_bins: int
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Per-column ``n_bins``-quantile bin codes keeping NaN/+-Inf in a dedicated bin.

    Finite values are quantile-binned into ``0..B-1`` (duplicate edges collapse).
    If any NaN (or ``+-inf``) exists in a column, missing entries receive bin ``B``
    and ``n_per_col[j] = B + 1``. An all-NaN column gets code ``0`` and range ``1``.
    """
    Xc = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
    codes = np.zeros(Xc.shape, dtype=np.intp)
    n_per_col = np.ones(Xc.shape[1], dtype=np.intp)
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    for j in range(Xc.shape[1]):
        col = Xc[:, j]
        nan = np.isnan(col)
        if nan.all():
            continue
        valid = col[~nan]
        edges = np.unique(np.quantile(valid, qs))
        codes[~nan, j] = np.searchsorted(edges, valid, side="right")
        n_finite = int(edges.size) + 1
        if nan.any():
            codes[nan, j] = n_finite
            n_per_col[j] = n_finite + 1
        else:
            n_per_col[j] = n_finite
    return codes, n_per_col


def categorical_bin_codes(
    X: NDArray[np.float32], max_bins: int
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Dense integer codes for categorical columns with tail capping and MISSING bin.

    Finite values are mapped to dense codes ``0..K-1``. If ``K > max_bins``, the top
    ``max_bins - 1`` most frequent values (ties broken deterministically by ascending
    value) are kept and the remaining tail is folded into ``OTHER = max_bins - 1``.
    If any NaN (or ``+-inf``) exists in a column, missing entries receive bin
    ``n_finite``. An all-NaN column gets code ``0`` and range ``1``.
    """
    if max_bins < 1:
        raise ValueError(f"max_bins must be >= 1, got {max_bins}")
    Xc = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
    codes = np.zeros(Xc.shape, dtype=np.intp)
    n_per_col = np.ones(Xc.shape[1], dtype=np.intp)
    for j in range(Xc.shape[1]):
        col = Xc[:, j]
        nan = np.isnan(col)
        if nan.all():
            continue
        valid = col[~nan]
        vals, inv, counts = np.unique(valid, return_inverse=True, return_counts=True)
        if vals.size <= max_bins:
            codes[~nan, j] = inv
            n_finite = int(vals.size)
        else:
            keep = max_bins - 1
            # ``vals`` is sorted ascending, so stable argsort breaks ties by value ascending.
            top_idx = np.argsort(-counts, kind="stable")[:keep]
            remap = np.full(vals.size, keep, dtype=np.intp)
            remap[top_idx] = np.arange(keep, dtype=np.intp)
            codes[~nan, j] = remap[inv]
            n_finite = max_bins
        if nan.any():
            codes[nan, j] = n_finite
            n_per_col[j] = n_finite + 1
        else:
            n_per_col[j] = n_finite
    return codes, n_per_col


def _plugin_mi_stats(
    a: NDArray[np.intp], na: int, yc: NDArray[np.intp], nc: int
) -> tuple[float, int, int, int]:
    """Return ``(mi_plugin, b_eff, c_eff, total)`` matching sklearn contingency MI."""
    if a.size == 0:
        return 0.0, 0, 0, 0
    ct = np.bincount(a * nc + yc, minlength=na * nc).reshape(na, nc).astype(np.int64)
    pi, pj = ct.sum(axis=1), ct.sum(axis=0)
    b_eff = int((pi > 0).sum())
    c_eff = int((pj > 0).sum())
    if b_eff < 2 or c_eff < 2:
        return 0.0, b_eff, c_eff, int(a.size)
    nzx, nzy = np.nonzero(ct)
    nz_val = ct[nzx, nzy]
    total = ct.sum()
    contingency_nm = nz_val / total
    outer = pi.take(nzx) * pj.take(nzy)
    log_outer = -np.log(outer) + log(pi.sum()) + log(pj.sum())
    mi = contingency_nm * (np.log(nz_val) - log(total)) + contingency_nm * log_outer
    mi = np.where(np.abs(mi) < np.finfo(mi.dtype).eps, 0.0, mi)
    return float(np.clip(mi.sum(), 0.0, None)), b_eff, c_eff, int(total)


def contingency_mi(a: NDArray[np.intp], na: int, yc: NDArray[np.intp], nc: int) -> float:
    """Plug-in MI (nats) of codes ``a`` in ``[0, na)`` vs class codes ``yc`` in ``[0, nc)``.

    Dense integer contingency via ``np.bincount``. Empty rows / columns are ignored; fewer
    than 2 non-empty rows or columns (incl. empty input) gives exactly ``0.0``. Otherwise
    the arithmetic is bit-identical to ``sklearn.metrics.mutual_info_score``.
    """
    return _plugin_mi_stats(a, na, yc, nc)[0]


def miller_madow_mi(a: NDArray[np.intp], na: int, yc: NDArray[np.intp], nc: int) -> float:
    """Miller-Madow bias-corrected mutual information (nats), clipped at ``0.0``."""
    mi_plugin, b_eff, c_eff, total = _plugin_mi_stats(a, na, yc, nc)
    if b_eff < 2 or c_eff < 2 or total == 0:
        return 0.0
    bias = (b_eff - 1) * (c_eff - 1) / (2.0 * total)
    return float(max(0.0, mi_plugin - bias))


def discrete_entropy(a: NDArray[np.intp], na: int) -> float:
    """Shannon entropy (nats) of discrete codes ``a`` in ``[0, na)``."""
    if a.size == 0:
        return 0.0
    counts = np.bincount(a, minlength=na).astype(np.float64)
    nz = counts[counts > 0.0]
    if nz.size <= 1:
        return 0.0
    p = nz / nz.sum()
    return float(max(0.0, -np.sum(p * np.log(p))))


def symmetric_uncertainty(a: NDArray[np.intp], na: int, b: NDArray[np.intp], nb: int) -> float:
    """Symmetric Uncertainty ``2 * MI(a, b) / (H(a) + H(b))`` clipped to ``[0, 1]``."""
    ha = discrete_entropy(a, na)
    hb = discrete_entropy(b, nb)
    if ha + hb <= 1e-12:
        return 0.0
    return float(np.clip(2.0 * contingency_mi(a, na, b, nb) / (ha + hb), 0.0, 1.0))
