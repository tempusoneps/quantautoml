"""F4_num: Spearman collinearity, fast AVL dCor, and top-k% IC-behavior clustering."""

from __future__ import annotations

import math
from typing import ClassVar

import dcor
import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import FeatureSelectionError, InvalidDataError
from quantautoml.common.types import FilterReport
from quantautoml.features.base._binning import (
    miller_madow_mi,
    quantile_bin_codes_with_missing,
)
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext
from quantautoml.metrics.ic import calc_icir, calc_rank_ic, calc_rolling_ic_matrix

# dcor's AVL implementation asserts ``n > 3``, so 4 is the smallest usable sample.
_MIN_DCOR_PAIRS = 4
_MIN_SPEARMAN_PAIRS = 3
_MIN_COMMON_WINDOWS = 3
_MID_NAN_LABEL = -1
_NUM_MI_BINS = 10
_SKIPPED_NOTE = ("skipped: no features left",)


def _standardize(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Z-score (dCor is invariant to shift and positive scaling) to avoid overflow."""
    return (a - a.mean()) / a.std()


def fast_dcor(x: NDArray[np.float32], y: NDArray[np.float32]) -> float:
    """Distance correlation of two 1-D samples in O(N log N) AVL form.

    Pairs where either value is NaN or +-inf are dropped. Fewer than 4 valid pairs
    (AVL requires n > 3) or a constant side returns ``0.0``. Inputs are cast to
    ``float64`` right before calling ``dcor`` (with ``float32`` ``dcor`` falls back
    to an uncompiled path and warns).

    Raises:
        InvalidDataError: ``x`` and ``y`` shapes differ.
        FeatureSelectionError: ``dcor`` returns a non-finite value despite guards.
    """
    xa = np.asarray(x)
    ya = np.asarray(y)
    if xa.shape != ya.shape:
        raise InvalidDataError(f"fast_dcor: x and y shape mismatch: {xa.shape} vs {ya.shape}")
    mask = np.isfinite(xa) & np.isfinite(ya)
    if int(mask.sum()) < _MIN_DCOR_PAIRS:
        return 0.0
    xv = xa[mask].astype(np.float64)
    yv = ya[mask].astype(np.float64)
    if np.ptp(xv) == 0.0 or np.ptp(yv) == 0.0:
        return 0.0
    sx = float(xv.std())
    sy = float(yv.std())
    if sx == 0.0 or sy == 0.0 or not (np.isfinite(sx) and np.isfinite(sy)):
        return 0.0
    value = float(
        dcor.distance_correlation(_standardize(xv), _standardize(yv), method="AVL")
    )
    if not np.isfinite(value):
        raise FeatureSelectionError(f"fast_dcor: dcor returned non-finite value {value}")
    return min(max(value, 0.0), 1.0)


def ic_behavior_distance(roll: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pairwise ``d_ij = 1 - |corr(IC_i, IC_j)|`` over rolling-IC columns ``(W, p)``.

    Pearson is computed over windows where both series are finite. Fewer than 3
    common windows or zero variance on either side gives ``d = 1.0``. The matrix
    is symmetric, has a zero diagonal, and is finite everywhere.
    """
    p = roll.shape[1]
    finite = np.isfinite(roll)
    d = np.ones((p, p), dtype=np.float64)
    np.fill_diagonal(d, 0.0)
    for i in range(p):
        for j in range(i + 1, p):
            m = finite[:, i] & finite[:, j]
            if int(m.sum()) < _MIN_COMMON_WINDOWS:
                continue
            a = roll[m, i] - roll[m, i].mean()
            b = roll[m, j] - roll[m, j].mean()
            denom = float(np.sqrt((a @ a) * (b @ b)))
            if denom == 0.0:
                continue
            r = min(abs(float(a @ b) / denom), 1.0)
            d[i, j] = d[j, i] = 1.0 - r
    return d


def _target_labels(
    stage_name: str, cfg: FeaturesConfig, ctx: FitContext, n: int
) -> NDArray[np.float32]:
    if cfg.target_horizon is None or cfg.target_horizon not in cfg.ic_horizons:
        raise InvalidDataError(
            f"{stage_name}: target_horizon {cfg.target_horizon!r} not found in ic_horizons"
        )
    col = cfg.ic_horizons[cfg.target_horizon]
    if col not in ctx.labels_aux:
        raise InvalidDataError(
            f"{stage_name}: labels_aux is missing column '{col}' for target horizon "
            f"{cfg.target_horizon}"
        )
    arr = np.asarray(ctx.labels_aux[col], dtype=np.float32)
    if arr.shape != (n,):
        raise InvalidDataError(
            f"{stage_name}: labels_aux['{col}'] has shape {arr.shape}, expected ({n},)"
        )
    return arr


def _resolve_priority_scores(
    X: NDArray[np.float32],
    ctx: FitContext,
    cfg: FeaturesConfig,
    stage_name: str = "f4_num",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(|ICIR|, |Rank IC|)`` reusing ``FitContext`` scores when available."""
    names = ctx.feature_names
    p = len(names)
    icir_abs = np.zeros(p, dtype=np.float64)
    rank_ic_abs = np.zeros(p, dtype=np.float64)
    missing_icir: list[int] = []
    missing_ic: list[int] = []

    for j, name in enumerate(names):
        if name in ctx.icir_scores:
            icir_abs[j] = abs(float(ctx.icir_scores[name]))
        else:
            missing_icir.append(j)
        if name in ctx.rank_ic_scores:
            rank_ic_abs[j] = abs(float(ctx.rank_ic_scores[name]))
        else:
            missing_ic.append(j)

    if missing_icir or missing_ic:
        target = _target_labels(stage_name, cfg, ctx, X.shape[0])
        Xc32 = np.where(np.isfinite(X), X, np.nan).astype(np.float32)
        if missing_icir:
            roll = calc_rolling_ic_matrix(Xc32[:, missing_icir], target, cfg.rolling_window)
            for pos, j in enumerate(missing_icir):
                icir_abs[j] = abs(calc_icir(roll[:, pos]))
        if missing_ic:
            for j in missing_ic:
                rank_ic_abs[j] = abs(calc_rank_ic(Xc32[:, j], target)[0])

    return icir_abs, rank_ic_abs


class SpearmanCollinearityFilter(BaseFeatureFilter):
    """Greedy monotonic collinearity de-duplication using |Spearman rho| (Train only)."""

    name: ClassVar[str] = "f4_num_spearman"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.icir_abs_: dict[str, float] = {}
        self.rank_ic_abs_: dict[str, float] = {}
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        n, p = X.shape
        if p == 0:
            self.icir_abs_ = {}
            self.rank_ic_abs_ = {}
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name, n_in=0, n_out=0, dropped={}, notes=_SKIPPED_NOTE
            )
            return
        if p == 1:
            self.icir_abs_ = {
                names[0]: abs(float(ctx.icir_scores[names[0]]))
            } if names[0] in ctx.icir_scores else {}
            self.rank_ic_abs_ = {
                names[0]: abs(float(ctx.rank_ic_scores[names[0]]))
            } if names[0] in ctx.rank_ic_scores else {}
            self._keep_idx = np.array([0], dtype=np.intp)
            self.output_names_ = (names[0],)
            self.report_ = FilterReport(stage=self.name, n_in=1, n_out=1, dropped={})
            return

        icir_abs, rank_ic_abs = _resolve_priority_scores(X, ctx, self.cfg, self.name)
        Xc = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
        Xc32 = Xc.astype(np.float32)

        fast_pos: dict[int, int] = {}
        abs_rho_fast = np.empty((0, 0), dtype=np.float64)
        if n >= _MIN_SPEARMAN_PAIRS:
            fast_cols_list = [
                j for j in range(p) if np.isfinite(Xc[:, j]).all() and np.ptp(Xc[:, j]) > 0.0
            ]
            if len(fast_cols_list) >= 2:
                fast_cols = np.asarray(fast_cols_list, dtype=np.intp)
                ranks = rankdata(Xc[:, fast_cols], axis=0)
                ranks -= ranks.mean(axis=0)
                norms = np.sqrt((ranks * ranks).sum(axis=0))
                valid = norms > 0.0
                fast_cols = fast_cols[valid]
                if fast_cols.size >= 2:
                    normed = ranks[:, valid] / norms[valid]
                    abs_rho_fast = np.clip(np.abs(normed.T @ normed), 0.0, 1.0)
                    np.fill_diagonal(abs_rho_fast, 1.0)
                    fast_pos = {int(c): idx for idx, c in enumerate(fast_cols.tolist())}

        order_list = sorted(range(p), key=lambda j: (-icir_abs[j], -rank_ic_abs[j], j))
        thr = self.cfg.spearman_threshold
        kept: list[int] = []
        dropped: dict[str, str] = {}
        for j in order_list:
            pos_j = fast_pos.get(j)
            for k in kept:
                pos_k = fast_pos.get(k)
                if pos_j is not None and pos_k is not None:
                    rho = float(abs_rho_fast[pos_j, pos_k])
                else:
                    rho = abs(calc_rank_ic(Xc32[:, j], Xc32[:, k])[0])
                if rho > thr:
                    dropped[names[j]] = (
                        f"|spearman|={rho:.4f} > {thr} with kept '{names[k]}' "
                        f"(|ICIR| {icir_abs[j]:.4g} <= {icir_abs[k]:.4g})"
                    )
                    break
            else:
                kept.append(j)

        keep = sorted(kept)
        self.icir_abs_ = {name: float(icir_abs[j]) for j, name in enumerate(names)}
        self.rank_ic_abs_ = {name: float(rank_ic_abs[j]) for j, name in enumerate(names)}
        self._keep_idx = np.asarray(keep, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in keep)
        self.report_ = FilterReport(
            stage=self.name, n_in=p, n_out=len(self.output_names_), dropped=dropped
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)


class DCorCollinearityFilter(BaseFeatureFilter):
    """Greedy nonlinear collinearity de-duplication using fast AVL dCor (Train only)."""

    name: ClassVar[str] = "f4_num_dcor"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.icir_abs_: dict[str, float] = {}
        self.rank_ic_abs_: dict[str, float] = {}
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        p = X.shape[1]
        if p == 0:
            self.icir_abs_ = {}
            self.rank_ic_abs_ = {}
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name, n_in=0, n_out=0, dropped={}, notes=_SKIPPED_NOTE
            )
            return
        if p == 1:
            self.icir_abs_ = {
                names[0]: abs(float(ctx.icir_scores[names[0]]))
            } if names[0] in ctx.icir_scores else {}
            self.rank_ic_abs_ = {
                names[0]: abs(float(ctx.rank_ic_scores[names[0]]))
            } if names[0] in ctx.rank_ic_scores else {}
            self._keep_idx = np.array([0], dtype=np.intp)
            self.output_names_ = (names[0],)
            self.report_ = FilterReport(stage=self.name, n_in=1, n_out=1, dropped={})
            return

        icir_abs, rank_ic_abs = _resolve_priority_scores(X, ctx, self.cfg, self.name)
        order_list = sorted(range(p), key=lambda j: (-icir_abs[j], -rank_ic_abs[j], j))
        thr = self.cfg.dcor_threshold
        kept: list[int] = []
        dropped: dict[str, str] = {}
        for j in order_list:
            for k in kept:
                d = fast_dcor(X[:, j], X[:, k])
                if d > thr:
                    dropped[names[j]] = (
                        f"dcor={d:.4f} > {thr} with kept '{names[k]}' "
                        f"(|ICIR| {icir_abs[j]:.4g} <= {icir_abs[k]:.4g})"
                    )
                    break
            else:
                kept.append(j)

        keep = sorted(kept)
        self.icir_abs_ = {name: float(icir_abs[j]) for j, name in enumerate(names)}
        self.rank_ic_abs_ = {name: float(rank_ic_abs[j]) for j, name in enumerate(names)}
        self._keep_idx = np.asarray(keep, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in keep)
        self.report_ = FilterReport(
            stage=self.name, n_in=p, n_out=len(self.output_names_), dropped=dropped
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)


class ICBehaviorClusterFilter(BaseFeatureFilter):
    """Cluster numeric features by rolling-IC behavior and keep top-k% by Miller-Madow MI."""

    name: ClassVar[str] = "f4_num_cluster"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.clusters_: dict[int, tuple[str, ...]] = {}
        self.mi_mm_: dict[str, float] = {}
        self.icir_abs_: dict[str, float] = {}
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def _cluster(self, roll: NDArray[np.float64]) -> NDArray[np.intp]:
        """Raw fcluster labels remapped to ids ordered by smallest member column."""
        p = roll.shape[1]
        if p < 2:
            return np.zeros(p, dtype=np.intp)
        d = ic_behavior_distance(roll)
        if not np.isfinite(d).all():
            raise FeatureSelectionError(f"{self.name}: non-finite IC distance matrix")
        z = linkage(squareform(d), method="average")
        raw = fcluster(z, t=self.cfg.cluster_distance, criterion="distance")
        remap: dict[int, int] = {}
        for lab in raw.tolist():
            remap.setdefault(int(lab), len(remap))
        return np.asarray([remap[int(lab)] for lab in raw.tolist()], dtype=np.intp)

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        n, p = X.shape
        if p == 0:
            self.clusters_ = {}
            self.mi_mm_ = {}
            self.icir_abs_ = {}
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name, n_in=0, n_out=0, dropped={}, notes=_SKIPPED_NOTE
            )
            return
        if p == 1:
            self.clusters_ = {0: (names[0],)}
            self.mi_mm_ = {}
            self.icir_abs_ = {
                names[0]: abs(float(ctx.icir_scores[names[0]]))
            } if names[0] in ctx.icir_scores else {}
            self._keep_idx = np.array([0], dtype=np.intp)
            self.output_names_ = (names[0],)
            self.report_ = FilterReport(stage=self.name, n_in=1, n_out=1, dropped={})
            return

        window = self.cfg.rolling_window
        if n < 2 * window:
            raise InvalidDataError(
                f"{self.name}: Train has {n} rows, fewer than 2 * rolling_window={2 * window}"
            )
        target = _target_labels(self.name, self.cfg, ctx, n)
        icir_abs, _ = _resolve_priority_scores(X, ctx, self.cfg, self.name)
        Xc32 = np.where(np.isfinite(X), X, np.nan).astype(np.float32)

        roll = calc_rolling_ic_matrix(Xc32, target, window)
        ids = self._cluster(roll)

        mi_mm = np.zeros(p, dtype=np.float64)
        rows = y != _MID_NAN_LABEL
        yv = y[rows]
        if yv.size > 0:
            unique_y, yc_raw = np.unique(yv, return_inverse=True)
            if unique_y.size >= 2:
                yc = yc_raw.astype(np.intp)
                nc = int(unique_y.size)
                codes, n_per_col = quantile_bin_codes_with_missing(Xc32[rows], _NUM_MI_BINS)
                for j in range(p):
                    mi_mm[j] = miller_madow_mi(codes[:, j], int(n_per_col[j]), yc, nc)

        clusters: dict[int, tuple[str, ...]] = {}
        keep: list[int] = []
        dropped: dict[str, str] = {}
        for cid in range(int(ids.max()) + 1):
            members = [j for j in range(p) if ids[j] == cid]
            clusters[cid] = tuple(names[j] for j in members)
            k_keep = max(1, math.ceil(self.cfg.cluster_keep_ratio * len(members)))
            ranked = sorted(members, key=lambda j: (-mi_mm[j], -icir_abs[j], j))
            keep.extend(ranked[:k_keep])
            top_name = names[ranked[0]]
            for j in ranked[k_keep:]:
                dropped[names[j]] = (
                    f"cluster {cid}: not in top {k_keep}/{len(members)} "
                    f"(top='{top_name}', MI_MM={mi_mm[j]:.4g}, |ICIR|={icir_abs[j]:.4g})"
                )

        keep.sort()
        self.clusters_ = clusters
        self.mi_mm_ = {name: float(mi_mm[j]) for j, name in enumerate(names)}
        self.icir_abs_ = {name: float(icir_abs[j]) for j, name in enumerate(names)}
        self._keep_idx = np.asarray(keep, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in keep)
        self.report_ = FilterReport(
            stage=self.name, n_in=p, n_out=len(self.output_names_), dropped=dropped
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)
