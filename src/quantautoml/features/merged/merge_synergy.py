"""F5: cross-branch SU deduplication, causal regime survival, and cross-type synergy."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import FilterReport
from quantautoml.features.base._binning import (
    categorical_bin_codes,
    contingency_mi,
    miller_madow_mi,
    quantile_bin_codes_with_missing,
    symmetric_uncertainty,
)
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext

_MID_NAN_LABEL = -1
_H1 = 1
_CROSS_SU_NUM_BINS = 10
_REGIME_NUM_BINS = 5
_REGIME_CAT_MAX_BINS = 10
_MIN_REGIME_SAMPLES = 50
_MIN_SIGMA_OBS = 2
_NULL_QUANTILE = 0.99
_REGIMES: tuple[int, ...] = (1, -1, 0)
_REGIME_NAMES: dict[int, str] = {1: "Bull", -1: "Bear", 0: "Sideways"}


def resolve_is_categorical(ctx: FitContext, p: int, stage: str) -> tuple[bool, ...]:
    """Validate ``ctx.is_categorical`` against ``p``, defaulting to all-numeric when empty."""
    if p == 0:
        if ctx.is_categorical:
            raise InvalidDataError(
                f"{stage}: len(is_categorical)={len(ctx.is_categorical)} != 0"
            )
        return ()
    if not ctx.is_categorical:
        return (False,) * p
    if len(ctx.is_categorical) != p:
        raise InvalidDataError(
            f"{stage}: len(is_categorical)={len(ctx.is_categorical)} != {p}"
        )
    return tuple(bool(v) for v in ctx.is_categorical)


def valid_target_codes(
    y: NDArray[np.int32],
) -> tuple[NDArray[np.bool_], NDArray[np.intp], int]:
    """Mask out ``y == -1`` and encode remaining labels into dense ``0..nc-1`` codes."""
    rows = y != _MID_NAN_LABEL
    classes, yc_raw = np.unique(y[rows], return_inverse=True)
    yc = yc_raw.astype(np.intp, copy=False)
    nc = max(int(classes.size), 1)
    return rows, yc, nc


def encode_mixed_columns(
    X: NDArray[np.float32],
    is_cat: tuple[bool, ...],
    num_bins: int,
    cat_max_bins: int,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Discretize numeric columns by quantile+MISSING and categoricals by value+MISSING."""
    n, p = X.shape
    codes = np.zeros((n, p), dtype=np.intp)
    n_per_col = np.ones(p, dtype=np.intp)
    num_idx = [j for j, flag in enumerate(is_cat) if not flag]
    cat_idx = [j for j, flag in enumerate(is_cat) if flag]
    if num_idx:
        num_codes, num_nb = quantile_bin_codes_with_missing(X[:, num_idx], num_bins)
        codes[:, num_idx] = num_codes
        n_per_col[num_idx] = num_nb
    if cat_idx:
        cat_codes, cat_nb = categorical_bin_codes(X[:, cat_idx], cat_max_bins)
        codes[:, cat_idx] = cat_codes
        n_per_col[cat_idx] = cat_nb
    return codes, n_per_col


def label_regimes(
    ret_h1: NDArray[np.float32], window: int = 63, band: float = 0.5
) -> NDArray[np.int8]:
    """Causal Bull (1) / Bear (-1) / Sideways (0) labels from forward 1-bar returns.

    ``ret_h1[s]`` is realized at ``s + 1``, so ``label[t]`` depends strictly on
    ``ret_h1[:t]`` using a trailing ``window`` sum and expanding std (``ddof=1``)
    over prior valid sums.
    """
    if window < 1:
        raise InvalidDataError(f"label_regimes: window must be >= 1, got {window}")
    if band < 0.0:
        raise InvalidDataError(f"label_regimes: band must be >= 0, got {band}")
    r = np.asarray(ret_h1, dtype=np.float64)
    if r.ndim != 1:
        raise InvalidDataError(f"label_regimes: ret_h1 must be 1-D, got ndim={r.ndim}")
    n = r.shape[0]
    out = np.zeros(n, dtype=np.int8)
    if n <= window:
        return out
    finite = np.isfinite(r)
    csum = np.concatenate(([0.0], np.cumsum(np.where(finite, r, 0.0))))
    ccnt = np.concatenate(([0], np.cumsum(finite.astype(np.int64))))
    t = np.arange(window, n)
    s = csum[t] - csum[t - window]
    valid = (ccnt[t] - ccnt[t - window]) > 0
    sv = np.where(valid, s, 0.0)
    k = np.concatenate(([0], np.cumsum(valid.astype(np.int64))))[:-1]
    m1 = np.concatenate(([0.0], np.cumsum(sv)))[:-1]
    m2 = np.concatenate(([0.0], np.cumsum(sv * sv)))[:-1]
    ok = valid & (k >= _MIN_SIGMA_OBS)
    kk = np.maximum(k, _MIN_SIGMA_OBS).astype(np.float64)
    var = np.maximum((m2 - m1 * m1 / kk) / (kk - 1.0), 0.0)
    thr = band * np.sqrt(var)
    ok &= var > 0.0
    lab = np.where(s > thr, 1, np.where(s < -thr, -1, 0))
    out[window:] = np.where(ok, lab, 0).astype(np.int8)
    return out


class CrossBranchSUFilter(BaseFeatureFilter):
    """Greedily drop cross-branch duplicates via Symmetric Uncertainty (Train only).

    Ranks merged columns by descending Miller-Madow MI on ``y != -1`` and only checks
    ``symmetric_uncertainty`` across opposite branches (``numeric`` vs ``categorical``).
    Restores original column order at output.
    """

    name: ClassVar[str] = "f5_cross_su"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mi_scores_: dict[str, float] = {}
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        p = len(names)
        is_cat = resolve_is_categorical(ctx, p, self.name)
        self.mi_scores_ = {}

        if p == 0:
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name,
                n_in=0,
                n_out=0,
                dropped={},
                notes=("skipped: no features left",),
            )
            return

        if all(is_cat) or not any(is_cat):
            self._keep_idx = np.arange(p, dtype=np.intp)
            self.output_names_ = names
            self.report_ = FilterReport(
                stage=self.name,
                n_in=p,
                n_out=p,
                dropped={},
                notes=("single branch active",),
            )
            return

        rows, yc, nc = valid_target_codes(y)
        codes, n_per_col = encode_mixed_columns(
            X[rows], is_cat, num_bins=_CROSS_SU_NUM_BINS, cat_max_bins=self.cfg.cat_max_bins
        )
        mi = [
            miller_madow_mi(codes[:, j], int(n_per_col[j]), yc, nc)
            for j in range(p)
        ]
        self.mi_scores_ = {names[j]: float(mi[j]) for j in range(p)}

        order = sorted(range(p), key=lambda j: (-mi[j], j))
        kept: list[int] = []
        dropped: dict[str, str] = {}
        threshold = self.cfg.cross_su_threshold

        for cand in order:
            cand_code = codes[:, cand]
            cand_nb = int(n_per_col[cand])
            cand_is_cat = is_cat[cand]
            dup_of: str | None = None
            dup_su = 0.0
            for k in kept:
                if is_cat[k] == cand_is_cat:
                    continue
                su = symmetric_uncertainty(
                    cand_code, cand_nb, codes[:, k], int(n_per_col[k])
                )
                if su > threshold:
                    dup_of = names[k]
                    dup_su = su
                    break
            if dup_of is not None:
                dropped[names[cand]] = (
                    f"cross-branch SU {dup_su:.3f} > cross_su_threshold {threshold} "
                    f"with '{dup_of}'"
                )
            else:
                kept.append(cand)

        kept.sort()
        self._keep_idx = np.asarray(kept, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in kept)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=p,
            n_out=len(self.output_names_),
            dropped=dropped,
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)


class RegimeSynergyFilter(BaseFeatureFilter):
    """Keep features passing causal regime survival or belonging to a synergistic pair.

    Tests regime-conditional MI with ``chi2(0.99, df)`` debiasing on causal Bull/Bear/
    Sideways regimes derived from ``h=1`` returns, and checks cross-type and intra-type
    pair synergy on the balanced pool of top ``synergy_top_k_per_branch`` columns per
    branch ranked by Miller-Madow MI.
    """

    name: ClassVar[str] = "f5_regime_synergy"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mi_by_regime_: dict[str, dict[int, float]] = {}
        self.synergy_pairs_: tuple[tuple[str, str], ...] = ()
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        p = len(names)
        is_cat = resolve_is_categorical(ctx, p, self.name)
        self.mi_by_regime_ = {}
        self.synergy_pairs_ = ()

        if p == 0:
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name,
                n_in=0,
                n_out=0,
                dropped={},
                notes=("skipped: no features left",),
            )
            return

        col = self.cfg.ic_horizons.get(_H1)
        if col is None or col not in ctx.labels_aux:
            self._keep_idx = np.arange(p, dtype=np.intp)
            self.output_names_ = names
            self.report_ = FilterReport(
                stage=self.name,
                n_in=p,
                n_out=p,
                dropped={},
                notes=("skipped: h=1 missing from ic_horizons/labels_aux",),
            )
            return

        ret = np.asarray(ctx.labels_aux[col], dtype=np.float32)
        if ret.shape != (X.shape[0],):
            raise InvalidDataError(
                f"{self.name}: labels_aux['{col}'] has shape {ret.shape}, "
                f"expected ({X.shape[0]},)"
            )

        rows, yc, nc = valid_target_codes(y)
        regime = label_regimes(ret, window=self.cfg.rolling_window, band=0.5)[rows]
        codes, n_per_col = encode_mixed_columns(
            X[rows], is_cat, num_bins=_REGIME_NUM_BINS, cat_max_bins=_REGIME_CAT_MAX_BINS
        )

        chi2_cache: dict[int, float] = {}

        def _chi2_crit(df: int) -> float:
            val = chi2_cache.get(df)
            if val is None:
                val = float(chi2.ppf(_NULL_QUANTILE, df))
                chi2_cache[df] = val
            return val

        notes: list[str] = []
        mi_reg: dict[str, dict[int, float]] = {nm: {} for nm in names}
        n_valid_regimes = 0
        for r in _REGIMES:
            mask = regime == r
            cnt = int(mask.sum())
            if cnt < _MIN_REGIME_SAMPLES:
                notes.append(
                    f"regime {r} ({_REGIME_NAMES[r]}) has {cnt} valid samples "
                    f"< {_MIN_REGIME_SAMPLES}: skipped"
                )
                continue
            n_valid_regimes += 1
            c_eff = int(np.unique(yc[mask]).size)
            yc_m = yc[mask]
            for j, nm in enumerate(names):
                cm = codes[mask, j]
                b_eff_r = int(np.unique(cm).size)
                df = (b_eff_r - 1) * (c_eff - 1)
                null = _chi2_crit(df) / (2.0 * cnt) if df > 0 else 0.0
                mi_raw = contingency_mi(cm, int(n_per_col[j]), yc_m, nc)
                mi_reg[nm][r] = max(0.0, mi_raw - null)

        if n_valid_regimes == 0:
            notes.append("no regime has enough samples: MI gate keeps all features")

        overall_plugin = np.asarray(
            [contingency_mi(codes[:, j], int(n_per_col[j]), yc, nc) for j in range(p)],
            dtype=np.float64,
        )
        overall_mm = np.asarray(
            [miller_madow_mi(codes[:, j], int(n_per_col[j]), yc, nc) for j in range(p)],
            dtype=np.float64,
        )

        k_branch = self.cfg.synergy_top_k_per_branch
        num_cols = [j for j in range(p) if not is_cat[j]]
        cat_cols = [j for j in range(p) if is_cat[j]]
        top_num = sorted(num_cols, key=lambda j: (-overall_mm[j], j))[:k_branch]
        top_cat = sorted(cat_cols, key=lambda j: (-overall_mm[j], j))[:k_branch]
        pool = sorted(top_num + top_cat)

        n_valid = int(yc.size)
        b_eff = [int(np.unique(codes[:, j]).size) for j in range(p)]
        pairs: list[tuple[int, int]] = []
        for a, i in enumerate(pool):
            nb_i = int(n_per_col[i])
            for j in pool[a + 1 :]:
                df_ij = (b_eff[i] - 1) * (b_eff[j] - 1) * (nc - 1)
                if df_ij <= 0:
                    continue
                nb_j = int(n_per_col[j])
                joint = codes[:, i] * nb_j + codes[:, j]
                gain = (
                    contingency_mi(joint, nb_i * nb_j, yc, nc)
                    - overall_plugin[i]
                    - overall_plugin[j]
                    - _chi2_crit(df_ij) / (2.0 * n_valid)
                )
                if gain > self.cfg.synergy_delta:
                    pairs.append((i, j))
        protected = {idx for pair in pairs for idx in pair}

        req_regimes = min(self.cfg.min_surviving_regimes, n_valid_regimes)
        keep: list[int] = []
        dropped: dict[str, str] = {}
        for j, nm in enumerate(names):
            surviving = sum(1 for v in mi_reg[nm].values() if v > self.cfg.mi_floor)
            if n_valid_regimes == 0 or surviving >= req_regimes or j in protected:
                keep.append(j)
            else:
                dropped[nm] = (
                    f"surviving regimes {surviving} < {req_regimes} "
                    f"(mi_floor={self.cfg.mi_floor:.4g}) and not in a synergy pair"
                )

        self.mi_by_regime_ = mi_reg
        self.synergy_pairs_ = tuple((names[i], names[j]) for i, j in pairs)
        self._keep_idx = np.asarray(keep, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in keep)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=p,
            n_out=len(self.output_names_),
            dropped=dropped,
            notes=tuple(notes),
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)
