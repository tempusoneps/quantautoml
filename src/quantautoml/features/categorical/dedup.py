"""F4_cat: greedy categorical deduplication via Symmetric Uncertainty."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.types import FilterReport
from quantautoml.features.base._binning import (
    categorical_bin_codes,
    miller_madow_mi,
    symmetric_uncertainty,
)
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext


class CategoricalDedupFilter(BaseFeatureFilter):
    """Drop redundant categorical columns greedily by Symmetric Uncertainty (Train only).

    Candidates are ranked by descending Miller-Madow MI against valid labels (``y != -1``)
    with ``NaN`` kept as a dedicated ``MISSING`` state; original column order is restored
    at output.
    """

    name: ClassVar[str] = "f4_cat_dedup"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self.mi_scores_: dict[str, float] = {}

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        if not names:
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.mi_scores_ = {}
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name,
                n_in=0,
                n_out=0,
                dropped={},
                notes=("skipped: no features left",),
            )
            return

        valid = y != -1
        Xv = X[valid]
        yv = y[valid]
        _, yc_raw = np.unique(yv, return_inverse=True)
        yc = yc_raw.astype(np.intp, copy=False)
        nc = int(yc.max()) + 1 if yc.size > 0 else 0

        codes, n_per_col = categorical_bin_codes(Xv, max_bins=self.cfg.cat_max_bins)
        mi = [
            miller_madow_mi(codes[:, j], int(n_per_col[j]), yc, nc)
            for j in range(len(names))
        ]
        self.mi_scores_ = {names[j]: float(mi[j]) for j in range(len(names))}

        order = sorted(range(len(names)), key=lambda j: (-mi[j], j))
        kept: list[int] = []
        dropped: dict[str, str] = {}
        threshold = self.cfg.cat_su_threshold

        for cand in order:
            cand_code = codes[:, cand]
            cand_nb = int(n_per_col[cand])
            dup_of: str | None = None
            dup_su = 0.0
            for k in kept:
                su = symmetric_uncertainty(
                    cand_code, cand_nb, codes[:, k], int(n_per_col[k])
                )
                if su > threshold:
                    dup_of = names[k]
                    dup_su = su
                    break
            if dup_of is not None:
                dropped[names[cand]] = (
                    f"SU {dup_su:.3f} > cat_su_threshold {threshold} with '{dup_of}'"
                )
            else:
                kept.append(cand)

        kept.sort()
        self._keep_idx = np.asarray(kept, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in kept)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=len(names),
            n_out=len(self.output_names_),
            dropped=dropped,
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)
