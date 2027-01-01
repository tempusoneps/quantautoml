"""F6: greedy Miller-Madow Joint Mutual Information (JMI) feature selection."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.types import FilterReport
from quantautoml.features.base._binning import miller_madow_mi
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext
from quantautoml.features.merged.merge_synergy import (
    encode_mixed_columns,
    resolve_is_categorical,
    valid_target_codes,
)

_JMI_NUM_BINS = 10


class JMIFeatureSelector(BaseFeatureFilter):
    """Greedy Miller-Madow JMI selector over merged numeric and categorical features.

    Selects up to ``min(p, cfg.max_features)`` features maximizing incremental
    Miller-Madow joint mutual information ``J(f) = sum_{s in S} I_MM(f, s; Y)``
    on ``y != -1``. Stores greedy order in ``selected_order_`` while restoring the
    original column order in ``output_names_`` and ``transform()``.
    """

    name: ClassVar[str] = "f6_jmi"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.selected_order_: tuple[str, ...] = ()
        self.mi_: dict[str, float] = {}
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        p = len(names)
        is_cat = resolve_is_categorical(ctx, p, self.name)
        self.selected_order_ = ()
        self.mi_ = {}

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

        target_k = min(p, self.cfg.max_features)
        rows, yc, nc = valid_target_codes(y)
        codes, n_bins = encode_mixed_columns(
            X[rows], is_cat, num_bins=_JMI_NUM_BINS, cat_max_bins=self.cfg.jmi_cat_max_bins
        )
        marginal = np.asarray(
            [miller_madow_mi(codes[:, j], int(n_bins[j]), yc, nc) for j in range(p)],
            dtype=np.float64,
        )

        first = min(range(p), key=lambda j: (-marginal[j], j))
        order = [first]
        remaining = set(range(p)) - {first}
        score = np.zeros(p, dtype=np.float64)

        while len(order) < target_k and remaining:
            s = order[-1]
            ns = int(n_bins[s])
            s_code = codes[:, s]
            for f in remaining:
                joint = codes[:, f] * ns + s_code
                score[f] += miller_madow_mi(joint, int(n_bins[f]) * ns, yc, nc)
            best = min(remaining, key=lambda j: (-score[j], -marginal[j], j))
            order.append(best)
            remaining.discard(best)

        chosen = set(order)
        dropped = {
            names[j]: f"not selected by JMI (rank > max_features={self.cfg.max_features})"
            for j in range(p)
            if j not in chosen
        }
        notes: tuple[str, ...] = (
            (f"truncated {p} features to max_features={self.cfg.max_features}",)
            if dropped
            else ()
        )

        self.mi_ = {names[j]: float(marginal[j]) for j in range(p)}
        self.selected_order_ = tuple(names[j] for j in order)
        self._keep_idx = np.asarray(sorted(order), dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in self._keep_idx)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=p,
            n_out=len(self.output_names_),
            dropped=dropped,
            notes=notes,
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)
