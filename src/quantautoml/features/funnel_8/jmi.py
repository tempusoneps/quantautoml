"""F8: greedy Joint Mutual Information (JMI) feature selection."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.types import FilterReport, TaskType
from quantautoml.features.base._binning import contingency_mi, quantile_bin_codes
from quantautoml.features.base import BaseFeatureFilter, FitContext

_MID_NAN_LABEL = -1
_N_BINS = 10


class JMIFeatureSelector(BaseFeatureFilter):
    """Greedy JMI: keep up to ``max(min_features, round(n_initial * max_features_ratio))`` best features.

    Every feature is discretized into 10 quantile bins (edges from the Train rows with
    ``y != -1``; duplicate edges collapse into fewer bins; constant / all-NaN columns
    become a single non-empty bin with MI 0). Rows with ``y == -1`` are masked out of every MI.
    MI is the plug-in estimate in nats (equal to ``sklearn.metrics.mutual_info_score``).
    The first pick maximizes ``I(f; Y)`` (``mi_``; tie -> earlier column). Each next pick
    maximizes ``J(f) = sum_{s in S} I(f, s; Y)`` over the selected set ``S`` (joint code
    ``bin_f * n_bins_s + bin_s``), ties broken by larger ``I(f; Y)`` then earlier column.
    ``J`` is updated incrementally (one joint MI per candidate per step).

    Standard JMI caveat: ``J`` only sums pairwise terms with *selected* features, so
    redundancy/synergy of higher order (3+ features) is not modelled, and candidates
    compete only against what has already been chosen.

    ``selected_order_`` is the greedy order; ``output_names_`` lists the same features in
    the original column order and ``transform`` only selects those columns.
    """

    name: ClassVar[str] = "f8_jmi"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.selected_order_: tuple[str, ...] = ()
        self.mi_: dict[str, float] = {}
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    @staticmethod
    def _greedy(
        codes: NDArray[np.intp],
        n_bins: NDArray[np.intp],
        yc: NDArray[np.intp],
        nc: int,
        marginal: NDArray[np.float64],
        k: int,
        *,
        regime_only_mask: NDArray[np.bool_] | None = None,
        regime_budget: int | None = None,
    ) -> list[int]:
        """Greedy JMI order of up to ``k`` column indices with optional regime_only quota."""
        p = marginal.size
        if k == 0 or p == 0:
            return []

        def _eligible(pool: set[int], n_reg: int) -> list[int]:
            if regime_only_mask is None or regime_budget is None:
                return list(pool)
            return [j for j in pool if (not bool(regime_only_mask[j])) or n_reg < regime_budget]

        remaining = set(range(p))
        n_reg = 0
        first_pool = _eligible(remaining, n_reg)
        if not first_pool:
            return []
        first = min(first_pool, key=lambda j: (-marginal[j], j))
        order = [first]
        remaining.discard(first)
        if regime_only_mask is not None and bool(regime_only_mask[first]):
            n_reg += 1

        score = np.zeros(p, dtype=np.float64)
        while len(order) < k and remaining:
            s = order[-1]
            for f in remaining:
                joint = codes[:, f] * n_bins[s] + codes[:, s]
                score[f] += contingency_mi(joint, int(n_bins[f] * n_bins[s]), yc, nc)
            elig = _eligible(remaining, n_reg)
            if not elig:
                break
            best = min(elig, key=lambda j: (-score[j], -marginal[j], j))
            order.append(best)
            remaining.discard(best)
            if regime_only_mask is not None and bool(regime_only_mask[best]):
                n_reg += 1
        return order

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        p = len(names)
        n_base = ctx.n_initial_features if ctx.n_initial_features is not None else p
        target_k = max(self.cfg.min_features, int(round(n_base * self.cfg.max_features_ratio)))
        k = min(target_k, p)
        rows = y != _MID_NAN_LABEL
        classes, yc_raw = np.unique(y[rows], return_inverse=True)
        yc = yc_raw.astype(np.intp)
        nc = max(int(classes.size), 1)
        codes, n_bins = quantile_bin_codes(X[rows], _N_BINS)
        marginal = np.asarray(
            [contingency_mi(codes[:, j], int(n_bins[j]), yc, nc) for j in range(p)],
            dtype=np.float64,
        )

        regime_set = set(ctx.regime_only_features)
        use_quota = (
            ctx.task_type == TaskType.MULTICLASS_CLASSIFICATION and bool(regime_set)
        )
        regime_mask = (
            np.asarray([nm in regime_set for nm in names], dtype=np.bool_)
            if use_quota
            else None
        )
        if not use_quota:
            regime_budget = None
        elif self.cfg.regime_max_ratio == 0.0:
            regime_budget = 0
        else:
            raw_reg_budget = max(1, int(round(n_base * self.cfg.regime_max_ratio)))
            regime_budget = min(raw_reg_budget, max(0, target_k - 1))
        order = self._greedy(
            codes,
            n_bins,
            yc,
            nc,
            marginal,
            k,
            regime_only_mask=regime_mask,
            regime_budget=regime_budget,
        )

        chosen = set(order)
        dropped: dict[str, str] = {}
        for j, nm in enumerate(names):
            if j not in chosen:
                if use_quota and nm in regime_set and len(order) < k:
                    dropped[nm] = (
                        f"not selected by JMI (regime_max_ratio={self.cfg.regime_max_ratio} -> "
                        f"budget={regime_budget} reached)"
                    )
                else:
                    dropped[nm] = (
                        f"not selected by JMI (rank > target_k={target_k} from "
                        f"max_features_ratio={self.cfg.max_features_ratio}, n_initial={n_base})"
                    )
        notes: tuple[str, ...] = ()
        if dropped:
            notes = (
                f"truncated {p} features to target_k={target_k} "
                f"(max_features_ratio={self.cfg.max_features_ratio}, n_initial={n_base})",
            )

        self.mi_ = {nm: float(marginal[j]) for j, nm in enumerate(names)}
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
