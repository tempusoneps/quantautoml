"""F1_cat: categorical branch triage (exclude patterns, NaN ratio, Train vocab remap)."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.types import FilterReport
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext


class CategoricalTriageFilter(BaseFeatureFilter):
    """Filter categorical columns and remap Train-observed values to dense ``0..K-1``.

    ``vocab_`` is keyed by input column index ``j`` of ``X_cat`` (matching ``keep_idx_``)
    and holds the sorted exact ``float32`` values observed on ``Train`` so ONNX export
    can emit ``Equal(col, train_vals)`` with bit-identical semantics. ``NaN``, ``+-Inf``,
    and unseen finite values map to ``np.float32(np.nan)``.
    """

    name: ClassVar[str] = "f1_cat"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self.vocab_: dict[int, tuple[float, ...]] = {}

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        if not names:
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.vocab_ = {}
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name,
                n_in=0,
                n_out=0,
                dropped={},
                notes=("skipped: no features left",),
            )
            return

        missing_mask = ~np.isfinite(X)
        nan_ratio = (
            missing_mask.mean(axis=0)
            if X.shape[0] > 0
            else np.ones(X.shape[1], dtype=np.float64)
        )

        dropped: dict[str, str] = {}
        keep: list[int] = []
        vocab: dict[int, tuple[float, ...]] = {}
        patterns = self.cfg.exclude_patterns

        for j, name in enumerate(names):
            matched_pat = next((p for p in patterns if p in name), None)
            if matched_pat is not None:
                dropped[name] = f"excluded by pattern '{matched_pat}'"
                continue
            if missing_mask[:, j].all():
                dropped[name] = "all NaN"
                continue
            if nan_ratio[j] > self.cfg.cat_max_nan_ratio:
                dropped[name] = (
                    f"nan_ratio {nan_ratio[j]:.4f} > cat_max_nan_ratio "
                    f"{self.cfg.cat_max_nan_ratio}"
                )
                continue

            valid = X[~missing_mask[:, j], j]
            rounded = np.round(valid).astype(np.float32)
            # Normalize -0.0 to +0.0 before unique() so vocab keys stay canonical.
            rounded = np.where(rounded == 0.0, np.float32(0.0), rounded)
            train_vals = np.unique(rounded)

            has_nan = bool(missing_mask[:, j].any())
            n_states = int(train_vals.size) + (1 if has_nan else 0)
            if n_states < 2:
                dropped[name] = "constant (< 2 effective states)"
                continue

            keep.append(j)
            vocab[j] = tuple(float(v) for v in train_vals)

        self._keep_idx = np.asarray(keep, dtype=np.intp)
        self.vocab_ = vocab
        self.output_names_ = tuple(names[j] for j in keep)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=len(names),
            n_out=len(self.output_names_),
            dropped=dropped,
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        n_rows = X.shape[0]
        n_out = len(self._keep_idx)
        out = np.full((n_rows, n_out), np.nan, dtype=np.float32)
        if n_rows == 0 or n_out == 0:
            return out

        for out_pos, j in enumerate(self._keep_idx):
            vals = np.asarray(self.vocab_[int(j)], dtype=np.float32)
            col = X[:, j]
            finite = np.isfinite(col)
            if not finite.any():
                continue
            col_f = col[finite]
            idx = np.searchsorted(vals, col_f, side="left")
            in_bounds = idx < vals.size
            matched = np.zeros(col_f.shape, dtype=bool)
            matched[in_bounds] = col_f[in_bounds] == vals[idx[in_bounds]]
            mapped = np.full(col_f.shape, np.nan, dtype=np.float32)
            mapped[matched] = idx[matched].astype(np.float32)
            out[finite, out_pos] = mapped
        return out
