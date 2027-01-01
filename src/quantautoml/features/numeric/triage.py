"""F1_num: numeric branch triage (exclude patterns, NaN ratio, optional winsorization)."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.types import FilterReport
from quantautoml.features.base.filter import BaseFeatureFilter, FitContext


class NumericTriageFilter(BaseFeatureFilter):
    """Filter numeric columns by name exclusion and NaN ratio, with optional Clip (Train only).

    ``clip_bounds_`` is keyed by input column index ``j`` of ``X_num`` (matching ``keep_idx_``)
    so downstream ONNX compilation can compose original column indices cleanly.
    ``NaN`` values are preserved during winsorization; no ``is_nan_*`` columns are emitted.
    """

    name: ClassVar[str] = "f1_num"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self.clip_bounds_: dict[int, tuple[float, float]] = {}

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        if not names:
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.clip_bounds_ = {}
            self.output_names_ = ()
            self.report_ = FilterReport(
                stage=self.name,
                n_in=0,
                n_out=0,
                dropped={},
                notes=("skipped: no features left",),
            )
            return

        nan_mask = np.isnan(X)
        nan_ratio = (
            nan_mask.mean(axis=0)
            if X.shape[0] > 0
            else np.ones(X.shape[1], dtype=np.float64)
        )

        dropped: dict[str, str] = {}
        keep: list[int] = []
        patterns = self.cfg.exclude_patterns
        for j, name in enumerate(names):
            matched_pat = next((p for p in patterns if p in name), None)
            if matched_pat is not None:
                dropped[name] = f"excluded by pattern '{matched_pat}'"
            elif nan_mask[:, j].all():
                dropped[name] = "all NaN"
            elif nan_ratio[j] > self.cfg.num_max_nan_ratio:
                dropped[name] = (
                    f"nan_ratio {nan_ratio[j]:.3f} > num_max_nan_ratio "
                    f"{self.cfg.num_max_nan_ratio}"
                )
            else:
                keep.append(j)

        clip_bounds: dict[int, tuple[float, float]] = {}
        if self.cfg.winsorize_quantiles is not None:
            q_lo, q_hi = self.cfg.winsorize_quantiles
            for j in keep:
                observed = X[~nan_mask[:, j], j]
                if observed.size < 2:
                    continue
                lo_f64, hi_f64 = np.quantile(observed.astype(np.float64), [q_lo, q_hi])
                lo_f32, hi_f32 = np.float32(lo_f64), np.float32(hi_f64)
                if np.isfinite(lo_f32) and np.isfinite(hi_f32) and hi_f32 > lo_f32:
                    clip_bounds[j] = (float(lo_f32), float(hi_f32))

        self._keep_idx = np.asarray(keep, dtype=np.intp)
        self.clip_bounds_ = clip_bounds
        self.output_names_ = tuple(names[j] for j in keep)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=len(names),
            n_out=len(self.output_names_),
            dropped=dropped,
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        out = np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)
        for out_pos, j in enumerate(self._keep_idx):
            bounds = self.clip_bounds_.get(int(j))
            if bounds is None:
                continue
            lo = np.float32(bounds[0])
            hi = np.float32(bounds[1])
            col = out[:, out_pos]
            out[:, out_pos] = np.where(
                np.isnan(col), np.float32(np.nan), np.clip(col, lo, hi)
            )
        return out
