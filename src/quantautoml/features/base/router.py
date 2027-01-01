"""F0 TypeRouter: partition features into numeric and categorical branches on Train."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import FeatureSelectionError, InvalidDataError
from quantautoml.common.types import FilterReport
from quantautoml.features.base.filter import FitContext


class TypeRouter:
    """Route columns into ``numeric`` vs ``categorical`` branches using Train stats only."""

    stage: str = "f0_router"

    def __init__(self, cfg: FeaturesConfig) -> None:
        self._cfg = cfg
        self.is_fitted_: bool = False
        self.num_idx_: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self.cat_idx_: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self.num_names_: tuple[str, ...] = ()
        self.cat_names_: tuple[str, ...] = ()
        self.report_: FilterReport | None = None
        self._n_features_in: int = 0

    def fit(self, X: NDArray[np.float32], ctx: FitContext) -> Self:
        if X.ndim != 2:
            raise InvalidDataError(f"{self.stage}: X must be 2-D, got ndim={X.ndim}")
        if X.dtype != np.float32:
            raise InvalidDataError(f"{self.stage}: X must be float32, got {X.dtype}")
        if len(ctx.feature_names) != X.shape[1]:
            raise InvalidDataError(
                f"{self.stage}: {len(ctx.feature_names)} feature names for {X.shape[1]} columns"
            )

        bool_set = set(ctx.bool_columns)
        str_set = set(ctx.string_columns)
        num_idx: list[int] = []
        cat_idx: list[int] = []
        num_names: list[str] = []
        cat_names: list[str] = []

        for j, name in enumerate(ctx.feature_names):
            is_cat = name in bool_set or name in str_set
            if not is_cat:
                col = X[:, j]
                valid = col[np.isfinite(col)]
                if valid.size > 0:
                    rounded = np.round(valid)
                    if (
                        bool(np.all(valid == rounded))
                        and int(np.unique(rounded).size) <= self._cfg.cat_max_unique
                    ):
                        is_cat = True
            if is_cat:
                cat_idx.append(j)
                cat_names.append(name)
            else:
                num_idx.append(j)
                num_names.append(name)

        self.num_idx_ = np.asarray(num_idx, dtype=np.intp)
        self.cat_idx_ = np.asarray(cat_idx, dtype=np.intp)
        self.num_names_ = tuple(num_names)
        self.cat_names_ = tuple(cat_names)
        self._n_features_in = X.shape[1]
        self.report_ = FilterReport(
            stage=self.stage,
            n_in=self._n_features_in,
            n_out=self._n_features_in,
            dropped={},
            notes=(f"numeric={len(num_idx)}", f"categorical={len(cat_idx)}"),
        )
        self.is_fitted_ = True
        return self

    def split(self, X: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        if not self.is_fitted_:
            raise FeatureSelectionError(f"{self.stage}: split called before fit")
        if X.ndim != 2 or X.shape[1] != self._n_features_in:
            raise FeatureSelectionError(
                f"{self.stage}: expected {self._n_features_in} columns, got shape {X.shape}"
            )
        if X.dtype != np.float32:
            raise FeatureSelectionError(f"{self.stage}: X must be float32, got {X.dtype}")
        return X[:, self.num_idx_], X[:, self.cat_idx_]
