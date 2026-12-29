"""Dual-head GBDT Mix + RRF-ordered dCor feature selector (Train-only, leakage-free)."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import FeatureSelectionError, InvalidDataError
from quantautoml.common.types import FilterReport, TaskType
from quantautoml.features.base import BaseFeatureFilter, FitContext
from quantautoml.features.base.stationarity import calc_temporal_eta2
from quantautoml.features.funnel_8.collinearity import fast_dcor
from quantautoml.features.funnel_8.gbdt_mix import _fit_model_importances
from quantautoml.features.funnel_8.ic_stability import ICStabilityFilter

_RRF_K = 60.0
_UNLABELED = -1


def _gbdt_mix_rank_and_dcor(
    X: NDArray[np.float32],
    y_enc: NDArray[np.int32],
    *,
    X_dcor: NDArray[np.float32],
    cfg: FeaturesConfig,
    is_binary: bool,
    n_classes: int,
    max_keep: int,
    seed_offset: int,
    sample_weight: NDArray[np.float32] | None = None,
) -> tuple[list[int], dict[int, float]]:
    """Run 3-model GBDT importance mix, greedy dCor dedup by RRF score, and cap to max_keep."""
    n, p = X.shape
    if p == 0:
        return [], {}
    finite_mask = np.isfinite(X)
    has_var = False
    for j in range(p):
        col = X[finite_mask[:, j], j]
        if col.size >= 2 and float(np.max(col) - np.min(col)) > 1e-12:
            has_var = True
            break
    if not has_var:
        return [], {}

    models = list(dict.fromkeys(cfg.gbdt_mix_models))
    top_k = min(cfg.gbdt_mix_top_k_per_model, p)
    n_folds = cfg.gbdt_mix_n_folds
    if n_folds <= 1 or n < n_folds * 20:
        slices = [slice(0, n)]
    else:
        edges = np.linspace(0, n, n_folds + 1, dtype=int)
        slices = [slice(int(edges[i]), int(edges[i + 1])) for i in range(n_folds)]
        slices = [sl for sl in slices if np.unique(y_enc[sl]).size >= 2] or [slice(0, n)]

    model_ranks: dict[str, NDArray[np.intp]] = {}
    top_sets: dict[str, set[int]] = {}
    for m_idx, model_name in enumerate(models):
        acc = np.zeros(p, dtype=np.float64)
        n_used = 0
        for f_idx, sl in enumerate(slices):
            y_sl = y_enc[sl]
            sub_classes, y_sub = np.unique(y_sl, return_inverse=True)
            if len(sub_classes) < 2:
                continue
            sw_sl = None if sample_weight is None else sample_weight[sl]
            imp = _fit_model_importances(
                model_name,
                X[sl],
                y_sub.astype(np.int32),
                is_binary=(is_binary or len(sub_classes) == 2),
                n_classes=len(sub_classes),
                n_estimators=cfg.gbdt_mix_n_estimators,
                max_depth=cfg.gbdt_mix_max_depth,
                random_state=cfg.gbdt_mix_random_state + seed_offset + 100 * m_idx + f_idx,
                device=cfg.gbdt_mix_device,
                sample_weight=sw_sl,
            )
            acc += imp
            n_used += 1
        if n_used == 0:
            acc = _fit_model_importances(
                model_name,
                X,
                y_enc,
                is_binary=is_binary,
                n_classes=n_classes,
                n_estimators=cfg.gbdt_mix_n_estimators,
                max_depth=cfg.gbdt_mix_max_depth,
                random_state=cfg.gbdt_mix_random_state + seed_offset + 100 * m_idx,
                device=cfg.gbdt_mix_device,
                sample_weight=sample_weight,
            )
        else:
            acc /= float(n_used)

        order = sorted(range(p), key=lambda j: (-float(acc[j]), j))
        ranks = np.empty(p, dtype=np.intp)
        for rank_pos, col_j in enumerate(order, start=1):
            ranks[col_j] = rank_pos
        model_ranks[model_name] = ranks
        top_sets[model_name] = set(order[:top_k])

    votes = np.array(
        [sum(1 for m in models if j in top_sets[m]) for j in range(p)], dtype=np.int32
    )
    rrf = np.array(
        [sum(1.0 / (_RRF_K + float(model_ranks[m][j])) for m in models) for j in range(p)],
        dtype=np.float64,
    )

    strategy = cfg.gbdt_mix_strategy
    if strategy == "vote":
        candidates = [j for j in range(p) if votes[j] >= cfg.gbdt_mix_min_votes]
        if not candidates:
            candidates = [j for j in range(p) if votes[j] >= 1]
        candidates.sort(key=lambda j: (-int(votes[j]), -float(rrf[j]), j))
    elif strategy == "rrf":
        candidates = [j for j in range(p) if votes[j] >= 1]
        candidates.sort(key=lambda j: (-float(rrf[j]), -int(votes[j]), j))
    else:  # "union"
        candidates = [j for j in range(p) if votes[j] >= 1]
        candidates.sort(key=lambda j: (-int(votes[j]), -float(rrf[j]), j))

    # Greedy dCor deduplication ordered by GBDT RRF score (keeps high-gain features per head)
    kept: list[int] = []
    thr = cfg.dcor_threshold
    for j in candidates:
        if len(kept) >= max_keep:
            break
        col_j = X_dcor[:, j]
        redundant = any(fast_dcor(col_j, X_dcor[:, k]) > thr for k in kept)
        if not redundant:
            kept.append(j)
    return kept, {j: float(rrf[j]) for j in kept}


class DualHeadGBDTFilter(BaseFeatureFilter):
    """Select dedicated Regime and Direction feature subsets via GBDT Mix + RRF-dCor.

    Outputs the ordered union of both subsets so one ``preprocessor.onnx`` serves both heads,
    while recording ``regime_feature_indices_`` and ``direction_feature_indices_`` into the union.
    """

    name: ClassVar[str] = "f3_dual_gbdt"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.regime_feature_indices_: tuple[int, ...] | None = None
        self.direction_feature_indices_: tuple[int, ...] | None = None
        self.regime_features_: tuple[str, ...] | None = None
        self.direction_features_: tuple[str, ...] | None = None
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        n, p = X.shape
        self.regime_feature_indices_ = None
        self.direction_feature_indices_ = None
        self.regime_features_ = None
        self.direction_features_ = None
        if p == 0:
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.output_names_ = ()
            self.report_ = FilterReport(stage=self.name, n_in=0, n_out=0, dropped={}, notes=())
            return

        y_int = np.asarray(y, dtype=np.int32)
        valid = y_int != _UNLABELED
        X_valid = X[valid]
        y_valid = y_int[valid]
        if X_valid.shape[0] == 0:
            raise InvalidDataError(f"{self.name}: no labeled rows in Train")
        classes, y_enc = np.unique(y_valid, return_inverse=True)
        n_classes = int(len(classes))
        if n_classes < 2:
            raise InvalidDataError(
                f"{self.name}: need at least 2 classes in Train, got {n_classes}"
            )

        is_factorizable = (
            ctx.task_type == TaskType.MULTICLASS_CLASSIFICATION
            and n_classes >= 3
            and n_classes % 2 == 1
        )
        if is_factorizable:
            mid = (n_classes - 1) // 2
            z_raw = np.abs(y_enc - mid).astype(np.int32)
            uniq_z, z_inv = np.unique(z_raw, return_inverse=True)
            dir_mask = z_raw >= 1
            y_dir_all = (y_enc > mid).astype(np.int32)
            if (
                uniq_z.size < 2
                or int(dir_mask.sum()) < 2
                or int(np.unique(y_dir_all[dir_mask]).size) < 2
            ):
                is_factorizable = False

        if not is_factorizable:
            kept, _ = _gbdt_mix_rank_and_dcor(
                X_valid,
                y_enc.astype(np.int32),
                X_dcor=X_valid,
                cfg=self.cfg,
                is_binary=(ctx.task_type == TaskType.BINARY_CLASSIFICATION or n_classes == 2),
                n_classes=n_classes,
                max_keep=self.cfg.max_features,
                seed_offset=0,
            )
            kept_sorted = sorted(kept)
            kept_set = set(kept_sorted)
            self._keep_idx = np.asarray(kept_sorted, dtype=np.intp)
            self.output_names_ = tuple(names[j] for j in kept_sorted)
            self.report_ = FilterReport(
                stage=self.name,
                n_in=p,
                n_out=len(kept_sorted),
                dropped={
                    names[j]: "outside f3_dual_gbdt (single-head fallback)"
                    for j in range(p)
                    if j not in kept_set
                },
                notes=("fallback=single_head (non-factorizable target)",),
            )
            return

        # 1. Regime branch: z = |y_enc - mid| with power-balanced sample weights (no F3 IC gate)
        kz = int(uniq_z.size)
        counts = np.bincount(z_inv, minlength=kz).astype(np.float64)
        pi = np.maximum(counts / float(len(z_inv)), 1e-6)
        raw_w = np.power(pi, -self.cfg.dual_regime_balance_power)
        w_per_state = raw_w / max(float(np.sum(pi * raw_w)), 1e-12)
        reg_sw = w_per_state[z_inv].astype(np.float32)

        reg_kept, _ = _gbdt_mix_rank_and_dcor(
            X_valid,
            z_inv.astype(np.int32),
            X_dcor=X_valid,
            cfg=self.cfg,
            is_binary=(kz == 2),
            n_classes=kz,
            max_keep=self.cfg.dual_regime_max_features,
            seed_offset=1000,
            sample_weight=reg_sw,
        )

        # 2. Direction branch: optional F3 ICStabilityFilter + optional temporal eta^2 gate,
        # then binary GBDT Mix on {z >= 1}
        dir_pool = np.arange(p, dtype=np.intp)
        if self.cfg.dual_direction_use_f3:
            f3 = ICStabilityFilter(self.cfg)
            f3.fit(X, y_int, ctx)
            if f3.keep_idx_.size > 0:
                dir_pool = f3.keep_idx_

        dir_eta2_dropped = 0
        if self.cfg.dual_direction_max_temporal_eta2 is not None and dir_pool.size > 0:
            eta2_thr = self.cfg.dual_direction_max_temporal_eta2
            eta2_blocks = self.cfg.temporal_eta2_blocks
            dir_clean = np.asarray(
                [
                    j
                    for j in dir_pool
                    if calc_temporal_eta2(X[:, int(j)].astype(np.float64, copy=False), eta2_blocks)
                    <= eta2_thr
                ],
                dtype=np.intp,
            )
            if dir_clean.size > 0:
                dir_eta2_dropped = int(dir_pool.size - dir_clean.size)
                dir_pool = dir_clean

        X_dir_pool = X_valid[:, dir_pool]
        X_dir_sub = X_dir_pool[dir_mask]
        y_dir_sub = y_dir_all[dir_mask]
        z_dir = z_raw[dir_mask].astype(np.float64)
        dir_w_raw = np.power(z_dir, self.cfg.dual_direction_tier_power)
        if self.cfg.dual_direction_balance_prior:
            z_int = z_raw[dir_mask]
            for tier in np.unique(z_int):
                t_mask = z_int == tier
                pos_mask = t_mask & (y_dir_sub == 1)
                neg_mask = t_mask & (y_dir_sub == 0)
                n_pos = int(np.sum(pos_mask))
                n_neg = int(np.sum(neg_mask))
                if n_pos > 0 and n_neg > 0:
                    n_tot = float(n_pos + n_neg)
                    dir_w_raw[pos_mask] *= 0.5 * n_tot / float(n_pos)
                    dir_w_raw[neg_mask] *= 0.5 * n_tot / float(n_neg)
        dir_sw = (dir_w_raw / max(float(np.mean(dir_w_raw)), 1e-12)).astype(np.float32)

        dir_local_kept, _ = _gbdt_mix_rank_and_dcor(
            X_dir_sub,
            y_dir_sub.astype(np.int32),
            X_dcor=X_dir_pool,
            cfg=self.cfg,
            is_binary=True,
            n_classes=2,
            max_keep=self.cfg.dual_direction_max_features,
            seed_offset=2000,
            sample_weight=dir_sw,
        )
        dir_kept = [int(dir_pool[j]) for j in dir_local_kept]

        if not reg_kept:
            raise FeatureSelectionError("f3_dual_gbdt: regime branch selected 0 features")
        if not dir_kept:
            raise FeatureSelectionError("f3_dual_gbdt: direction branch selected 0 features")

        union_sorted = sorted(set(reg_kept) | set(dir_kept))
        pos_in_union = {orig_j: u_idx for u_idx, orig_j in enumerate(union_sorted)}
        reg_union_idx = tuple(pos_in_union[j] for j in sorted(reg_kept))
        dir_union_idx = tuple(pos_in_union[j] for j in sorted(dir_kept))
        overlap = len(set(reg_kept) & set(dir_kept))

        union_set = set(union_sorted)
        self._keep_idx = np.asarray(union_sorted, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in union_sorted)
        self.regime_feature_indices_ = reg_union_idx
        self.direction_feature_indices_ = dir_union_idx
        self.regime_features_ = tuple(self.output_names_[i] for i in reg_union_idx)
        self.direction_features_ = tuple(self.output_names_[i] for i in dir_union_idx)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=p,
            n_out=len(union_sorted),
            dropped={
                names[j]: "outside f3_dual_gbdt (neither regime nor direction branch)"
                for j in range(p)
                if j not in union_set
            },
            notes=(
                f"regime={len(reg_union_idx)}, direction={len(dir_union_idx)}, "
                f"overlap={overlap}, union={len(union_sorted)}, "
                f"dir_use_f3={self.cfg.dual_direction_use_f3}, "
                f"dir_eta2_dropped={dir_eta2_dropped}",
            ),
        )

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)
