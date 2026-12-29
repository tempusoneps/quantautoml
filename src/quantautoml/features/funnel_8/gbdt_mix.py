"""F4: GBDT 3-model importance mix feature selector (Train-only, leakage-free)."""

from __future__ import annotations

import shutil
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import FilterReport, TaskType
from quantautoml.features.base import BaseFeatureFilter, FitContext

_RRF_K = 60.0


def _resolve_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        return "cuda"
    return "cuda" if shutil.which("nvidia-smi") is not None else "cpu"


def _fit_model_importances(
    model_name: str,
    X: NDArray[np.float32],
    y: NDArray[np.int32],
    *,
    is_binary: bool,
    n_classes: int,
    n_estimators: int,
    max_depth: int,
    random_state: int,
    device: str,
    sample_weight: NDArray[np.float32] | None = None,
) -> NDArray[np.float64]:
    """Fit a lightweight regularized GBDT on ``(X, y)`` and return normalized importances."""
    p = X.shape[1]
    if p == 0:
        return np.zeros(0, dtype=np.float64)
    finite_mask = np.isfinite(X)
    has_var = False
    for j in range(p):
        col = X[finite_mask[:, j], j]
        if col.size >= 2 and float(np.max(col) - np.min(col)) > 1e-12:
            has_var = True
            break
    if not has_var:
        return np.zeros(p, dtype=np.float64)
    resolved = _resolve_device(device)
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)
    fit_kwargs: dict[str, object] = {} if sw is None else {"sample_weight": sw}
    if model_name == "lightgbm":
        import lightgbm as lgb

        clf = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            num_leaves=min(31, max(4, (1 << max_depth) - 1)),
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
            importance_type="gain",
            objective="binary" if is_binary else "multiclass",
            **({} if is_binary else {"num_class": n_classes}),
        )
        clf.fit(X, y, **fit_kwargs)
        raw = np.asarray(clf.feature_importances_, dtype=np.float64)
    elif model_name == "xgboost":
        import xgboost as xgb

        clf = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
            importance_type="gain",
            tree_method="hist",
            device="cuda" if resolved == "cuda" else "cpu",
            objective="binary:logistic" if is_binary else "multi:softprob",
        )
        clf.fit(X, y, **fit_kwargs)
        raw = np.asarray(clf.feature_importances_, dtype=np.float64)
    elif model_name == "catboost":
        from catboost import CatBoostClassifier

        clf = CatBoostClassifier(
            iterations=n_estimators,
            depth=min(max_depth, 8),
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            random_seed=random_state,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
            task_type="GPU" if resolved == "cuda" else "CPU",
            loss_function="Logloss" if is_binary else "MultiClass",
        )
        clf.fit(X, y, **fit_kwargs)
        raw = np.asarray(clf.get_feature_importance(), dtype=np.float64)
    else:
        raise InvalidDataError(f"f4_gbdt_mix: unsupported model '{model_name}'")

    if raw.shape != (p,):
        raw = np.resize(raw, p).astype(np.float64)
    raw = np.where(np.isfinite(raw) & (raw > 0.0), raw, 0.0)
    total = float(raw.sum())
    return raw / total if total > 0.0 else raw


class GBDTImportanceMixFilter(BaseFeatureFilter):
    """F4: Select features by mixing top-K importances across XGBoost, CatBoost and LightGBM.

    Fits lightweight regularized GBDT models strictly on ``Train`` (optionally averaged
    across ``gbdt_mix_n_folds`` chronological blocks), extracts each model's top
    ``gbdt_mix_top_k_per_model`` features, and combines them using
    ``gbdt_mix_strategy`` (``"union"``, ``"rrf"``, or ``"vote"``).
    """

    name: ClassVar[str] = "f4_gbdt_mix"

    def __init__(self, cfg: FeaturesConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.importances_: dict[str, dict[str, float]] = {}
        self.top_per_model_: dict[str, tuple[str, ...]] = {}
        self.votes_: dict[str, int] = {}
        self.rrf_scores_: dict[str, float] = {}
        self._keep_idx: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def _fit(self, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext) -> None:
        names = ctx.feature_names
        n, p = X.shape
        if p == 0:
            self._keep_idx = np.empty(0, dtype=np.intp)
            self.output_names_ = ()
            self.report_ = FilterReport(stage=self.name, n_in=0, n_out=0, dropped={}, notes=())
            return

        classes, y_enc = np.unique(np.asarray(y, dtype=np.int32), return_inverse=True)
        if len(classes) < 2:
            raise InvalidDataError(
                f"{self.name}: need at least 2 classes in Train, got {len(classes)}"
            )
        y_enc = y_enc.astype(np.int32)
        is_binary = ctx.task_type == TaskType.BINARY_CLASSIFICATION or len(classes) == 2

        slices = self._temporal_slices(n, y_enc)
        top_k = min(self.cfg.gbdt_mix_top_k_per_model, p)
        models = list(dict.fromkeys(self.cfg.gbdt_mix_models))

        model_imp: dict[str, NDArray[np.float64]] = {}
        model_ranks: dict[str, NDArray[np.intp]] = {}
        top_sets: dict[str, set[int]] = {}
        top_per_model: dict[str, tuple[str, ...]] = {}

        for m_idx, model_name in enumerate(models):
            acc = np.zeros(p, dtype=np.float64)
            n_used = 0
            for f_idx, sl in enumerate(slices):
                y_sl = y_enc[sl]
                sub_classes, y_sub = np.unique(y_sl, return_inverse=True)
                if len(sub_classes) < 2:
                    continue
                imp = _fit_model_importances(
                    model_name,
                    X[sl],
                    y_sub.astype(np.int32),
                    is_binary=(is_binary or len(sub_classes) == 2),
                    n_classes=len(sub_classes),
                    n_estimators=self.cfg.gbdt_mix_n_estimators,
                    max_depth=self.cfg.gbdt_mix_max_depth,
                    random_state=self.cfg.gbdt_mix_random_state + 100 * m_idx + f_idx,
                    device=self.cfg.gbdt_mix_device,
                )
                acc += imp
                n_used += 1
            if n_used == 0:
                acc = _fit_model_importances(
                    model_name,
                    X,
                    y_enc,
                    is_binary=is_binary,
                    n_classes=len(classes),
                    n_estimators=self.cfg.gbdt_mix_n_estimators,
                    max_depth=self.cfg.gbdt_mix_max_depth,
                    random_state=self.cfg.gbdt_mix_random_state + 100 * m_idx,
                    device=self.cfg.gbdt_mix_device,
                )
            else:
                acc /= float(n_used)

            order = sorted(range(p), key=lambda j: (-float(acc[j]), j))
            ranks = np.empty(p, dtype=np.intp)
            for rank_pos, col_j in enumerate(order, start=1):
                ranks[col_j] = rank_pos

            top_idx = order[:top_k]
            model_imp[model_name] = acc
            model_ranks[model_name] = ranks
            top_sets[model_name] = set(top_idx)
            top_per_model[model_name] = tuple(names[j] for j in top_idx)

        votes = np.array(
            [sum(1 for m in models if j in top_sets[m]) for j in range(p)], dtype=np.int32
        )
        rrf = np.array(
            [sum(1.0 / (_RRF_K + float(model_ranks[m][j])) for m in models) for j in range(p)],
            dtype=np.float64,
        )

        notes: list[str] = [
            f"strategy={self.cfg.gbdt_mix_strategy}, models={','.join(models)}, "
            f"top_k_per_model={top_k}, n_folds={len(slices)}"
        ]
        strategy = self.cfg.gbdt_mix_strategy
        if strategy == "union":
            selected = [j for j in range(p) if votes[j] >= 1]
            selected.sort(key=lambda j: (-int(votes[j]), -float(rrf[j]), j))
            if self.cfg.gbdt_mix_max_features is not None:
                selected = selected[: self.cfg.gbdt_mix_max_features]
        elif strategy == "rrf":
            selected = [j for j in range(p) if votes[j] >= 1]
            selected.sort(key=lambda j: (-float(rrf[j]), -int(votes[j]), j))
            cap = self.cfg.gbdt_mix_max_features or top_k
            selected = selected[:cap]
        else:  # "vote"
            min_v = self.cfg.gbdt_mix_min_votes
            selected = [j for j in range(p) if votes[j] >= min_v]
            if not selected:
                notes.append(f"no feature reached min_votes={min_v}; fell back to top union")
                selected = [j for j in range(p) if votes[j] >= 1]
            selected.sort(key=lambda j: (-int(votes[j]), -float(rrf[j]), j))
            if self.cfg.gbdt_mix_max_features is not None:
                selected = selected[: self.cfg.gbdt_mix_max_features]

        selected_set = set(selected)
        dropped = {
            names[j]: f"outside f4_gbdt_mix ({strategy}, votes={int(votes[j])}/{len(models)})"
            for j in range(p)
            if j not in selected_set
        }

        self.importances_ = {
            m: {names[j]: float(model_imp[m][j]) for j in range(p)} for m in models
        }
        self.top_per_model_ = top_per_model
        self.votes_ = {names[j]: int(votes[j]) for j in range(p)}
        self.rrf_scores_ = {names[j]: float(rrf[j]) for j in range(p)}
        self._keep_idx = np.asarray(selected, dtype=np.intp)
        self.output_names_ = tuple(names[j] for j in selected)
        self.report_ = FilterReport(
            stage=self.name,
            n_in=p,
            n_out=len(selected),
            dropped=dropped,
            notes=tuple(notes),
        )

    def _temporal_slices(self, n: int, y_enc: NDArray[np.int32]) -> list[slice]:
        n_folds = self.cfg.gbdt_mix_n_folds
        if n_folds <= 1 or n < n_folds * 20:
            return [slice(0, n)]
        edges = np.linspace(0, n, n_folds + 1, dtype=int)
        slices = [slice(int(edges[i]), int(edges[i + 1])) for i in range(n_folds)]
        valid = [sl for sl in slices if np.unique(y_enc[sl]).size >= 2]
        return valid if valid else [slice(0, n)]

    def _transform(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ascontiguousarray(X[:, self._keep_idx], dtype=np.float32)
