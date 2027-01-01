"""FeatureFunnel: v1.9 dual-branch leakage-free pipeline F0 -> (num | cat) -> F5 -> F6."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import time
from typing import Self

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import DataLeakageError, FeatureSelectionError, InvalidDataError
from quantautoml.common.types import (
    Dataset,
    FilterReport,
    PreprocessorSpec,
    Segment,
    SplitResult,
    TaskType,
)
from quantautoml.features.base import BaseFeatureFilter, FitContext, TypeRouter
from quantautoml.features.categorical import CategoricalDedupFilter, CategoricalTriageFilter
from quantautoml.features.merged import (
    CrossBranchSUFilter,
    JMIFeatureSelector,
    RegimeSynergyFilter,
)
from quantautoml.features.numeric import (
    DCorCollinearityFilter,
    ICBehaviorClusterFilter,
    NumericICIRFilter,
    NumericQualityFilter,
    NumericTriageFilter,
    SpearmanCollinearityFilter,
)

StageFactory = Callable[[FeaturesConfig], BaseFeatureFilter]

NUMERIC_FACTORIES: tuple[StageFactory, ...] = (
    NumericTriageFilter,
    NumericQualityFilter,
    NumericICIRFilter,
    SpearmanCollinearityFilter,
    DCorCollinearityFilter,
    ICBehaviorClusterFilter,
)

MERGED_FACTORIES: tuple[StageFactory, ...] = (
    CrossBranchSUFilter,
    RegimeSynergyFilter,
    JMIFeatureSelector,
)

SKIPPED_CAT_STAGES: tuple[str, ...] = ("f2_cat", "f3_cat")

REPORT_ORDER: tuple[str, ...] = (
    "f0_router",
    "f1_num",
    "f2_num",
    "f3_num",
    "f4_num_spearman",
    "f4_num_dcor",
    "f4_num_cluster",
    "f1_cat",
    "f2_cat",
    "f3_cat",
    "f4_cat_dedup",
    "f5_cross_su",
    "f5_regime_synergy",
    "f6_jmi",
)

SKIPPED_NOTE = "skipped: no features left"
SKIPPED_CAT_NOTE = "skipped: categorical branch"


def _log_stage(report: FilterReport, elapsed_s: float | None = None) -> None:
    if elapsed_s is None:
        print(f"[02_features] {report.stage}: {report.n_in} -> {report.n_out} (skipped)", flush=True)
        return
    print(
        f"[02_features] {report.stage}: {report.n_in} -> {report.n_out} ({elapsed_s:.2f}s)",
        flush=True,
    )


def _skip_report(stage_name: str, n: int, note: str) -> FilterReport:
    report = FilterReport(stage=stage_name, n_in=n, n_out=n, dropped={}, notes=(note,))
    _log_stage(report)
    return report


class FeatureFunnel:
    """Fit the dual-branch F0..F6 feature funnel on Train only, then transform any segment.

    ``fit`` routes ``split.train.X`` via ``TypeRouter`` into numeric and categorical
    sub-pipelines, runs ``F1..F4`` independently on each branch (explicitly skipping
    ``f2_cat`` and ``f3_cat``), concatenates surviving numeric and categorical columns,
    and runs ``f5_cross_su -> f5_regime_synergy -> f6_jmi``. Non-Train segments are
    touched only for the index-overlap leakage check.

    Attributes:
        selected_features_: names of final columns in ``transform`` output order.
        numeric_features_: subset of ``selected_features_`` from the numeric branch.
        categorical_features_: subset of ``selected_features_`` from the categorical branch.
        reports_: exactly 14 ``FilterReport`` entries in ``REPORT_ORDER``.
        is_fitted_: whether ``fit`` completed successfully.
    """

    def __init__(self, cfg: FeaturesConfig) -> None:
        self.cfg = cfg
        self.selected_features_: tuple[str, ...] = ()
        self.numeric_features_: tuple[str, ...] = ()
        self.categorical_features_: tuple[str, ...] = ()
        self.reports_: tuple[FilterReport, ...] = ()
        self.is_fitted_: bool = False
        self._router: TypeRouter | None = None
        self._num_stages: tuple[BaseFeatureFilter, ...] = ()
        self._cat_stages: tuple[BaseFeatureFilter, ...] = ()
        self._merged_stages: tuple[BaseFeatureFilter, ...] = ()
        self._n_features_in: int = 0

    def validate_min_features(self) -> None:
        """Raise FeatureSelectionError if surviving features fall below ``cfg.min_features``."""
        if not self.is_fitted_:
            raise FeatureSelectionError("FeatureFunnel: validate_min_features called before fit")
        n_selected = len(self.selected_features_)
        if n_selected < self.cfg.min_features:
            trace = ", ".join(f"{r.stage}:{r.n_in}->{r.n_out}" for r in self.reports_)
            raise FeatureSelectionError(
                f"FeatureFunnel: selected {n_selected} features < min_features={self.cfg.min_features} "
                f"(initial={self._n_features_in}; stages: {trace}). Stopping pipeline."
            )

    def _fit_stage(
        self,
        stage: BaseFeatureFilter,
        X: NDArray[np.float32],
        y: NDArray[np.int32],
        ctx: FitContext,
    ) -> tuple[NDArray[np.float32], FilterReport]:
        t_stage = time.perf_counter()
        stage.fit(X, y, ctx)
        if stage.report_ is None:
            raise FeatureSelectionError(f"FeatureFunnel: {stage.name} produced no report")
        X_out = stage.transform(X)
        _log_stage(stage.report_, time.perf_counter() - t_stage)
        return X_out, stage.report_

    def fit(
        self,
        split: SplitResult,
        dataset: Dataset,
        *,
        enforce_min_features: bool = True,
    ) -> Self:
        train = split.train
        if dataset.task_type is None or dataset.task_type == TaskType.UNSUPERVISED:
            raise InvalidDataError("FeatureFunnel: a supervised task is required")
        if train.y is None:
            raise InvalidDataError("FeatureFunnel: Train segment has no labels (y is None)")
        _check_train_index(split)
        names = tuple(dataset.feature_names)
        if len(names) != train.X.shape[1]:
            raise InvalidDataError(
                f"FeatureFunnel: {len(names)} feature names for {train.X.shape[1]} Train columns"
            )
        n_initial = train.X.shape[1]
        if n_initial < self.cfg.min_features:
            raise FeatureSelectionError(
                f"FeatureFunnel: initial dataset has {n_initial} features < "
                f"min_features={self.cfg.min_features}. Stopping pipeline before feature selection."
            )

        self.is_fitted_ = False
        self.selected_features_ = ()
        self.numeric_features_ = ()
        self.categorical_features_ = ()
        self.reports_ = ()
        self._router = None
        self._num_stages = ()
        self._cat_stages = ()
        self._merged_stages = ()
        self._n_features_in = 0

        labels = {k: np.asarray(v, dtype=np.float32) for k, v in train.labels_aux.items()}
        n_classes = None if dataset.classes_ is None else int(len(dataset.classes_))
        reports: list[FilterReport] = []

        # F0: route columns into numeric vs categorical on Train only.
        router = TypeRouter(self.cfg)
        router_ctx = FitContext(
            feature_names=names,
            labels_aux=labels,
            task_type=dataset.task_type,
            n_classes=n_classes,
            bool_columns=tuple(dataset.report.bool_columns_cast),
            string_columns=tuple(dataset.report.string_columns_encoded),
        )
        t_router = time.perf_counter()
        router.fit(train.X, router_ctx)
        if router.report_ is None:
            raise FeatureSelectionError(f"FeatureFunnel: {router.stage} produced no report")
        _log_stage(router.report_, time.perf_counter() - t_router)
        reports.append(router.report_)
        X_num, X_cat = router.split(train.X)

        # Numeric branch: F1_num -> F2_num -> F3_num -> F4_num_{spearman,dcor,cluster}.
        num_names = router.num_names_
        num_fitted: list[BaseFeatureFilter] = []
        icir_scores: dict[str, float] = {}
        rank_ic_scores: dict[str, float] = {}
        for factory in NUMERIC_FACTORIES:
            stage = factory(self.cfg)
            if not num_names:
                reports.append(_skip_report(stage.name, 0, SKIPPED_NOTE))
                continue
            num_ctx = FitContext(
                feature_names=num_names,
                labels_aux=labels,
                task_type=dataset.task_type,
                n_classes=n_classes,
                is_categorical=(False,) * len(num_names),
                icir_scores=icir_scores,
                rank_ic_scores=rank_ic_scores,
            )
            X_num, stage_report = self._fit_stage(stage, X_num, train.y, num_ctx)
            if isinstance(stage, NumericICIRFilter):
                icir_scores = {n: stage.icir_[n] for n in stage.output_names_ if n in stage.icir_}
                rank_ic_scores = {
                    n: stage.rank_ic_[n] for n in stage.output_names_ if n in stage.rank_ic_
                }
            num_names = stage.output_names_
            num_fitted.append(stage)
            reports.append(stage_report)

        # Categorical branch: F1_cat -> skip F2_cat -> skip F3_cat -> F4_cat_dedup.
        cat_names = router.cat_names_
        cat_fitted: list[BaseFeatureFilter] = []
        f1_cat = CategoricalTriageFilter(self.cfg)
        if not cat_names:
            reports.append(_skip_report(f1_cat.name, 0, SKIPPED_NOTE))
        else:
            cat_ctx = FitContext(
                feature_names=cat_names,
                labels_aux=labels,
                task_type=dataset.task_type,
                n_classes=n_classes,
                is_categorical=(True,) * len(cat_names),
            )
            X_cat, stage_report = self._fit_stage(f1_cat, X_cat, train.y, cat_ctx)
            cat_names = f1_cat.output_names_
            cat_fitted.append(f1_cat)
            reports.append(stage_report)

        for skipped_name in SKIPPED_CAT_STAGES:
            k = len(cat_names)
            note = SKIPPED_CAT_NOTE if k > 0 else SKIPPED_NOTE
            reports.append(_skip_report(skipped_name, k, note))

        f4_cat = CategoricalDedupFilter(self.cfg)
        if not cat_names:
            reports.append(_skip_report(f4_cat.name, 0, SKIPPED_NOTE))
        else:
            cat_ctx = FitContext(
                feature_names=cat_names,
                labels_aux=labels,
                task_type=dataset.task_type,
                n_classes=n_classes,
                is_categorical=(True,) * len(cat_names),
            )
            X_cat, stage_report = self._fit_stage(f4_cat, X_cat, train.y, cat_ctx)
            cat_names = f4_cat.output_names_
            cat_fitted.append(f4_cat)
            reports.append(stage_report)

        # Merged branch: F5_cross_su -> F5_regime_synergy -> F6_jmi.
        merged_names = num_names + cat_names
        merged_is_cat = (False,) * len(num_names) + (True,) * len(cat_names)
        merged_fitted: list[BaseFeatureFilter] = []
        X_merged = (
            np.ascontiguousarray(np.concatenate([X_num, X_cat], axis=1), dtype=np.float32)
            if merged_names
            else np.empty((train.X.shape[0], 0), dtype=np.float32)
        )
        for factory in MERGED_FACTORIES:
            stage = factory(self.cfg)
            if not merged_names:
                reports.append(_skip_report(stage.name, 0, SKIPPED_NOTE))
                continue
            merged_ctx = FitContext(
                feature_names=merged_names,
                labels_aux=labels,
                task_type=dataset.task_type,
                n_classes=n_classes,
                is_categorical=merged_is_cat,
            )
            X_merged, stage_report = self._fit_stage(stage, X_merged, train.y, merged_ctx)
            merged_is_cat = tuple(merged_is_cat[int(i)] for i in stage.keep_idx_)
            merged_names = stage.output_names_
            merged_fitted.append(stage)
            reports.append(stage_report)

        self._router = router
        self._num_stages = tuple(num_fitted)
        self._cat_stages = tuple(cat_fitted)
        self._merged_stages = tuple(merged_fitted)
        self._n_features_in = n_initial
        self.selected_features_ = merged_names
        self.numeric_features_ = tuple(
            n for n, is_c in zip(merged_names, merged_is_cat) if not is_c
        )
        self.categorical_features_ = tuple(
            n for n, is_c in zip(merged_names, merged_is_cat) if is_c
        )
        self.reports_ = tuple(reports)
        self.is_fitted_ = True
        if enforce_min_features:
            self.validate_min_features()
        return self

    def preprocessor_spec(self) -> PreprocessorSpec:
        """Return the composed, ONNX-exportable description of ``transform``."""
        if not self.is_fitted_:
            raise FeatureSelectionError("FeatureFunnel: preprocessor_spec called before fit")
        return _preprocessor_spec(self)

    def transform(self, seg: Segment) -> Segment:
        if not self.is_fitted_ or self._router is None:
            raise FeatureSelectionError("FeatureFunnel: transform called before fit")
        if seg.X.ndim != 2 or seg.X.shape[1] != self._n_features_in:
            raise FeatureSelectionError(
                f"FeatureFunnel: expected {self._n_features_in} columns, got shape {seg.X.shape}"
            )
        X_in = seg.X
        inf_mask = np.isinf(X_in)
        if inf_mask.any():
            X_in = np.where(inf_mask, np.float32(np.nan), X_in)
        X_num, X_cat = self._router.split(X_in)
        if not self._num_stages:
            X_num = np.empty((seg.X.shape[0], 0), dtype=np.float32)
        else:
            for stage in self._num_stages:
                X_num = stage.transform(X_num)
        if not self._cat_stages:
            X_cat = np.empty((seg.X.shape[0], 0), dtype=np.float32)
        else:
            for stage in self._cat_stages:
                X_cat = stage.transform(X_cat)
        if not self._merged_stages:
            X_out = np.empty((seg.X.shape[0], 0), dtype=np.float32)
        else:
            X_out = np.ascontiguousarray(np.concatenate([X_num, X_cat], axis=1), dtype=np.float32)
            for stage in self._merged_stages:
                X_out = stage.transform(X_out)
        return replace(seg, X=np.ascontiguousarray(X_out, dtype=np.float32))


def _preprocessor_spec(funnel: FeatureFunnel) -> PreprocessorSpec:
    router = funnel._router
    if router is None or not funnel._merged_stages:
        return PreprocessorSpec(
            n_in=funnel._n_features_in,
            final_idx=(),
            output_names=(),
        )

    num_orig = router.num_idx_.copy()
    clip_by_orig: dict[int, tuple[float, float]] = {}
    for stage in funnel._num_stages:
        if isinstance(stage, NumericTriageFilter):
            for j, (lo, hi) in stage.clip_bounds_.items():
                clip_by_orig[int(num_orig[j])] = (float(lo), float(hi))
        num_orig = num_orig[stage.keep_idx_]

    cat_orig = router.cat_idx_.copy()
    vocab_by_orig: dict[int, tuple[float, ...]] = {}
    for stage in funnel._cat_stages:
        if isinstance(stage, CategoricalTriageFilter):
            for j, vals in stage.vocab_.items():
                vocab_by_orig[int(cat_orig[j])] = tuple(float(v) for v in vals)
        cat_orig = cat_orig[stage.keep_idx_]

    merged_orig = np.concatenate([num_orig, cat_orig]).astype(np.intp, copy=False)
    merged_is_cat = np.array(
        [False] * len(num_orig) + [True] * len(cat_orig), dtype=np.bool_
    )
    for stage in funnel._merged_stages:
        merged_orig = merged_orig[stage.keep_idx_]
        merged_is_cat = merged_is_cat[stage.keep_idx_]

    clip_bounds: list[tuple[int, float, float]] = []
    cat_remap: list[tuple[int, tuple[float, ...]]] = []
    cat_out_idx: list[int] = []
    for out_pos, (orig_j, is_c) in enumerate(zip(merged_orig.tolist(), merged_is_cat.tolist())):
        if is_c:
            cat_out_idx.append(out_pos)
            vals = vocab_by_orig.get(orig_j)
            if vals is None:
                raise FeatureSelectionError(
                    f"FeatureFunnel: missing categorical vocab for original column {orig_j}"
                )
            cat_remap.append((out_pos, vals))
        else:
            bounds = clip_by_orig.get(orig_j)
            if bounds is not None:
                clip_bounds.append((out_pos, bounds[0], bounds[1]))

    return PreprocessorSpec(
        n_in=funnel._n_features_in,
        final_idx=tuple(int(j) for j in merged_orig.tolist()),
        output_names=funnel.selected_features_,
        clip_bounds=tuple(clip_bounds),
        cat_remap=tuple(cat_remap),
        categorical_output_idx=tuple(cat_out_idx),
    )


def _check_train_index(split: SplitResult) -> None:
    """Train rows are chronological and disjoint from every other segment."""
    idx = np.asarray(split.train.index)
    if idx.ndim != 1 or np.any(np.diff(idx) <= 0):
        raise DataLeakageError("FeatureFunnel: Train index is not strictly increasing")
    others = {"val": split.val, "oos": split.oos, "cal_a": split.cal_a, "cal_b": split.cal_b}
    for name, seg in others.items():
        if seg is not None and np.intersect1d(idx, seg.index).size > 0:
            raise DataLeakageError(f"FeatureFunnel: Train index overlaps the {name} index")
