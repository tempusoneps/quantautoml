"""Phase 05: ONNX model bundle packaging."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from quantautoml.artifacts import phase_record, rel, skipped_phase
from quantautoml.common.types import Dataset, PreprocessorSpec, SplitResult
from quantautoml.ensemble import CalibrationResult, EnsembleWeightsResult
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.models.tuner import TuningResult
from quantautoml.packaging import BundleManifest, ONNXBundleExporter
from quantautoml.stages.candidates import fit_oof_candidates, model_classes
from quantautoml.stages.context import RunContext, log_step


@dataclass(frozen=True)
class PackagingOutcome:
    bundle_manifest: BundleManifest | None
    bundle_dir: Path
    phase: dict[str, object]


def identity_spec(feature_names: tuple[str, ...]) -> PreprocessorSpec:
    """Preprocessor for a pipeline without a feature funnel: models see every raw column."""
    idx = tuple(range(len(feature_names)))
    return PreprocessorSpec(
        n_in=len(idx), bool_fill=(), indicator_idx=(), keep_idx=idx, final_idx=idx,
        output_names=tuple(feature_names),
    )


def run_packaging_stage(
    ctx: RunContext,
    dataset: Dataset,
    split: SplitResult,
    funnel: FeatureFunnel | None,
    tuning_result: TuningResult | None,
    ensemble_result: EnsembleWeightsResult | None,
    calibration_result: CalibrationResult | None,
) -> PackagingOutcome:
    cfg, out = ctx.cfg, ctx.out
    bundle_dir = out / "05_packaging" / "bundle"
    if (
        cfg.packaging is None
        or tuning_result is None
        or ensemble_result is None
        or calibration_result is None
    ):
        return PackagingOutcome(None, bundle_dir, skipped_phase("05_packaging"))

    packaging_candidates = tuning_result.tuned_candidates
    if (
        cfg.models is not None
        and cfg.models.refit_on_train_cal
        and split.cal_a is not None
        and split.cal_b is not None
        and split.train.y is not None
        and split.cal_a.y is not None
        and split.cal_b.y is not None
        and dataset.task_type is not None
    ):
        # Opt-in Train+Cal refit: params, weights, and temperature are already locked;
        # Val and OOS remain strictly untouched.
        t0 = time.perf_counter()
        train_t = funnel.transform(split.train) if funnel is not None else split.train
        cal_a_t = funnel.transform(split.cal_a) if funnel is not None else split.cal_a
        cal_b_t = funnel.transform(split.cal_b) if funnel is not None else split.cal_b
        assert train_t.y is not None and cal_a_t.y is not None and cal_b_t.y is not None
        X_refit = np.concatenate([train_t.X, cal_a_t.X, cal_b_t.X], axis=0)
        y_refit = np.concatenate([train_t.y, cal_a_t.y, cal_b_t.y], axis=0)
        reg_idx = funnel.regime_feature_indices_ if funnel is not None else None
        dir_idx = funnel.direction_feature_indices_ if funnel is not None else None
        packaging_candidates = fit_oof_candidates(
            tuning_result.tuned_candidates,
            X_refit,
            y_refit,
            np.arange(len(X_refit), dtype=np.int64),
            dataset.task_type,
            cfg.models.random_state,
            device=cfg.models.device,
            multiclass_mode=cfg.models.multiclass_mode,
            regime_balance_power=cfg.models.regime_balance_power,
            direction_tier_power=cfg.models.direction_tier_power,
            balance_direction_prior=cfg.models.balance_direction_prior,
            regime_feature_idx=reg_idx,
            direction_feature_idx=dir_idx,
        )
        log_step("05_packaging", "refit_train_cal", t0, f"{len(packaging_candidates)} models")
    # Packaging only reads Train (statistics) and Val (precision check); it never fits.
    t0 = time.perf_counter()
    bundle_manifest = ONNXBundleExporter(cfg.packaging).export(
        out_dir=bundle_dir,
        preprocessor_spec=(
            funnel.preprocessor_spec()
            if funnel is not None
            else identity_spec(dataset.feature_names)
        ),
        candidates=packaging_candidates,
        ensemble=ensemble_result,
        calibration=calibration_result,
        task_type=dataset.task_type,
        input_features=dataset.feature_names,
        classes=model_classes(packaging_candidates[0]),
        X_train_raw=split.train.X,
        X_val_raw=split.val.X,
        X_val_model=funnel.transform(split.val).X if funnel is not None else split.val.X,
    )
    log_step("05_packaging", "onnx_export", t0, f"{len(packaging_candidates)} models")
    phase = phase_record(
        "05_packaging",
        {
            "bundle_dir": rel(bundle_dir, out),
            "bundle_manifest": rel(bundle_dir / "bundle_manifest.json", out),
        },
    )
    return PackagingOutcome(bundle_manifest, bundle_dir, phase)
