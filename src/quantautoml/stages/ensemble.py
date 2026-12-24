"""Phase 04: convex ensemble optimisation and temperature calibration."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from quantautoml.artifacts import dump_json, phase_record, rel, skipped_phase
from quantautoml.common.types import Dataset, Segment, SplitResult, TaskType
from quantautoml.ensemble import (
    BootstrapShrinkageEngine,
    CalibrationResult,
    EnsembleWeightsResult,
    TemperatureCalibrator,
)
from quantautoml.ensemble.calibration import tune_prior_power_multipliers
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.models.tuner import TunedCandidate, TuningResult
from quantautoml.stages.candidates import (
    candidate_probs,
    candidate_scores,
    fit_oof_candidates,
    model_classes,
)
from quantautoml.stages.context import RunContext, log_step


@dataclass(frozen=True)
class CalibrationInputs:
    cal_a_seg: Segment
    cal_b_seg: Segment
    cal_a_cands: list[TunedCandidate]
    cal_b_cands: list[TunedCandidate]


@dataclass(frozen=True)
class EnsembleOutcome:
    ensemble_result: EnsembleWeightsResult | None
    calibration_result: CalibrationResult | None
    phase: dict[str, object]


def prepare_calibration_inputs(
    ctx: RunContext,
    dataset: Dataset,
    split: SplitResult,
    funnel: FeatureFunnel | None,
    tuning_result: TuningResult,
) -> CalibrationInputs | None:
    """Build Cal-A / Cal-B segments and the candidates that predict on each (None if impossible)."""
    cfg = ctx.cfg
    cal_a_seg: Segment | None = None
    cal_b_seg: Segment | None = None
    cal_a_cands: list[TunedCandidate] = tuning_result.tuned_candidates
    cal_b_cands: list[TunedCandidate] = tuning_result.tuned_candidates

    mc_mode = cfg.models.multiclass_mode if cfg.models is not None else "flat"
    reg_pow = cfg.models.regime_balance_power if cfg.models is not None else 0.5
    dir_pow = cfg.models.direction_tier_power if cfg.models is not None else 1.0
    bal_dir = cfg.models.balance_direction_prior if cfg.models is not None else True
    reg_idx = funnel.regime_feature_indices_ if funnel is not None else None
    dir_idx = funnel.direction_feature_indices_ if funnel is not None else None

    if split.cal_b is not None and split.cal_a is not None:
        cal_b_seg = funnel.transform(split.cal_b) if funnel is not None else split.cal_b
        cal_a_seg = funnel.transform(split.cal_a) if funnel is not None else split.cal_a
        # Logit-scale sync when refit_on_train_cal=True: fit intermediate clones on
        # Train + Cal-A (strictly purged from Cal-B) before fitting Temperature on Cal-B.
        if (
            cfg.models is not None
            and cfg.models.refit_on_train_cal
            and split.train.y is not None
            and cal_a_seg.y is not None
            and dataset.task_type is not None
        ):
            train_t_sync = funnel.transform(split.train) if funnel is not None else split.train
            assert train_t_sync.y is not None
            X_tr_a = np.concatenate([train_t_sync.X, cal_a_seg.X], axis=0)
            y_tr_a = np.concatenate([train_t_sync.y, cal_a_seg.y], axis=0)
            cal_b_cands = fit_oof_candidates(
                tuning_result.tuned_candidates,
                X_tr_a,
                y_tr_a,
                np.arange(len(X_tr_a), dtype=np.int64),
                dataset.task_type,
                cfg.models.random_state,
                device=cfg.models.device,
                multiclass_mode=mc_mode,
                regime_balance_power=reg_pow,
                direction_tier_power=dir_pow,
                balance_direction_prior=bal_dir,
                regime_feature_idx=reg_idx,
                direction_feature_idx=dir_idx,
            )
    elif (
        split.oof_folds is not None
        and len(split.oof_folds) >= 2
        and split.train.y is not None
        and dataset.task_type is not None
    ):
        # True out-of-fold models for Cal-A and Cal-B (never use refitted_model on Train).
        tr_a, cal_a_idx = split.oof_folds[-2]
        tr_b, cal_b_idx = split.oof_folds[-1]
        train_transformed = funnel.transform(split.train) if funnel is not None else split.train
        assert train_transformed.y is not None
        seed = cfg.models.random_state if cfg.models is not None else cfg.ensemble.random_state  # type: ignore[union-attr]
        device = cfg.models.device if cfg.models is not None else "cpu"
        cal_a_cands = fit_oof_candidates(
            tuning_result.tuned_candidates,
            train_transformed.X,
            train_transformed.y,
            tr_a,
            dataset.task_type,
            seed,
            device=device,
            multiclass_mode=mc_mode,
            regime_balance_power=reg_pow,
            direction_tier_power=dir_pow,
            balance_direction_prior=bal_dir,
            regime_feature_idx=reg_idx,
            direction_feature_idx=dir_idx,
        )
        cal_b_cands = fit_oof_candidates(
            tuning_result.tuned_candidates,
            train_transformed.X,
            train_transformed.y,
            tr_b,
            dataset.task_type,
            seed,
            device=device,
            multiclass_mode=mc_mode,
            regime_balance_power=reg_pow,
            direction_tier_power=dir_pow,
            balance_direction_prior=bal_dir,
            regime_feature_idx=reg_idx,
            direction_feature_idx=dir_idx,
        )
        cal_a_seg = Segment(
            X=train_transformed.X[cal_a_idx],
            y=train_transformed.y[cal_a_idx],
            labels_aux={k: v[cal_a_idx] for k, v in train_transformed.labels_aux.items()},
            timestamps=train_transformed.timestamps[cal_a_idx],
            index=train_transformed.index[cal_a_idx],
        )
        cal_b_seg = Segment(
            X=train_transformed.X[cal_b_idx],
            y=train_transformed.y[cal_b_idx],
            labels_aux={k: v[cal_b_idx] for k, v in train_transformed.labels_aux.items()},
            timestamps=train_transformed.timestamps[cal_b_idx],
            index=train_transformed.index[cal_b_idx],
        )

    if (
        cal_a_seg is not None
        and cal_a_seg.y is not None
        and cal_b_seg is not None
        and cal_b_seg.y is not None
    ):
        return CalibrationInputs(cal_a_seg, cal_b_seg, cal_a_cands, cal_b_cands)
    return None


def run_ensemble_stage(
    ctx: RunContext,
    dataset: Dataset,
    split: SplitResult,
    funnel: FeatureFunnel | None,
    tuning_result: TuningResult | None,
) -> EnsembleOutcome:
    cfg, out = ctx.cfg, ctx.out
    skipped = EnsembleOutcome(None, None, skipped_phase("04_ensemble"))
    if cfg.ensemble is None or tuning_result is None:
        return skipped
    t0 = time.perf_counter()
    inputs = prepare_calibration_inputs(ctx, dataset, split, funnel, tuning_result)
    if inputs is None:
        return skipped
    cal_a_seg, cal_b_seg = inputs.cal_a_seg, inputs.cal_b_seg
    cal_a_cands, cal_b_cands = inputs.cal_a_cands, inputs.cal_b_cands
    assert cal_a_seg.y is not None and cal_b_seg.y is not None
    log_step(
        "04_ensemble",
        "prepare_calibration",
        t0,
        f"cal_a={len(cal_a_seg.X)}, cal_b={len(cal_b_seg.X)}",
    )

    ensemble_dir = out / "04_ensemble"
    # 1. Collect candidate predictions on Cal-A (earlier chronological slice)
    t0 = time.perf_counter()
    cal_a_preds = np.column_stack([
        candidate_scores(cand, cal_a_seg.X, dataset.task_type) for cand in cal_a_cands
    ])

    # 2. Fit Bootstrap SLSQP Ensemble on Cal-A
    ensemble_result = BootstrapShrinkageEngine(cfg.ensemble).fit(cal_a_preds, cal_a_seg.y)
    ensemble_path = ensemble_dir / "01_ensemble_report.json"
    dump_json(ensemble_path, ensemble_result.model_dump())
    log_step("04_ensemble", "weights", t0, f"{len(ensemble_result.weights)} models")

    # 3. Combine predictions on Cal-A & Cal-B using locked weights
    t0 = time.perf_counter()
    weights_arr = np.array(ensemble_result.weights, dtype=np.float32)
    if dataset.task_type == TaskType.MULTICLASS_CLASSIFICATION:
        cal_a_all_probs = [
            candidate_probs(cand, cal_a_seg.X, dataset.task_type) for cand in cal_a_cands
        ]
        cal_a_comb = np.zeros_like(cal_a_all_probs[0], dtype=np.float32)
        for w_k, p_k in zip(weights_arr, cal_a_all_probs):
            cal_a_comb += w_k * p_k

        all_probs = [
            candidate_probs(cand, cal_b_seg.X, dataset.task_type) for cand in cal_b_cands
        ]
        cal_b_comb = np.zeros_like(all_probs[0], dtype=np.float32)
        for w_k, p_k in zip(weights_arr, all_probs):
            cal_b_comb += w_k * p_k
    else:
        cal_a_comb = (cal_a_preds @ weights_arr).astype(np.float32)
        cal_b_preds = np.column_stack([
            candidate_scores(cand, cal_b_seg.X, dataset.task_type) for cand in cal_b_cands
        ])
        cal_b_comb = (cal_b_preds @ weights_arr).astype(np.float32)

    # 4. Temperature Calibration on Cal-B (with ECE non-degradation guard)
    calibrator = TemperatureCalibrator(
        task_type=dataset.task_type,
        random_state=cfg.ensemble.random_state,
        max_ece_threshold=cfg.ensemble.max_ece_threshold,
        min_temperature=cfg.ensemble.min_temperature,
    )
    calibrator.fit(cal_b_comb, cal_b_seg.y)
    calibration_result = calibrator.get_result()

    # 5. Calibrated 2D OOS probabilities & scores for Cal-A and Cal-B (for Phase 06)
    classes_arr = np.asarray(model_classes(cal_b_cands[0]), dtype=np.float32)
    if dataset.task_type == TaskType.MULTICLASS_CLASSIFICATION:
        cal_a_proba_2d = calibrator.calibrate(cal_a_comb).astype(np.float32)
        cal_b_proba_2d = calibrator.calibrate(cal_b_comb).astype(np.float32)
        cal_a_scores_oos = (cal_a_proba_2d @ classes_arr).astype(np.float32)
        cal_b_scores_oos = (cal_b_proba_2d @ classes_arr).astype(np.float32)
        if cfg.ensemble.tune_class_multipliers and split.train.y is not None:
            # Pool strictly pre-Val OOS calibration slices (Cal-A + Cal-B) to ~3x tail class support.
            cal_probs_pool = np.vstack([cal_a_proba_2d, cal_b_proba_2d])
            cal_y_pool = np.concatenate([cal_a_seg.y, cal_b_seg.y])
            mults, beta = tune_prior_power_multipliers(
                cal_probs_pool,
                cal_y_pool,
                split.train.y,
                max_accuracy_drop=cfg.ensemble.max_accuracy_drop,
            )
            calibration_result = calibration_result.model_copy(
                update={"class_multipliers": mults, "prior_power_beta": beta}
            )
    else:
        p1_a = calibrator.calibrate(cal_a_comb).astype(np.float32)
        p1_b = calibrator.calibrate(cal_b_comb).astype(np.float32)
        cal_a_proba_2d = np.column_stack([1.0 - p1_a, p1_a]).astype(np.float32)
        cal_b_proba_2d = np.column_stack([1.0 - p1_b, p1_b]).astype(np.float32)
        cal_a_scores_oos = p1_a
        cal_b_scores_oos = p1_b

    calibration_path = ensemble_dir / "02_calibration_report.json"
    dump_json(calibration_path, calibration_result.model_dump())
    log_step("04_ensemble", "calibration", t0, f"T={calibration_result.temperature:.4f}")

    cal_oos_path = ensemble_dir / "03_cal_oos_predictions.npz"
    cal_oos_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cal_oos_path,
        cal_a_proba=cal_a_proba_2d,
        cal_a_scores=cal_a_scores_oos,
        cal_a_index=cal_a_seg.index,
        cal_b_proba=cal_b_proba_2d,
        cal_b_scores=cal_b_scores_oos,
        cal_b_index=cal_b_seg.index,
    )
    phase = phase_record(
        "04_ensemble",
        {
            "ensemble_report": rel(ensemble_path, out),
            "calibration_report": rel(calibration_path, out),
            "cal_oos_predictions": rel(cal_oos_path, out),
        },
    )
    return EnsembleOutcome(ensemble_result, calibration_result, phase)
