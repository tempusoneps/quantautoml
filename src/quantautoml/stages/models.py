"""Phase 03: direct deep Optuna TPE tuning on Walk-Forward CV."""

from __future__ import annotations

from dataclasses import dataclass
import time

from quantautoml.artifacts import dump_json, phase_record, rel, skipped_phase
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import Dataset, SplitResult
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.models.tuner import DeepOptunaTuner, TuningResult
from quantautoml.stages.context import RunContext, log_step


@dataclass(frozen=True)
class ModelsOutcome:
    tuning_result: TuningResult | None
    phase: dict[str, object]


def run_models_stage(
    ctx: RunContext, dataset: Dataset, split: SplitResult, funnel: FeatureFunnel | None
) -> ModelsOutcome:
    cfg, out = ctx.cfg, ctx.out
    if cfg.models is None:
        return ModelsOutcome(None, skipped_phase("03_models"))
    if split.train.y is None:
        raise InvalidDataError("Cannot train models without labels (UNSUPERVISED task)")

    models_dir = out / "03_models"
    train_seg = funnel.transform(split.train) if funnel is not None else split.train
    reg_idx = funnel.regime_feature_indices_ if funnel is not None else None
    dir_idx = funnel.direction_feature_indices_ if funnel is not None else None

    selected_models = list(cfg.models.enabled_models)
    t0 = time.perf_counter()
    tuner = DeepOptunaTuner(cfg.models, dataset.task_type)
    tuning_result = tuner.tune(
        selected_models,
        train_seg.X,
        train_seg.y,
        embargo_bars=cfg.split.horizon_h,
        regime_feature_idx=reg_idx,
        direction_feature_idx=dir_idx,
    )
    log_step("03_models", "tuning", t0, f"{len(tuning_result.tuned_candidates)} models {selected_models}")
    tuning_payload = {
        "tuned_candidates": [
            {
                "model_name": c.model_name,
                "best_params": c.best_params,
                "best_score": c.best_score,
                "best_ic_sharpe": c.best_ic_sharpe,
                "complexity_score": c.complexity_score,
            }
            for c in tuning_result.tuned_candidates
        ],
        "study_summaries": tuning_result.study_summaries,
    }
    tuning_path = models_dir / "03_tuning_report.json"
    dump_json(tuning_path, tuning_payload)
    phase = phase_record(
        "03_models",
        {
            "tuning_report": rel(tuning_path, out),
        },
    )
    return ModelsOutcome(tuning_result, phase)
