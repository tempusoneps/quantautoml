"""Phase 03: model tournament, decision engine and deep Optuna tuning."""

from __future__ import annotations

from dataclasses import dataclass
import time

from quantautoml.artifacts import dump_json, phase_record, rel, skipped_phase
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import Dataset, SplitResult
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.models.decision_engine import DecisionReport, DecisionType, ModelDecisionEngine
from quantautoml.models.tournament import ModelTournament, TournamentResult
from quantautoml.models.tuner import DeepOptunaTuner, TuningResult
from quantautoml.stages.context import RunContext, log_step


@dataclass(frozen=True)
class ModelsOutcome:
    tournament_result: TournamentResult | None
    decision_report: DecisionReport | None
    tuning_result: TuningResult | None
    phase: dict[str, object]


def run_models_stage(
    ctx: RunContext, dataset: Dataset, split: SplitResult, funnel: FeatureFunnel | None
) -> ModelsOutcome:
    cfg, out = ctx.cfg, ctx.out
    if cfg.models is None:
        return ModelsOutcome(None, None, None, skipped_phase("03_models"))
    if split.train.y is None:
        raise InvalidDataError("Cannot train models without labels (UNSUPERVISED task)")

    models_dir = out / "03_models"
    train_seg = funnel.transform(split.train) if funnel is not None else split.train
    unique_models = list(dict.fromkeys(cfg.models.enabled_models))

    phase_artifacts: dict[str, str] = {}
    if len(unique_models) == 1:
        only_model = unique_models[0]
        t0 = time.perf_counter()
        tournament_result: TournamentResult | None = None
        decision_report = DecisionReport(
            decision=DecisionType.SINGLE_MODEL,
            selected_models=[only_model],
            pairwise_correlations={},
            diversity_score=1.0,
            marginal_gain=0.0,
            wf_consistency=1.0,
            rationale=f"Single enabled model ({only_model!r}); tournament skipped.",
        )
        decision_path = models_dir / "02_decision_report.json"
        dump_json(decision_path, decision_report.model_dump())
        phase_artifacts["decision_report"] = rel(decision_path, out)
        log_step(
            "03_models",
            "decision",
            t0,
            f"{decision_report.decision.value} {decision_report.selected_models} (tournament skipped)",
        )
    else:
        t0 = time.perf_counter()
        tournament = ModelTournament(cfg.models, dataset.task_type)
        tournament_result = tournament.run(
            train_seg.X,
            train_seg.y,
            embargo_bars=cfg.split.horizon_h,
        )
        tournament_path = models_dir / "01_tournament_report.json"
        dump_json(tournament_path, tournament_result.model_dump())
        phase_artifacts["tournament_report"] = rel(tournament_path, out)
        log_step("03_models", "tournament", t0, f"{len(tournament_result.best_per_model)} models")

        t0 = time.perf_counter()
        decision_engine = ModelDecisionEngine(cfg.models)
        decision_report = decision_engine.evaluate(tournament_result, train_seg.y)
        decision_path = models_dir / "02_decision_report.json"
        dump_json(decision_path, decision_report.model_dump())
        phase_artifacts["decision_report"] = rel(decision_path, out)
        log_step(
            "03_models",
            "decision",
            t0,
            f"{decision_report.decision.value} {decision_report.selected_models}",
        )

    t0 = time.perf_counter()
    tuner = DeepOptunaTuner(cfg.models, dataset.task_type)
    tuning_result = tuner.tune(
        decision_report.selected_models,
        train_seg.X,
        train_seg.y,
        embargo_bars=cfg.split.horizon_h,
    )
    log_step("03_models", "tuning", t0, f"{len(tuning_result.tuned_candidates)} models")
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
    phase_artifacts["tuning_report"] = rel(tuning_path, out)
    phase = phase_record("03_models", phase_artifacts)
    return ModelsOutcome(tournament_result, decision_report, tuning_result, phase)
