"""Pipeline: runs every implemented stage and writes phase-ordered artifacts.

Output layout under ``out_dir``::

    00_run_manifest.json
    01_data/       (01_ingestion_report.json, 02_task.json, 03_split_report.json, segments/*.npz)
    02_features/   (01_funnel_report.json, 02_selected_features.json)
    03_models/     (01_tournament_report.json, 02_decision_report.json, 03_tuning_report.json)
    04_ensemble/   (01_ensemble_report.json, 02_calibration_report.json)
    05_packaging/  (bundle/)
    06_execution/  (01_policy_tournament.json, 02_policy_artifact.json, 03_oos_order_plan.npz, 04_oos_execution_report.json, order_engine.py)
    07_backtest/   (01_backtest_report.json, 02_realworld_report.json, backtest_report.html, trades.csv, returns_curve.png)

Skipped phase directories are not created. Segment ``.npz`` files keep the unfiltered X.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from quantautoml.artifacts import (
    dict_to_toml as _dict_to_toml,
    dump_json as _dump_json,
    rel as _rel,
    save_config_snapshot as _save_config_snapshot,
    save_segment as _save_segment,
)
from quantautoml.backtest import OOSMetrics, RealWorldMetrics
from quantautoml.common.config import PipelineConfig, load_config
from quantautoml.common.types import Dataset, SplitResult
from quantautoml.ensemble import CalibrationResult, EnsembleWeightsResult
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.models.decision_engine import DecisionReport
from quantautoml.models.tournament import TournamentResult
from quantautoml.models.tuner import TuningResult
from quantautoml.packaging import BundleManifest
from quantautoml.stages import (
    RunContext,
    run_backtest_stage,
    run_data_stage,
    run_ensemble_stage,
    run_execution_stage,
    run_features_stage,
    run_models_stage,
    run_packaging_stage,
)
from quantautoml.stages.backtest import extract_ohlcv_df as _extract_ohlcv_df
from quantautoml.stages.candidates import (
    candidate_probs as _get_candidate_probs,
    candidate_scores as _get_candidate_scores,
    fit_oof_candidates as _fit_oof_candidates,
    model_classes as _model_classes,
)
from quantautoml.stages.packaging import identity_spec as _identity_spec

__all__ = ["PipelineResult", "run_pipeline"]


@dataclass(frozen=True)
class PipelineResult:
    dataset: Dataset
    split: SplitResult
    funnel: FeatureFunnel | None = None
    tournament_result: TournamentResult | None = None
    decision_report: DecisionReport | None = None
    tuning_result: TuningResult | None = None
    ensemble_result: EnsembleWeightsResult | None = None
    calibration_result: CalibrationResult | None = None
    bundle_manifest: BundleManifest | None = None
    backtest_metrics: OOSMetrics | None = None
    realworld_metrics: RealWorldMetrics | None = None


def run_pipeline(config: PipelineConfig | str | Path, out_dir: str | Path) -> PipelineResult:
    src_config_path = Path(config) if isinstance(config, (str, Path)) else None
    cfg = load_config(src_config_path) if src_config_path is not None else config
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config_snapshot = out / "config.toml"
    _save_config_snapshot(config_snapshot, cfg, src_config_path)
    ctx = RunContext(cfg=cfg, out=out)

    data = run_data_stage(ctx)
    features = run_features_stage(ctx, data.dataset, data.split)
    models = run_models_stage(ctx, data.dataset, data.split, features.funnel)
    ensemble = run_ensemble_stage(ctx, data.dataset, data.split, features.funnel, models.tuning_result)
    packaging = run_packaging_stage(
        ctx, data.dataset, data.split, features.funnel,
        models.tuning_result, ensemble.ensemble_result, ensemble.calibration_result,
    )
    execution = run_execution_stage(ctx, packaging.bundle_manifest)
    backtest = run_backtest_stage(
        ctx, data.dataset, data.split, packaging.bundle_dir,
        packaging.bundle_manifest, execution.positions,
    )

    phases = [
        p
        for p in (
            data.phase, features.phase, models.phase, ensemble.phase,
            packaging.phase, execution.phase, backtest.phase,
        )
        if p is not None
    ]
    _dump_json(out / "00_run_manifest.json", {"config": _rel(config_snapshot, out), "phases": phases})

    return PipelineResult(
        dataset=data.dataset,
        split=data.split,
        funnel=features.funnel,
        tournament_result=models.tournament_result,
        decision_report=models.decision_report,
        tuning_result=models.tuning_result,
        ensemble_result=ensemble.ensemble_result,
        calibration_result=ensemble.calibration_result,
        bundle_manifest=packaging.bundle_manifest,
        backtest_metrics=backtest.metrics,
        realworld_metrics=backtest.realworld,
    )
