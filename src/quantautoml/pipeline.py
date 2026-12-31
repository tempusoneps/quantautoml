"""Pipeline: runs every implemented stage and writes phase-ordered artifacts.

Output layout under ``out_dir``::

    00_run_manifest.json
    01_data/       (01_ingestion_report.json, 02_task.json, 03_split_report.json, segments/*.npz)
    02_features/   (01_funnel_report.json, 02_selected_features.json)
    03_models/     (01_tournament_report.json, 02_decision_report.json, 03_tuning_report.json)
    04_ensemble/   (01_ensemble_report.json, 02_calibration_report.json)
    05_packaging/  (bundle/)
    06_execution/  (01_policy_tournament.json, 02_policy_artifact.json, 03_oos_order_plan.npz, 04_oos_execution_report.json, order_engine.py)
    07_backtest/   (01_backtest_report.json, 02_realworld_report.json, 04_monte_carlo_report.json, backtest_report.html, trades.csv, returns_curve.png)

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
from quantautoml.backtest import MonteCarloReport, OOSMetrics, RealWorldMetrics
from quantautoml.backtest.walkforward import (
    WalkForwardOOSReport,
    WalkForwardOOSRunner,
    WalkForwardWindowResult,
    WalkForwardWindowSpec,
)
from quantautoml.common.config import PipelineConfig, load_config
from quantautoml.common.exceptions import FeatureSelectionError
from quantautoml.common.types import Dataset, Segment, SplitResult
from quantautoml.data.ingestion import DataIngestion
from quantautoml.data.splitter import AdaptiveTimeSeriesSplitter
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

__all__ = ["PipelineResult", "run_pipeline", "run_walkforward_pipeline"]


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
    monte_carlo_report: MonteCarloReport | None = None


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
        monte_carlo_report=backtest.monte_carlo,
    )


def run_walkforward_pipeline(
    config: PipelineConfig | str | Path,
    out_dir: str | Path,
    *,
    n_windows: int = 4,
    min_train_ratio: float = 0.5,
    min_oos_bars: int = 200,
) -> WalkForwardOOSReport:
    """Run multi-window purged Walk-Forward OOS validation end-to-end."""
    src_config_path = Path(config) if isinstance(config, (str, Path)) else None
    cfg = load_config(src_config_path) if src_config_path is not None else config
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _save_config_snapshot(out / "config.toml", cfg, src_config_path)

    dataset = DataIngestion(cfg).load()
    if cfg.features is not None and dataset.X.shape[1] < cfg.features.min_features:
        raise FeatureSelectionError(
            f"01_data: dataset has {dataset.X.shape[1]} features < "
            f"features.min_features={cfg.features.min_features}. Stopping walk-forward pipeline."
        )
    runner = WalkForwardOOSRunner(
        n_windows=n_windows,
        horizon_h=cfg.split.horizon_h,
        min_train_ratio=min_train_ratio,
        min_oos_bars=min_oos_bars,
    )

    def _eval_window(
        spec: WalkForwardWindowSpec,
        prefix_ds: Dataset,
        oos_seg: Segment,
    ) -> WalkForwardWindowResult:
        win_out = out / f"window_{spec.window_id:02d}"
        win_out.mkdir(parents=True, exist_ok=True)
        _save_config_snapshot(win_out / "config.toml", cfg, src_config_path)
        t_start = str(oos_seg.timestamps[0])
        t_end = str(oos_seg.timestamps[-1])

        win_split = AdaptiveTimeSeriesSplitter(
            static_ratios=cfg.split.static_ratios
        ).split_prefix(prefix_ds, oos_seg, cfg.split.horizon_h)

        data_dir = win_out / "01_data"
        seg_dir = data_dir / "segments"
        _dump_json(data_dir / "01_ingestion_report.json", prefix_ds.report.to_dict())
        _dump_json(
            data_dir / "02_task.json",
            {
                "task_type": prefix_ds.task_type.value if prefix_ds.task_type else None,
                "classes": None if prefix_ds.classes_ is None else prefix_ds.classes_.tolist(),
                "feature_names": list(prefix_ds.feature_names),
            },
        )
        _dump_json(data_dir / "03_split_report.json", win_split.report.to_dict())
        segments = {"train": win_split.train, "val": win_split.val, "oos": win_split.oos}
        if win_split.cal_a is not None and win_split.cal_b is not None:
            segments |= {"cal_a": win_split.cal_a, "cal_b": win_split.cal_b}
        for name, seg in segments.items():
            _save_segment(seg_dir / f"{name}.npz", seg)

        ctx = RunContext(cfg=cfg, out=win_out)
        features = run_features_stage(ctx, prefix_ds, win_split)
        models = run_models_stage(ctx, prefix_ds, win_split, features.funnel)
        ensemble = run_ensemble_stage(ctx, prefix_ds, win_split, features.funnel, models.tuning_result)
        packaging = run_packaging_stage(
            ctx,
            prefix_ds,
            win_split,
            features.funnel,
            models.tuning_result,
            ensemble.ensemble_result,
            ensemble.calibration_result,
        )
        execution = run_execution_stage(ctx, packaging.bundle_manifest)
        backtest = run_backtest_stage(
            ctx,
            prefix_ds,
            win_split,
            packaging.bundle_dir,
            packaging.bundle_manifest,
            execution.positions,
        )
        m = backtest.metrics
        if m is None:
            return WalkForwardWindowResult(
                window_id=spec.window_id,
                train_n_rows=len(prefix_ds.timestamps),
                oos_n_rows=len(oos_seg.X),
                t_start=t_start,
                t_end=t_end,
                status="skipped",
                reason="backtest metrics unavailable",
            )
        return WalkForwardWindowResult(
            window_id=spec.window_id,
            train_n_rows=len(prefix_ds.timestamps),
            oos_n_rows=len(oos_seg.X),
            t_start=t_start,
            t_end=t_end,
            status="ok",
            rank_ic=m.rank_ic,
            icir=m.icir,
            gross_sharpe=m.gross_sharpe,
            net_sharpe=m.net_sharpe,
            daily_net_sharpe=m.daily_net_sharpe,
            max_drawdown=m.max_drawdown,
            mean_turnover=m.mean_turnover,
            downside_ic=m.downside_ic,
            accepted=m.accepted,
        )

    return runner.run(
        dataset,
        window_evaluator=_eval_window,
        out_path=out / "walkforward_oos_report.json",
    )
