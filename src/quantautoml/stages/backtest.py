"""Phase 07: friction-aware blind OOS backtesting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from quantautoml.artifacts import dump_json, phase_record, rel, skipped_phase
from quantautoml.backtest import MonteCarloReport, OOSBacktestRunner, OOSMetrics, RealWorldMetrics
from quantautoml.common.types import Dataset, Segment, SplitResult
from quantautoml.packaging import BundleManifest
from quantautoml.stages.context import RunContext, log_step


@dataclass(frozen=True)
class BacktestOutcome:
    metrics: OOSMetrics | None
    realworld: RealWorldMetrics | None
    phase: dict[str, object]
    monte_carlo: MonteCarloReport | None = None


def extract_ohlcv_df(
    oos: Segment, feature_names: tuple[str, ...], rw_cfg: object
) -> object | None:
    """Build an OHLCV DataFrame from raw OOS features when all 5 columns are present."""
    import pandas as pd

    cols = (
        rw_cfg.ohlcv_open_col,  # type: ignore[attr-defined]
        rw_cfg.ohlcv_high_col,  # type: ignore[attr-defined]
        rw_cfg.ohlcv_low_col,  # type: ignore[attr-defined]
        rw_cfg.ohlcv_close_col,  # type: ignore[attr-defined]
        rw_cfg.ohlcv_volume_col,  # type: ignore[attr-defined]
    )
    if not all(c in feature_names for c in cols):
        return None
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    return pd.DataFrame(
        {c: oos.X[:, name_to_idx[c]].astype(np.float64) for c in cols},
        index=pd.to_datetime(oos.timestamps),
    )


def run_backtest_stage(
    ctx: RunContext,
    dataset: Dataset,
    split: SplitResult,
    bundle_dir: Path,
    bundle_manifest: BundleManifest | None,
    execution_positions: np.ndarray | None,
) -> BacktestOutcome:
    cfg, out = ctx.cfg, ctx.out
    if not (cfg.backtest is not None and cfg.packaging is not None and bundle_manifest is not None):
        return BacktestOutcome(None, None, skipped_phase("07_backtest"))

    # Blind OOS acceptance: the only stage allowed to read split.oos for evaluation.
    backtest_dir = out / "07_backtest"
    backtest_dir.mkdir(parents=True, exist_ok=True)
    backtest_path = backtest_dir / "01_backtest_report.json"
    mc_path = backtest_dir / "04_monte_carlo_report.json"
    others = [split.train, split.val] + [s for s in (split.cal_a, split.cal_b) if s is not None]
    ohlcv_df = None
    rw_cfg = cfg.realworld
    if rw_cfg is not None and rw_cfg.enabled:
        ohlcv_df = extract_ohlcv_df(split.oos, dataset.feature_names, rw_cfg)
        if ohlcv_df is not None:
            rw_cfg = rw_cfg.model_copy(
                update={
                    "out_html": rw_cfg.out_html or str(backtest_dir / "backtest_report.html"),
                    "out_trades_csv": rw_cfg.out_trades_csv or str(backtest_dir / "trades.csv"),
                    "out_returns_curve": rw_cfg.out_returns_curve
                    or str(backtest_dir / "returns_curve.png"),
                }
            )
    t0 = time.perf_counter()
    runner = OOSBacktestRunner(cfg.backtest)
    metrics, realworld = runner.run(
        bundle_dir=bundle_dir,
        oos=split.oos,
        feature_names=dataset.feature_names,
        other_segments=others,
        out_path=backtest_path,
        mc_out_path=mc_path if cfg.backtest.mc_enabled else None,
        latency_repeats=cfg.packaging.latency_repeats,
        latency_budget_ms=cfg.packaging.latency_budget_ms,
        ohlcv_df=ohlcv_df,
        realworld_cfg=rw_cfg,
        positions_override=execution_positions,
    )
    monte_carlo = runner.last_monte_carlo
    log_step(
        "07_backtest",
        "oos_backtest",
        t0,
        "tier1+tier2" if realworld is not None else "tier1",
    )
    artifacts: dict[str, str] = {"backtest_report": rel(backtest_path, out)}
    if realworld is not None:
        realworld_path = backtest_dir / "02_realworld_report.json"
        dump_json(realworld_path, realworld.model_dump())
        artifacts["realworld_report"] = rel(realworld_path, out)
        if rw_cfg is not None and rw_cfg.out_returns_curve is not None:
            curve_path = Path(rw_cfg.out_returns_curve)
            if curve_path.is_file() and curve_path.is_relative_to(out):
                artifacts["returns_curve"] = rel(curve_path, out)
    if monte_carlo is not None and mc_path.is_file():
        artifacts["monte_carlo_report"] = rel(mc_path, out)
    return BacktestOutcome(metrics, realworld, phase_record("07_backtest", artifacts), monte_carlo)
