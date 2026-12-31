"""Blind OOS backtest: the bundle's predictor scores OOS, Hysteresis sizes it, friction charges it.

Nothing is fitted here. ``oos`` must be index-disjoint from every other segment.
"""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from quantautoml.backtest.buffer import HysteresisBuffer
from quantautoml.backtest.evaluator import OOSMetrics, evaluate_oos_performance
from quantautoml.backtest.friction import FrictionCostModel
from quantautoml.backtest.monte_carlo import MonteCarloReport, run_oos_monte_carlo
from quantautoml.backtest.realworld_runner import RealWorldBacktestRunner, RealWorldMetrics
from quantautoml.common.config import BacktestConfig, RealWorldConfig
from quantautoml.common.exceptions import BacktestError, DataLeakageError
from quantautoml.common.types import Segment
from quantautoml.metrics.classification import ClassificationMetrics, calc_classification_metrics
from quantautoml.packaging.predictor_loader import load_predictor
from quantautoml.packaging.schema import FeatureSchemaContract

_SECONDS_PER_YEAR = 365.25 * 86400.0
_GAP_FACTOR = 3.0  # a timestamp step > 3x the median step counts as a session gap


class OOSBacktestRunner:
    def __init__(self, cfg: BacktestConfig) -> None:
        self.cfg = cfg
        self.last_monte_carlo: MonteCarloReport | None = None

    def run(
        self,
        *,
        bundle_dir: Path,
        oos: Segment,
        feature_names: Sequence[str],
        other_segments: Sequence[Segment],
        out_path: Path | None = None,
        mc_out_path: Path | None = None,
        latency_repeats: int = 200,
        latency_budget_ms: float = 5.0,
        ohlcv_df: pd.DataFrame | None = None,
        realworld_cfg: RealWorldConfig | None = None,
        positions_override: NDArray[np.float64] | None = None,
    ) -> tuple[OOSMetrics, RealWorldMetrics | None]:
        cfg = self.cfg
        for seg in other_segments:
            if np.intersect1d(oos.index, seg.index).size:
                raise DataLeakageError("OOS rows overlap another segment")
        if oos.y is None:
            raise BacktestError("OOS segment has no labels; Rank IC cannot be computed")
        n = len(oos.X)
        if n < cfg.rank_window + 2:
            raise BacktestError(f"OOS has {n} bars, need >= rank_window + 2 = {cfg.rank_window + 2}")
        close = self._price_series(oos.X, feature_names, cfg.price_col)
        open_px = (
            self._price_series(oos.X, feature_names, cfg.open_col)
            if cfg.execution_price == "next_open"
            else None
        )
        schema = FeatureSchemaContract.from_json(
            (Path(bundle_dir) / "features_schema.json").read_text(encoding="utf-8")
        )
        schema.check_input(oos.X, names=feature_names)  # SchemaMismatchError on wrong order/width

        predictor_cls = load_predictor(Path(bundle_dir) / "predictor.py").Predictor
        try:
            predictor = predictor_cls(bundle_dir, warn_on_drift=False)
        except TypeError:
            predictor = predictor_cls(bundle_dir)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = np.asarray(predictor.predict(oos.X), dtype=np.float32)
            oos_drift = getattr(predictor, "last_drift_report", None)
            latency_ms = _latency_ms(predictor, oos.X[:1], latency_repeats)
            cls_metrics = _compute_classification_metrics(predictor, Path(bundle_dir), oos.X, oos.y)

        if positions_override is not None:
            positions = np.asarray(positions_override, dtype=np.float64)
            if positions.shape != (n,):
                raise BacktestError(
                    f"positions_override length ({positions.size}) != OOS length ({n})"
                )
        else:
            positions = HysteresisBuffer(
                cfg.top_pct,
                cfg.exit_pct,
                cfg.rank_window,
                signal_ema_span=cfg.signal_ema_span,
                min_hold_bars=cfg.min_hold_bars,
                eod_flat_time=cfg.eod_flat_time,
            ).positions(scores, timestamps=oos.timestamps)
        metrics, periods_per_year, n_gaps = evaluate_segment_execution(
            scores=scores,
            positions=positions,
            y=oos.y,
            timestamps=oos.timestamps,
            close_px=close,
            open_px=open_px,
            execution_price=cfg.execution_price,
            cfg=cfg,
            latency_ms=latency_ms,
            latency_budget_ms=latency_budget_ms,
        )
        if cls_metrics is not None:
            metrics = metrics.model_copy(update={"classification_metrics": cls_metrics})
        if out_path is not None:
            report = metrics.model_dump()
            report |= {
                "periods_per_year": periods_per_year,
                "n_overnight_gaps": n_gaps,
                "config": cfg.model_dump(),
            }
            if oos_drift is not None:
                report["distribution_shift"] = oos_drift
            Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")

        self.last_monte_carlo = None
        if cfg.mc_enabled:
            pos_al, mkt_al, _, _, ts_al = _align_execution_series(
                scores=scores,
                positions=positions,
                y=oos.y,
                timestamps=oos.timestamps,
                close_px=close,
                open_px=open_px,
                execution_price=cfg.execution_price,
            )
            friction = FrictionCostModel(cfg.fee_bps, cfg.slippage_bps)
            net_al = friction.net_returns(pos_al * mkt_al, pos_al)
            mc_report = run_oos_monte_carlo(
                positions=pos_al,
                market_returns=mkt_al,
                net_returns=net_al,
                periods_per_year=periods_per_year,
                cfg=cfg,
                timestamps=ts_al,
            )
            self.last_monte_carlo = mc_report
            if mc_out_path is not None:
                Path(mc_out_path).write_text(
                    json.dumps(mc_report.model_dump(), indent=2), encoding="utf-8"
                )
        # Tier 2 (realistic execution) only validates strategies Tier 1 already accepted.
        # Respects realworld_cfg.enabled when realworld_cfg is explicitly provided;
        # defaults to enabled when a caller passes ohlcv_df without realworld_cfg.
        rw_metrics: RealWorldMetrics | None = None
        tier2_enabled = True if realworld_cfg is None else realworld_cfg.enabled
        if ohlcv_df is not None and metrics.accepted and tier2_enabled:
            rw_metrics = RealWorldBacktestRunner(realworld_cfg or RealWorldConfig()).run(
                ohlcv_df=ohlcv_df, positions=positions
            )
        return metrics, rw_metrics

    @staticmethod
    def _price_series(
        X: NDArray[np.float32], feature_names: Sequence[str], col: str
    ) -> NDArray[np.float64]:
        if col not in feature_names:
            raise BacktestError(f"price column '{col}' not found in feature names")
        px = X[:, list(feature_names).index(col)].astype(np.float64)
        if not (np.isfinite(px).all() and (px > 0).all()):
            raise BacktestError(f"price column '{col}' must be finite and > 0 on every OOS bar")
        return px


def _align_execution_series(
    *,
    scores: NDArray[np.float32],
    positions: NDArray[np.float64],
    y: NDArray[np.int32],
    timestamps: NDArray[np.datetime64],
    close_px: NDArray[np.float64],
    open_px: NDArray[np.float64] | None,
    execution_price: Literal["close", "next_open"],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float32],
    NDArray[np.int32],
    NDArray[np.datetime64],
]:
    if execution_price == "next_open":
        if open_px is None:
            raise BacktestError("open price series required for execution_price='next_open'")
        market = open_px[2:] / open_px[1:-1] - 1.0
        return positions[:-2], market, scores[:-2], y[:-2], timestamps[:-2]
    market = close_px[1:] / close_px[:-1] - 1.0
    return positions[:-1], market, scores[:-1], y[:-1], timestamps[:-1]


def evaluate_segment_execution(
    *,
    scores: NDArray[np.float32],
    positions: NDArray[np.float64],
    y: NDArray[np.int32],
    timestamps: NDArray[np.datetime64],
    close_px: NDArray[np.float64],
    open_px: NDArray[np.float64] | None,
    execution_price: Literal["close", "next_open"],
    cfg: BacktestConfig,
    latency_ms: float | None = None,
    latency_budget_ms: float = 5.0,
) -> tuple[OOSMetrics, float, int]:
    """Shared execution return-alignment and metric evaluation for Tier 1 and diagnostics."""
    pos, market, eval_scores, eval_y, eval_ts = _align_execution_series(
        scores=scores,
        positions=positions,
        y=y,
        timestamps=timestamps,
        close_px=close_px,
        open_px=open_px,
        execution_price=execution_price,
    )
    periods_per_year = _periods_per_year(timestamps)
    n_gaps = _count_gaps(timestamps)
    friction = FrictionCostModel(cfg.fee_bps, cfg.slippage_bps)
    gross = pos * market
    metrics = evaluate_oos_performance(
        scores=eval_scores,
        y=eval_y,
        gross_returns=gross,
        net_returns=friction.net_returns(gross, pos),
        turnover=friction.turnover(pos),
        market_returns=market,
        periods_per_year=periods_per_year,
        latency_ms=latency_ms,
        cfg=cfg,
        latency_budget_ms=latency_budget_ms,
        timestamps=eval_ts,
    )
    return metrics, periods_per_year, n_gaps


def _compute_classification_metrics(
    predictor: object,
    bundle_dir: Path,
    X: NDArray[np.float32],
    y: NDArray[np.int32],
) -> ClassificationMetrics | None:
    """Compute OOS label-prediction metrics when the bundle predictor exposes predict_proba."""
    predict_proba = getattr(predictor, "predict_proba", None)
    if predict_proba is None:
        return None
    meta_path = bundle_dir / "ensemble_meta.json"
    classes = None
    class_multipliers = None
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        classes = meta.get("classes")
        raw_mults = meta.get("class_multipliers")
        if isinstance(raw_mults, list) and raw_mults:
            class_multipliers = raw_mults
    proba = np.asarray(predict_proba(X), dtype=np.float32)
    return calc_classification_metrics(
        y, proba, classes=classes, class_multipliers=class_multipliers
    )


def _latency_ms(predictor: object, row: NDArray[np.float32], repeats: int) -> float:
    predictor.predict(row)  # type: ignore[attr-defined]  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predictor.predict(row)  # type: ignore[attr-defined]
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def _periods_per_year(timestamps: NDArray[np.datetime64]) -> float:
    span = (timestamps[-1] - timestamps[0]) / np.timedelta64(1, "s")
    if not span > 0:
        raise BacktestError("OOS timestamps must be strictly increasing to annualize")
    return float((len(timestamps) - 1) / (span / _SECONDS_PER_YEAR))


def _count_gaps(timestamps: NDArray[np.datetime64]) -> int:
    steps = np.diff(timestamps).astype("timedelta64[s]").astype(np.int64)
    return int(np.count_nonzero(steps > _GAP_FACTOR * np.median(steps)))
