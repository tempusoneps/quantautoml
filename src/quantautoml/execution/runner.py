"""Standalone runner for Step 06 (Predict-to-Order) on any completed run directory."""

from __future__ import annotations

import json
import time
import tomllib
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from quantautoml.common.config import BacktestConfig, ExecutionConfig
from quantautoml.common.exceptions import ExecutionError
from quantautoml.execution.contracts import (
    ExecutionContext,
    ExecutionMetricsSummary,
    PolicyArtifact,
)
from quantautoml.execution.exporter import build_engine_from_artifact, export_order_engine
from quantautoml.execution.selector import (
    PolicySelectionResult,
    PolicySelector,
    evaluate_weights_summary,
)
from quantautoml.packaging.predictor_loader import load_predictor


@dataclass(frozen=True)
class ExecutionRunResult:
    out_dir: Path
    selection: PolicySelectionResult
    oos_summary: ExecutionMetricsSummary
    artifact_path: Path
    engine_path: Path


def _load_execution_config(run_dir: Path, config_path: Path | None) -> tuple[ExecutionConfig, BacktestConfig]:
    run_cfg_path = run_dir / "config.toml"
    raw_run = tomllib.loads(run_cfg_path.read_text(encoding="utf-8")) if run_cfg_path.is_file() else {}
    bt_cfg = BacktestConfig.model_validate(raw_run["backtest"]) if "backtest" in raw_run else BacktestConfig()

    if config_path is not None:
        raw_exec = tomllib.loads(config_path.read_text(encoding="utf-8"))
        exec_section = raw_exec.get("execution", raw_exec)
        exec_cfg = ExecutionConfig.model_validate(exec_section)
    elif "execution" in raw_run:
        exec_cfg = ExecutionConfig.model_validate(raw_run["execution"])
    else:
        exec_cfg = ExecutionConfig()
    return exec_cfg, bt_cfg


def _context_from_arrays(
    *,
    X: np.ndarray,
    ts: np.ndarray,
    proba: np.ndarray,
    scores: np.ndarray,
    feature_names: list[str],
    classes: tuple[float, ...],
    bt_cfg: BacktestConfig,
) -> ExecutionContext:
    close_px = _col(X, feature_names, bt_cfg.price_col)
    open_px = _col(X, feature_names, bt_cfg.open_col) if bt_cfg.open_col in feature_names else close_px
    high_px = _col(X, feature_names, "High") if "High" in feature_names else np.maximum(open_px, close_px)
    low_px = _col(X, feature_names, "Low") if "Low" in feature_names else np.minimum(open_px, close_px)
    return ExecutionContext(
        proba=np.asarray(proba, dtype=np.float32),
        scores=np.asarray(scores, dtype=np.float32),
        classes=classes,
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        close_px=close_px,
        timestamps=ts,
        cost_bps=float(bt_cfg.fee_bps + bt_cfg.slippage_bps),
    )


def _build_context(
    *,
    seg_path: Path,
    predictor: object,
    feature_names: list[str],
    classes: tuple[float, ...],
    bt_cfg: BacktestConfig,
    cached_proba: np.ndarray | None = None,
    cached_scores: np.ndarray | None = None,
    cached_index: np.ndarray | None = None,
    seg_name: str = "",
) -> tuple[ExecutionContext, np.ndarray, np.ndarray]:
    data = np.load(seg_path)
    X = data["X"]
    y = data["y"]
    ts = data["timestamps"]
    idx = data["index"]
    if cached_proba is not None and cached_scores is not None and cached_index is not None:
        if not np.array_equal(np.asarray(cached_index), np.asarray(idx)):
            raise ExecutionError(
                f"Pre-refit OOS cache index mismatch for '{seg_name}' segment"
            )
        if cached_proba.ndim != 2 or cached_proba.shape != (len(X), len(classes)):
            raise ExecutionError(
                f"Pre-refit OOS cache proba shape {cached_proba.shape} != ({len(X)}, {len(classes)})"
            )
        proba = np.asarray(cached_proba, dtype=np.float32)
        scores = np.asarray(cached_scores, dtype=np.float32)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proba = np.asarray(predictor.predict_proba(X), dtype=np.float32)  # type: ignore[attr-defined]
            scores = np.asarray(predictor.predict(X), dtype=np.float32)  # type: ignore[attr-defined]
    ctx = _context_from_arrays(
        X=X,
        ts=ts,
        proba=proba,
        scores=scores,
        feature_names=feature_names,
        classes=classes,
        bt_cfg=bt_cfg,
    )
    return ctx, y, idx


def _instantiate_predictor(predictor_cls: type[object], bundle_dir: Path) -> object:
    try:
        return predictor_cls(bundle_dir, warn_on_drift=False)  # type: ignore[call-arg]
    except TypeError:
        return predictor_cls(bundle_dir)  # type: ignore[call-arg]


def _col(X: np.ndarray, names: list[str], col: str) -> np.ndarray:
    if col not in names:
        raise ExecutionError(f"Required price column {col!r} not found in features_schema.json")
    return X[:, names.index(col)].astype(np.float64)


def run_execution_on_run_dir(
    run_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> ExecutionRunResult:
    """Run independent Predict-to-Order Step 06 on a completed QuantAutoML run directory.

    Fits edge means on Train (or Cal-A fallback), searches policies on Cal-A/Cal-B,
    selects with hurdle gate on Val, exports standalone pure-numpy ``order_engine.py``,
    and evaluates once blind on OOS.
    """
    rdir = Path(run_dir)
    bundle_dir = rdir / "05_packaging" / "bundle"
    seg_dir = rdir / "01_data" / "segments"
    if not (bundle_dir / "predictor.py").is_file():
        raise ExecutionError(f"Model bundle not found at {bundle_dir}")
    if not (seg_dir / "oos.npz").is_file() or not (seg_dir / "val.npz").is_file():
        raise ExecutionError(f"Required segments (val.npz, oos.npz) not found in {seg_dir}")

    t_ctx = time.perf_counter()
    exec_cfg, bt_cfg = _load_execution_config(rdir, Path(config_path) if config_path else None)
    schema = json.loads((bundle_dir / "features_schema.json").read_text(encoding="utf-8"))
    meta = json.loads((bundle_dir / "ensemble_meta.json").read_text(encoding="utf-8"))
    feature_names = list(schema["input_features"])
    classes = tuple(float(c) for c in meta["classes"])
    predictor = _instantiate_predictor(
        load_predictor(bundle_dir / "predictor.py").Predictor, bundle_dir
    )

    cache_path = rdir / "04_ensemble" / "03_cal_oos_predictions.npz"
    cal_cache = np.load(cache_path) if cache_path.is_file() else None

    cal_contexts: list[tuple[str, ExecutionContext, np.ndarray]] = []
    for name in ("cal_a", "cal_b"):
        p = seg_dir / f"{name}.npz"
        if p.is_file():
            c_proba = cal_cache[f"{name}_proba"] if cal_cache is not None and f"{name}_proba" in cal_cache else None
            c_scores = cal_cache[f"{name}_scores"] if cal_cache is not None and f"{name}_scores" in cal_cache else None
            c_idx = cal_cache[f"{name}_index"] if cal_cache is not None and f"{name}_index" in cal_cache else None
            ctx, _, idx = _build_context(
                seg_path=p,
                predictor=predictor,
                feature_names=feature_names,
                classes=classes,
                bt_cfg=bt_cfg,
                cached_proba=c_proba,
                cached_scores=c_scores,
                cached_index=c_idx,
                seg_name=name,
            )
            cal_contexts.append((name, ctx, idx))

    # OOF_ASSISTED mode: cal_a.npz/cal_b.npz do not exist on disk; slice from train.npz using cache indices
    if not cal_contexts and cal_cache is not None and (seg_dir / "train.npz").is_file():
        tr_data = np.load(seg_dir / "train.npz")
        tr_X, tr_ts, tr_idx = tr_data["X"], tr_data["timestamps"], tr_data["index"]
        for name in ("cal_a", "cal_b"):
            if f"{name}_index" in cal_cache and f"{name}_proba" in cal_cache and f"{name}_scores" in cal_cache:
                c_idx = np.asarray(cal_cache[f"{name}_index"])
                pos = np.searchsorted(tr_idx, c_idx)
                if pos.size == 0 or np.any(pos >= len(tr_idx)) or not np.array_equal(tr_idx[pos], c_idx):
                    raise ExecutionError(
                        f"OOF pre-refit cache index mismatch for '{name}' against train.npz"
                    )
                ctx = _context_from_arrays(
                    X=tr_X[pos],
                    ts=tr_ts[pos],
                    proba=cal_cache[f"{name}_proba"],
                    scores=cal_cache[f"{name}_scores"],
                    feature_names=feature_names,
                    classes=classes,
                    bt_cfg=bt_cfg,
                )
                cal_contexts.append((name, ctx, c_idx))

    if not cal_contexts:
        raise ExecutionError(f"No calibration segments (cal_a.npz / cal_b.npz) found in {seg_dir}")

    drift_reports: dict[str, object] = {}
    val_ctx, _, val_idx = _build_context(
        seg_path=seg_dir / "val.npz",
        predictor=predictor,
        feature_names=feature_names,
        classes=classes,
        bt_cfg=bt_cfg,
    )
    val_drift = getattr(predictor, "last_drift_report", None)
    if val_drift is not None:
        drift_reports["val"] = val_drift
    oos_ctx, _, oos_idx = _build_context(
        seg_path=seg_dir / "oos.npz",
        predictor=predictor,
        feature_names=feature_names,
        classes=classes,
        bt_cfg=bt_cfg,
    )
    oos_drift = getattr(predictor, "last_drift_report", None)
    if oos_drift is not None:
        drift_reports["oos"] = oos_drift

    # Fit class expected returns strictly on Train (or Cal-A if train.npz absent)
    train_path = seg_dir / "train.npz"
    if train_path.is_file():
        tr = np.load(train_path)
        fit_y = tr["y"]
        fit_close = _col(tr["X"], feature_names, bt_cfg.price_col)
    else:
        ca = np.load(seg_dir / "cal_a.npz")
        fit_y = ca["y"]
        fit_close = _col(ca["X"], feature_names, bt_cfg.price_col)

    print(
        f"[06_execution] build_contexts: {len(cal_contexts)} cal + val + oos "
        f"({time.perf_counter() - t_ctx:.2f}s)",
        flush=True,
    )

    t_sel = time.perf_counter()
    selector = PolicySelector(exec_cfg, session_flat_time=bt_cfg.eod_flat_time)
    selection = selector.select(
        fit_y=fit_y,
        fit_close=fit_close,
        cal_contexts=cal_contexts,
        val_context=("val", val_ctx, val_idx),
        oos_index=oos_idx,
    )
    print(
        f"[06_execution] policy_selection: {selection.artifact.policy_name}, "
        f"{len(selection.candidates)} candidates ({time.perf_counter() - t_sel:.2f}s)",
        flush=True,
    )

    t_exp = time.perf_counter()
    dest = Path(out_dir) if out_dir is not None else (rdir / "06_execution")
    dest.mkdir(parents=True, exist_ok=True)
    artifact_path, engine_path = export_order_engine(selection.artifact, dest)

    # Generate blind OOS order plan once using frozen artifact (with optional causal Val warm-up)
    engine = build_engine_from_artifact(selection.artifact)
    oos_plan = (
        engine.generate_batch(oos_ctx, warmup_ctx=val_ctx)
        if exec_cfg.causal_warmup
        else engine.generate_batch(oos_ctx)
    )
    oos_summary = evaluate_weights_summary(
        weights=oos_plan.target_weights,
        ctx=oos_ctx,
        execution_price=selection.artifact.execution_price,
        lcb_z=exec_cfg.selection_lcb_z,
    )

    # Persist tournament, OOS order plan, and OOS summary report
    tournament_payload = {
        "selected": selection.selected_candidate.model_dump(),
        "baseline_val_net_sharpe": selection.baseline_val_net_sharpe,
        "hurdle_applied": selection.hurdle_applied,
        "n_candidates": len(selection.candidates),
        "top_candidates": [c.model_dump() for c in selection.candidates[:10]],
    }
    (dest / "01_policy_tournament.json").write_text(
        json.dumps(tournament_payload, indent=2), encoding="utf-8"
    )
    np.savez(
        dest / "03_oos_order_plan.npz",
        target_weights=oos_plan.target_weights,
        edge_bps=oos_plan.edge_bps,
        confidence=oos_plan.confidence,
        timestamps=oos_ctx.timestamps,
    )
    oos_report: dict[str, object] = {
        "policy_name": selection.artifact.policy_name,
        "execution_price": selection.artifact.execution_price,
        "oos_metrics": oos_summary.model_dump(),
        "val_metrics": selection.selected_candidate.val_metrics.model_dump(),
    }
    if drift_reports:
        oos_report["distribution_shift"] = drift_reports
    (dest / "04_oos_execution_report.json").write_text(
        json.dumps(oos_report, indent=2), encoding="utf-8"
    )
    print(
        f"[06_execution] export_oos_plan: {len(oos_plan.target_weights)} bars "
        f"({time.perf_counter() - t_exp:.2f}s)",
        flush=True,
    )

    return ExecutionRunResult(
        out_dir=dest,
        selection=selection,
        oos_summary=oos_summary,
        artifact_path=artifact_path,
        engine_path=engine_path,
    )
