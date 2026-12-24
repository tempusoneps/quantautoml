#!/usr/bin/env python3
"""Extract standardized Markdown insights from QuantAutoML run directories.

Usage:
    python3 extract_insights.py runs/tb5_label_nov24v5
    python3 extract_insights.py runs/tb5_label_nov24v5 --out insights/2026Dec/tb5_label_nov24v5.md
    python3 extract_insights.py runs/tb5_label_nov24v4 runs/tb5_label_nov24v5 --compare
    python3 extract_insights.py runs/dec15_01 --parent dec14_01 --hypothesis "..." --verdict improved
    python3 extract_insights.py --check-config config.toml
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_MONTH_ABBR = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def _load_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_toml(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _fmt(val: Any, spec: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "Có" if val else "Không"
    if isinstance(val, (int, float)):
        if isinstance(val, float) and not math.isfinite(val):
            return "—"
        return f"{val:{spec}}{suffix}"
    return str(val)


def _pct(val: Any, digits: int = 2, already_pct: bool = False) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "—"
    num = float(val) if already_pct else float(val) * 100.0
    return f"{num:.{digits}f}%"


def _badge(passed: bool | None) -> str:
    if passed is None:
        return "—"
    return "✅ ĐẠT" if passed else "❌ KHÔNG ĐẠT"


def _short_date(ts: str | None) -> str:
    if not ts:
        return "—"
    return str(ts).replace("T", " ")[:16]


def _format_best_params(bp: dict[str, Any]) -> str:
    """Format flat or dual-head nested Optuna ``best_params`` for Markdown table cells."""

    def _fmt_flat(d_params: dict[str, Any]) -> str:
        return ", ".join(
            f"{pk}={pv:.4g}" if isinstance(pv, float) else f"{pk}={pv}"
            for pk, pv in d_params.items()
        )

    if isinstance(bp.get("regime"), dict) and isinstance(bp.get("direction"), dict):
        return f"Reg({_fmt_flat(bp['regime'])}) \\| Dir({_fmt_flat(bp['direction'])})"
    return _fmt_flat(bp)


def _parse_trades_csv(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(row)
    if not rows:
        return {"n": 0}

    def _side_stats(subset: list[dict[str, str]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0, "wins": 0, "win_rate": 0.0, "total_pnl": 0.0, "avg_pnl": 0.0}
        pnls = [float(r["PnL"]) for r in subset if r.get("PnL")]
        wins = sum(1 for p in pnls if p > 0)
        return {
            "n": len(pnls),
            "wins": wins,
            "win_rate": wins / len(pnls) if pnls else 0.0,
            "total_pnl": sum(pnls),
            "avg_pnl": statistics.mean(pnls) if pnls else 0.0,
        }

    longs = [r for r in rows if float(r.get("Size", "0") or 0) > 0]
    shorts = [r for r in rows if float(r.get("Size", "0") or 0) < 0]
    all_pnls = [float(r["PnL"]) for r in rows if r.get("PnL")]
    commissions = [float(r["Commission"]) for r in rows if r.get("Commission")]
    ret_pcts = [float(r["ReturnPct"]) * 100.0 for r in rows if r.get("ReturnPct")]
    bars = [
        int(float(r["ExitBar"])) - int(float(r["EntryBar"]))
        for r in rows
        if r.get("EntryBar") and r.get("ExitBar")
    ]
    return {
        "n": len(all_pnls),
        "total_pnl": sum(all_pnls),
        "total_commission": sum(commissions) if commissions else None,
        "best_pnl": max(all_pnls) if all_pnls else None,
        "worst_pnl": min(all_pnls) if all_pnls else None,
        "best_ret_pct": max(ret_pcts) if ret_pcts else None,
        "worst_ret_pct": min(ret_pcts) if ret_pcts else None,
        "median_bars": statistics.median(bars) if bars else None,
        "max_bars": max(bars) if bars else None,
        "long": _side_stats(longs),
        "short": _side_stats(shorts),
    }


def _summarize_tournament(tour: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not tour or not isinstance(tour.get("rankings"), list):
        return []
    by_model: dict[str, list[dict[str, Any]]] = {}
    for entry in tour["rankings"]:
        name = str(entry.get("model_name", "unknown"))
        by_model.setdefault(name, []).append(entry)

    rows: list[dict[str, Any]] = []
    for name, entries in by_model.items():
        best = max(entries, key=lambda e: float(e.get("ic_sharpe", float("-inf"))))
        fold_ics = [float(x) for x in best.get("fold_ics", [])]
        rows.append(
            {
                "model_name": name,
                "n_trials": len(entries),
                "best_trial_id": best.get("trial_id"),
                "best_ic_sharpe": best.get("ic_sharpe"),
                "mean_ic": best.get("mean_ic"),
                "fold_min": min(fold_ics) if fold_ics else None,
                "fold_max": max(fold_ics) if fold_ics else None,
                "fold_std": statistics.stdev(fold_ics) if len(fold_ics) >= 2 else 0.0,
            }
        )
    rows.sort(key=lambda r: float(r["best_ic_sharpe"] or float("-inf")), reverse=True)
    return rows


def _spearman_rank_ic_np(x: Any, y: Any) -> float | None:
    """Fast pure-NumPy Spearman Rank IC with average tie handling."""
    import numpy as np

    mask = np.isfinite(x) & np.isfinite(y) & (y != -1)
    if int(np.sum(mask)) < 10:
        return None
    xv = np.asarray(x[mask], dtype=np.float64)
    yv = np.asarray(y[mask], dtype=np.float64)

    def _avg_ranks(arr: Any) -> Any:
        _, inv, counts = np.unique(arr, return_inverse=True, return_counts=True)
        csum = np.cumsum(counts, dtype=np.float64)
        starts = csum - counts
        avg = starts + (counts - 1.0) * 0.5
        return avg[inv]

    rx = _avg_ranks(xv)
    ry = _avg_ranks(yv)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def _extract_selected_matrix(
    seg_path: Path,
    bundle_dir: Path,
    input_features: list[str],
    model_features: list[str],
) -> tuple[Any, Any] | None:
    """Return (X_selected [N, F], y [N]) using preprocessor.onnx or pure-NumPy fallback."""
    import numpy as np

    if not seg_path.is_file():
        return None
    data = np.load(seg_path)
    if "X" not in data:
        return None
    X_raw = np.asarray(data["X"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.float64) if "y" in data else None

    pre_path = bundle_dir / "preprocessor.onnx"
    if pre_path.is_file():
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(pre_path), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            X_sel = np.asarray(sess.run(None, {inp_name: np.ascontiguousarray(X_raw)})[0], dtype=np.float32)
            if X_sel.shape[1] == len(model_features):
                return X_sel, y
        except Exception:
            pass

    if not input_features or X_raw.shape[1] != len(input_features):
        return None
    idx_map = {name: i for i, name in enumerate(input_features)}
    cols: list[Any] = []
    for fname in model_features:
        if fname in idx_map:
            col = X_raw[:, idx_map[fname]].copy()
            col[~np.isfinite(col)] = np.nan
            cols.append(col)
        elif fname.startswith("is_nan_") and fname[7:] in idx_map:
            raw_col = X_raw[:, idx_map[fname[7:]]]
            cols.append((~np.isfinite(raw_col)).astype(np.float32))
        else:
            return None
    return np.column_stack(cols) if cols else np.empty((X_raw.shape[0], 0), dtype=np.float32), y


def _extract_onnx_split_shares(bundle_dir: Path, n_features: int) -> dict[str, Any] | None:
    """Parse TreeEnsembleClassifier split counts from model_*.onnx files."""
    if not bundle_dir.is_dir() or n_features <= 0:
        return None
    model_files = sorted(bundle_dir.glob("model_*.onnx"))
    if not model_files:
        return None
    try:
        import numpy as np
        import onnx
    except Exception:
        return None

    total_counts = np.zeros(n_features, dtype=np.int64)
    dir_counts = np.zeros(n_features, dtype=np.int64)
    reg_counts = np.zeros(n_features, dtype=np.int64)
    has_factorized = any("_dir.onnx" in p.name or "_regime.onnx" in p.name for p in model_files)

    meta = _load_json(bundle_dir / "ensemble_meta.json") or {}
    file_to_idx: dict[str, list[int]] = {}
    for entry in meta.get("factorized_models") or []:
        if not isinstance(entry, dict):
            continue
        reg_file = entry.get("regime")
        reg_idx = entry.get("regime_feature_indices")
        if isinstance(reg_file, str) and isinstance(reg_idx, list):
            file_to_idx[reg_file] = [int(i) for i in reg_idx]
        dir_file = entry.get("direction")
        dir_idx = entry.get("direction_feature_indices")
        if isinstance(dir_file, str) and isinstance(dir_idx, list):
            file_to_idx[dir_file] = [int(i) for i in dir_idx]

    for mp in model_files:
        try:
            model = onnx.load(str(mp))
        except Exception:
            continue
        idx_map = file_to_idx.get(mp.name)
        c = np.zeros(n_features, dtype=np.int64)
        for node in model.graph.node:
            if "TreeEnsemble" not in node.op_type:
                continue
            attrs = {a.name: a for a in node.attribute}
            if "nodes_featureids" not in attrs or "nodes_modes" not in attrs:
                continue
            fids = attrs["nodes_featureids"].ints
            modes = attrs["nodes_modes"].strings
            for fid, mode in zip(fids, modes):
                m_str = mode.decode("utf-8", errors="ignore") if isinstance(mode, bytes) else str(mode)
                if m_str != "LEAF":
                    if idx_map is not None:
                        if 0 <= fid < len(idx_map):
                            mapped_fid = idx_map[fid]
                        else:
                            continue
                    else:
                        mapped_fid = fid
                    if 0 <= mapped_fid < n_features:
                        c[mapped_fid] += 1
        total_counts += c
        if "_dir.onnx" in mp.name:
            dir_counts += c
        elif "_regime.onnx" in mp.name:
            reg_counts += c

    tot_sum = int(total_counts.sum())
    if tot_sum == 0:
        return None
    return {
        "has_factorized": has_factorized,
        "total_splits": tot_sum,
        "counts": total_counts.tolist(),
        "pct": [float(v) / tot_sum * 100.0 for v in total_counts],
        "dir_pct": [float(v) / max(int(dir_counts.sum()), 1) * 100.0 for v in dir_counts] if has_factorized else None,
        "reg_pct": [float(v) / max(int(reg_counts.sum()), 1) * 100.0 for v in reg_counts] if has_factorized else None,
    }


def _analyze_selected_features(
    run_dir: Path,
    selected_features: dict[str, Any] | None,
    task: dict[str, Any] | None,
    config: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Compute per-feature ONNX split share, Train/OOS Rank IC, and OOS drift diagnostics."""
    try:
        import numpy as np
    except Exception:
        return None

    bundle_dir = run_dir / "05_packaging" / "bundle"
    schema = _load_json(bundle_dir / "features_schema.json") or {}
    model_features: list[str] = list(
        schema.get("model_features")
        or (selected_features or {}).get("selected_features")
        or []
    )
    if not model_features:
        return None

    input_features: list[str] = list(
        schema.get("input_features")
        or (task or {}).get("feature_names")
        or []
    )
    seg_dir = run_dir / "01_data" / "segments"
    train_mat = _extract_selected_matrix(seg_dir / "train.npz", bundle_dir, input_features, model_features)
    oos_mat = _extract_selected_matrix(seg_dir / "oos.npz", bundle_dir, input_features, model_features)
    splits = _extract_onnx_split_shares(bundle_dir, len(model_features))

    if train_mat is None and oos_mat is None and splits is None:
        return None

    drift_z_thr = float(((config or {}).get("packaging") or {}).get("drift_z_threshold", 3.0))
    schema_mean = schema.get("train_mean")
    schema_std = schema.get("train_std")
    schema_bin = schema.get("is_binary")

    X_tr, y_tr = train_mat if train_mat is not None else (None, None)
    X_oos, y_oos = oos_mat if oos_mat is not None else (None, None)

    rows: list[dict[str, Any]] = []
    for i, fname in enumerate(model_features):
        is_bin = bool(schema_bin[i]) if (schema_bin and i < len(schema_bin)) else False
        tr_mean = float(schema_mean[i]) if (schema_mean and i < len(schema_mean)) else None
        tr_std = float(schema_std[i]) if (schema_std and i < len(schema_std)) else None

        if X_tr is not None and (tr_mean is None or tr_std is None):
            col_tr = np.asarray(X_tr[:, i], dtype=np.float64)
            fin_tr = col_tr[np.isfinite(col_tr)]
            if fin_tr.size > 0:
                tr_mean = float(np.mean(fin_tr))
                tr_std = float(max(np.std(fin_tr), 1e-8))
                is_bin = bool(np.all((fin_tr == 0.0) | (fin_tr == 1.0)))

        tr_ic = _spearman_rank_ic_np(X_tr[:, i], y_tr) if (X_tr is not None and y_tr is not None) else None
        oos_ic = _spearman_rank_ic_np(X_oos[:, i], y_oos) if (X_oos is not None and y_oos is not None) else None
        ic_flipped = bool(
            tr_ic is not None
            and oos_ic is not None
            and (tr_ic * oos_ic < 0.0)
            and abs(tr_ic) >= 0.01
            and abs(oos_ic) >= 0.01
        )

        oos_nan_pct: float | None = None
        z_shift: float | None = None
        sd_ratio: float | None = None
        outlier_pct: float | None = None
        if X_oos is not None and X_oos.shape[0] > 0:
            col_oos = np.asarray(X_oos[:, i], dtype=np.float64)
            fin_mask = np.isfinite(col_oos)
            oos_nan_pct = float(1.0 - np.mean(fin_mask))
            fin_oos = col_oos[fin_mask]
            if fin_oos.size > 0 and tr_mean is not None and tr_std is not None and tr_std > 1e-12:
                if not is_bin:
                    z_shift = float((np.mean(fin_oos) - tr_mean) / tr_std)
                    sd_ratio = float(np.std(fin_oos) / tr_std)
                    outlier_pct = float(np.mean(np.abs((fin_oos - tr_mean) / tr_std) > drift_z_thr))
                else:
                    z_shift = 0.0
                    sd_ratio = 1.0
                    outlier_pct = 0.0

        split_cnt = splits["counts"][i] if splits else None
        split_pct = splits["pct"][i] if splits else None
        dir_pct = splits["dir_pct"][i] if (splits and splits["dir_pct"] is not None) else None
        reg_pct = splits["reg_pct"][i] if (splits and splits["reg_pct"] is not None) else None

        flags: list[str] = []
        if split_cnt is not None and split_cnt == 0:
            flags.append("DEAD")
        if not is_bin and (
            (z_shift is not None and abs(z_shift) > 0.5)
            or (sd_ratio is not None and (sd_ratio < 0.5 or sd_ratio > 2.0))
        ):
            flags.append("DRIFT")
        if outlier_pct is not None and outlier_pct > 0.01:
            flags.append("OUTLIER")
        if ic_flipped:
            flags.append("FLIP")

        rows.append(
            {
                "name": fname,
                "is_binary": is_bin,
                "split_count": split_cnt,
                "split_pct": split_pct,
                "dir_pct": dir_pct,
                "reg_pct": reg_pct,
                "train_ic": tr_ic,
                "oos_ic": oos_ic,
                "ic_flipped": ic_flipped,
                "oos_nan_pct": oos_nan_pct,
                "z_shift": z_shift,
                "sd_ratio": sd_ratio,
                "outlier_pct": outlier_pct,
                "flags": flags,
            }
        )

    if splits is not None:
        rows.sort(key=lambda r: (r["split_pct"] or 0.0, abs(r["oos_ic"] or 0.0)), reverse=True)
    else:
        rows.sort(key=lambda r: abs(r["oos_ic"] or 0.0), reverse=True)

    tr_abs = [abs(r["train_ic"]) for r in rows if r["train_ic"] is not None]
    oos_abs = [abs(r["oos_ic"]) for r in rows if r["oos_ic"] is not None]
    same_sign = sum(
        1 for r in rows if r["train_ic"] is not None and r["oos_ic"] is not None and (r["train_ic"] * r["oos_ic"] > 0)
    )
    ic_pairs = sum(1 for r in rows if r["train_ic"] is not None and r["oos_ic"] is not None)
    return {
        "n_features": len(rows),
        "has_splits": splits is not None,
        "has_factorized": bool(splits["has_factorized"]) if splits else False,
        "drift_z_threshold": drift_z_thr,
        "n_dead": sum(1 for r in rows if "DEAD" in r["flags"]) if splits is not None else None,
        "n_drifted": sum(1 for r in rows if "DRIFT" in r["flags"]),
        "n_outlier": sum(1 for r in rows if "OUTLIER" in r["flags"]),
        "n_flipped": sum(1 for r in rows if "FLIP" in r["flags"]),
        "same_sign_ic": same_sign,
        "ic_pairs": ic_pairs,
        "median_train_abs_ic": statistics.median(tr_abs) if tr_abs else None,
        "median_oos_abs_ic": statistics.median(oos_abs) if oos_abs else None,
        "rows": rows,
    }


def load_run_data(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    bt_dir = (
        run_dir / "07_backtest"
        if (run_dir / "07_backtest").is_dir()
        else run_dir / "06_backtest"
    )
    config = _load_toml(run_dir / "config.toml")
    task = _load_json(run_dir / "01_data" / "02_task.json")
    selected_features = _load_json(run_dir / "02_features" / "02_selected_features.json")
    return {
        "name": run_dir.name,
        "path": run_dir,
        "manifest": _load_json(run_dir / "00_run_manifest.json"),
        "config": config,
        "ingestion": _load_json(run_dir / "01_data" / "01_ingestion_report.json"),
        "task": task,
        "split": _load_json(run_dir / "01_data" / "03_split_report.json"),
        "funnel": _load_json(run_dir / "02_features" / "01_funnel_report.json"),
        "selected_features": selected_features,
        "feature_diagnostics": _analyze_selected_features(run_dir, selected_features, task, config),
        "tournament": _summarize_tournament(
            _load_json(run_dir / "03_models" / "01_tournament_report.json")
        ),
        "decision": _load_json(run_dir / "03_models" / "02_decision_report.json"),
        "tuning": _load_json(run_dir / "03_models" / "03_tuning_report.json"),
        "ensemble": _load_json(run_dir / "04_ensemble" / "01_ensemble_report.json"),
        "calibration": _load_json(run_dir / "04_ensemble" / "02_calibration_report.json"),
        "bundle": _load_json(run_dir / "05_packaging" / "bundle" / "bundle_manifest.json"),
        "execution_policy": _load_json(run_dir / "06_execution" / "02_policy_artifact.json"),
        "execution_report": _load_json(run_dir / "06_execution" / "04_oos_execution_report.json"),
        "backtest": _load_json(bt_dir / "01_backtest_report.json"),
        "realworld": _load_json(bt_dir / "02_realworld_report.json"),
        "diagnostics": _load_json(bt_dir / "03_regime_diagnostics.json"),
        "monte_carlo": _load_json(bt_dir / "04_monte_carlo_report.json"),
        "trades": _parse_trades_csv(bt_dir / "trades.csv"),
        "returns_curve": (bt_dir / "returns_curve.png")
        if (bt_dir / "returns_curve.png").is_file()
        else None,
    }


def _extract_kpis(d: dict[str, Any]) -> dict[str, Any]:
    bt = d["backtest"] or {}
    rw = d["realworld"] or {}
    dec = d["decision"] or {}
    ing = d["ingestion"] or {}
    sel = d["selected_features"] or {}
    ens = d["ensemble"] or {}
    cal = d["calibration"] or {}
    bnd = d["bundle"] or {}
    cfg = d["config"] or {}
    bt_cfg = bt.get("config") or cfg.get("backtest") or {}
    rw_cfg = cfg.get("realworld") or {}
    ex_rep = d.get("execution_report") or {}
    ex_oos = ex_rep.get("oos_metrics") or {}
    ex_val = ex_rep.get("val_metrics") or {}
    mc = d.get("monte_carlo") or {}
    mc_boot = mc.get("block_bootstrap") or {}
    mc_pert = mc.get("execution_perturbation") or {}
    mc_perm = mc.get("permutation_test") or {}

    gross = bt.get("gross_sharpe")
    net = bt.get("net_sharpe")
    friction_drag = (gross - net) if (gross is not None and net is not None) else None
    cls = bt.get("classification_metrics") or None

    label_col = (cfg.get("labels") or {}).get("selected")
    if not label_col and ing.get("label_nan_counts"):
        keys = [k for k in ing["label_nan_counts"] if not str(k).startswith("fwd_ret_")]
        label_col = keys[0] if keys else None

    return {
        "name": d["name"],
        "report_id": d.get("report_id") or d["name"],
        "accepted": bt.get("accepted"),
        "failed_gates": bt.get("failed_gates", []),
        "task_type": (d["task"] or {}).get("task_type") or bnd.get("task_type"),
        "label_col": label_col,
        "n_rows": ing.get("n_joined_rows"),
        "n_raw_features": ing.get("n_features"),
        "n_selected_features": len(sel.get("selected_features", [])) if sel else None,
        "decision": dec.get("decision"),
        "selected_models": ", ".join(dec.get("selected_models", [])) if dec else None,
        "ensemble_ic_sharpe": ens.get("ensemble_ic_sharpe"),
        "temperature": cal.get("temperature"),
        "calibrated_ece": cal.get("calibrated_ece"),
        "onnx_max_diff": bnd.get("max_abs_diff"),
        "rank_ic": bt.get("rank_ic"),
        "icir": bt.get("icir"),
        "gross_sharpe": gross,
        "net_sharpe": net,
        "friction_drag": friction_drag,
        "daily_net_sharpe": bt.get("daily_net_sharpe"),
        "dsr": bt.get("deflated_sharpe_ratio"),
        "mdd": bt.get("max_drawdown"),
        "downside_ic": bt.get("downside_ic"),
        "mean_turnover": bt.get("mean_turnover"),
        "latency_ms": bt.get("latency_ms"),
        "execution_price": bt_cfg.get("execution_price"),
        "fee_slip_bps": (
            (bt_cfg.get("fee_bps", 0) + bt_cfg.get("slippage_bps", 0))
            if "fee_bps" in bt_cfg
            else None
        ),
        "rw_trades": rw.get("n_trades"),
        "rw_win_rate": rw.get("win_rate"),
        "rw_profit_factor": rw.get("profit_factor"),
        "rw_return_pct": rw.get("return_pct"),
        "rw_buy_hold_pct": rw.get("buy_hold_return_pct"),
        "rw_sharpe": rw.get("sharpe_ratio_bt"),
        "rw_sortino": rw.get("sortino_ratio"),
        "rw_calmar": rw.get("calmar_ratio"),
        "rw_mdd_pct": rw.get("max_drawdown_pct"),
        "rw_avg_bars": rw.get("avg_holding_bars"),
        "rw_size": rw_cfg.get("size"),
        "rw_trade_on_close": rw_cfg.get("trade_on_close"),
        "cls_accuracy": cls.get("accuracy") if cls else None,
        "cls_balanced_accuracy": cls.get("balanced_accuracy") if cls else None,
        "cls_macro_f1": cls.get("macro_f1") if cls else None,
        "cls_weighted_f1": cls.get("weighted_f1") if cls else None,
        "cls_log_loss": cls.get("log_loss") if cls else None,
        "cls_roc_auc": cls.get("roc_auc") if cls else None,
        "cls_ece": cls.get("ece") if cls else None,
        "exec_policy": ex_rep.get("policy_name"),
        "exec_price": ex_rep.get("execution_price"),
        "exec_val_net_sharpe": ex_val.get("net_sharpe"),
        "exec_oos_gross_sharpe": ex_oos.get("gross_sharpe"),
        "exec_oos_net_sharpe": ex_oos.get("net_sharpe"),
        "exec_oos_gross_return_pct": ex_oos.get("gross_return_pct"),
        "exec_oos_net_return_pct": ex_oos.get("net_return_pct"),
        "exec_oos_cost_drag_pct": ex_oos.get("cost_drag_pct"),
        "exec_oos_mdd": ex_oos.get("max_drawdown"),
        "exec_oos_n_trades": ex_oos.get("n_trades"),
        "feat_n_dead": (d.get("feature_diagnostics") or {}).get("n_dead"),
        "feat_n_drifted": (d.get("feature_diagnostics") or {}).get("n_drifted"),
        "feat_n_flipped": (d.get("feature_diagnostics") or {}).get("n_flipped"),
        "feat_median_oos_abs_ic": (d.get("feature_diagnostics") or {}).get("median_oos_abs_ic"),
        "mc_sharpe_p05": mc_boot.get("sharpe_p05"),
        "mc_sharpe_p50": mc_boot.get("sharpe_p50"),
        "mc_sharpe_p95": mc_boot.get("sharpe_p95"),
        "mc_mdd_p95": mc_boot.get("mdd_p95"),
        "mc_mdd_p99": mc_boot.get("mdd_p99"),
        "mc_prob_loss": mc_boot.get("prob_loss"),
        "mc_pert_sharpe_p05": mc_pert.get("net_sharpe_p05"),
        "mc_pert_survival_gate": mc_pert.get("survival_rate_sharpe_gate"),
        "mc_perm_p_value": mc_perm.get("p_value"),
        "mc_perm_z_score": mc_perm.get("z_score"),
    }


def render_single_report(d: dict[str, Any], out_file: Path) -> str:
    k = _extract_kpis(d)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    verdict = _badge(k["accepted"])
    failed = ", ".join(k["failed_gates"]) if k["failed_gates"] else "Không có"

    report_id = d.get("report_id") or d["name"]
    title = (
        f"# Báo Cáo Phân Tích Lần Chạy: `{report_id}` (`{d['name']}`)"
        if report_id != d["name"]
        else f"# Báo Cáo Phân Tích Lần Chạy: `{report_id}`"
    )

    lines: list[str] = [
        title,
        "",
        f"> **Kết quả:** {verdict} | **Bài toán:** `{k['task_type'] or '—'}` | "
        f"**Nhãn:** `{k['label_col'] or '—'}` | **Mô hình:** `{k['selected_models'] or '—'}` | "
        f"**Thời điểm tạo:** {now}",
        f"> **Thư mục chạy:** `{_rel_run_dir(d['path'])}` | **Cổng không đạt:** `{failed}`",
        "",
        "---",
        "",
        "## 1. Bảng Điểm Tổng Quan (Executive Scorecard)",
        "",
        "| Chỉ số | Giá trị | Ghi chú |",
        "| :--- | ---: | :--- |",
        f"| **OOS Rank IC** | {_fmt(k['rank_ic'])} | Tập OOS mù (Tier 1) |",
        f"| **OOS ICIR** | {_fmt(k['icir'])} | Độ ổn định Rolling IC |",
        f"| **Gross → Net Sharpe** | {_fmt(k['gross_sharpe'], '.2f')} → **{_fmt(k['net_sharpe'], '.2f')}** | Hao hụt do phí/trượt giá: {_fmt(k['friction_drag'], '.2f')} |",
        f"| **Daily Net Sharpe** | {_fmt(k['daily_net_sharpe'], '.2f')} | Quy năm ×√252 |",
        f"| **Deflated Sharpe (DSR)** | {_fmt(k['dsr'])} | Hiệu chỉnh đa kiểm định |",
        f"| **Tier 1 Max Drawdown** | {_pct(k['mdd'])} | Backtest vector hóa OOS |",
        f"| **Downside IC** | {_fmt(k['downside_ic'])} | Phân vị các nến biến động mạnh |",
        f"| **Vòng quay trung bình (Mean Turnover)** | {_pct(k['mean_turnover'])} | Trên mỗi nến |",
        f"| **Độ trễ ONNX / Sai số tối đa** | {_fmt(k['latency_ms'], '.3f', ' ms')} / {_fmt(k['onnx_max_diff'], '.2e')} | Ngưỡng < 5 ms, < 1e-4 |",
    ]
    if k["exec_oos_net_sharpe"] is not None:
        lines.append(
            f"| **Execution OOS Net Sharpe (`{k['exec_price'] or '—'}`)** | "
            f"{_fmt(k['exec_oos_gross_sharpe'], '.2f')} → **{_fmt(k['exec_oos_net_sharpe'], '.2f')}** | "
            f"Policy: `{k['exec_policy'] or '—'}`, Val Net Sharpe: {_fmt(k['exec_val_net_sharpe'], '.2f')}, "
            f"Net Ret: {_pct(k['exec_oos_net_return_pct'], 2, True)} |"
        )
    lines += [
        f"| **Lợi nhuận Tier 2 vs Buy & Hold** | {_pct(k['rw_return_pct'], 2, True)} vs {_pct(k['rw_buy_hold_pct'], 2, True)} | Khớp lệnh thực tế (`tempusonebt`) |",
        f"| **Tier 2 Sharpe / Sortino / Calmar** | {_fmt(k['rw_sharpe'], '.2f')} / {_fmt(k['rw_sortino'], '.2f')} / {_fmt(k['rw_calmar'], '.2f')} | Hiệu suất điều chỉnh rủi ro Tier 2 |",
        f"| **Tier 2 Số lệnh / Win Rate / PF** | {_fmt(k['rw_trades'], 'd')} / {_pct(k['rw_win_rate'], 1)} / {_fmt(k['rw_profit_factor'], '.2f')} | MDD: {_pct(k['rw_mdd_pct'], 2, True)} |",
    ]
    if k["cls_accuracy"] is not None:
        lines.append(
            f"| **Dự đoán nhãn OOS (Acc / Macro-F1 / AUC)** | "
            f"{_pct(k['cls_accuracy'], 2)} / {_fmt(k['cls_macro_f1'], '.4f')} / {_fmt(k['cls_roc_auc'], '.4f')} | "
            f"Balanced Acc: {_pct(k['cls_balanced_accuracy'], 2)}, LogLoss: {_fmt(k['cls_log_loss'], '.4f')} |"
        )
    if k["mc_mdd_p95"] is not None:
        lines.append(
            f"| **Monte Carlo OOS (MDD P95 / Surv / p-val)** | "
            f"{_pct(k['mc_mdd_p95'])} / {_pct(k['mc_pert_survival_gate'], 1)} / {_fmt(k['mc_perm_p_value'], '.4f')} | "
            f"Boot Sharpe P05–P95: [{_fmt(k['mc_sharpe_p05'], '.2f')}, {_fmt(k['mc_sharpe_p95'], '.2f')}], "
            f"P(Loss): {_pct(k['mc_prob_loss'], 1)} |"
        )
    lines.append("")

    # 2. Configuration Snapshot
    cfg = d["config"] or {}
    bt_cfg = (d["backtest"] or {}).get("config") or cfg.get("backtest") or {}
    rw_cfg = cfg.get("realworld") or {}
    feat_cfg = cfg.get("features") or {}
    mod_cfg = cfg.get("models") or {}
    split_cfg = cfg.get("split") or {}
    lines += [
        "## 2. Cấu Hình Chính (Configuration Snapshot)",
        "",
        "| Nhóm cấu hình | Tham số chính |",
        "| :--- | :--- |",
        f"| **Dữ liệu & Phân chia** | `horizon_h={split_cfg.get('horizon_h', (d['split'] or {}).get('horizon_h', '—'))}`, "
        f"`date_from={(cfg.get('data') or {}).get('date_from', (d['ingestion'] or {}).get('date_from', '—'))}`, "
        f"`date_to={(cfg.get('data') or {}).get('date_to', (d['ingestion'] or {}).get('date_to', '—'))}` |",
        f"| **Lọc tính năng** | `icir_min={feat_cfg.get('icir_min', '—')}`, `max_features={feat_cfg.get('max_features', '—')}`, "
        f"`dcor_threshold={feat_cfg.get('dcor_threshold', '—')}`, `max_temporal_drift={feat_cfg.get('max_temporal_drift', '—')}` |",
        f"| **Mô hình** | `enabled={mod_cfg.get('enabled_models', '—')}`, `complexity_penalty={mod_cfg.get('complexity_penalty', '—')}`, "
        f"`refit_on_train_cal={mod_cfg.get('refit_on_train_cal', '—')}` |",
        f"| **Backtest (Tier 1)** | `execution_price={bt_cfg.get('execution_price', '—')}`, "
        f"`fee+slip={bt_cfg.get('fee_bps', '—')}+{bt_cfg.get('slippage_bps', '—')} bps`, "
        f"`top/exit={bt_cfg.get('top_pct', '—')}/{bt_cfg.get('exit_pct', '—')}`, "
        f"`ema={bt_cfg.get('signal_ema_span', '—')}`, `min_hold={bt_cfg.get('min_hold_bars', '—')}`"
        + (f", `eod_flat={bt_cfg['eod_flat_time']}`" if bt_cfg.get("eod_flat_time") else "")
        + " |",
        f"| **Thực chiến (Tier 2)** | `enabled={rw_cfg.get('enabled', d['realworld'] is not None)}`, "
        f"`cash={rw_cfg.get('cash', '—')}`, `commission={rw_cfg.get('commission', '—')}`, "
        f"`margin={rw_cfg.get('margin', '—')}`, `size={rw_cfg.get('size', '—')}`, "
        f"`trade_on_close={rw_cfg.get('trade_on_close', '—')}` |",
        "",
    ]

    # 3. Data & Temporal Split
    ing = d["ingestion"] or {}
    spl = d["split"] or {}
    lines += [
        "## 3. Dữ Liệu & Phân Chia Thời Gian (Phase 01)",
        "",
        f"- **Số dòng:** `{ing.get('n_joined_rows', '—')}` dòng đã ghép | **Tính năng gốc:** `{ing.get('n_features', '—')}` | "
        f"**NaN / Inf:** `{ing.get('n_nan', '—')}` / `{ing.get('n_inf', '—')}` | "
        f"**Khoảng thời gian:** `{_short_date(ing.get('t_min'))}` → `{_short_date(ing.get('t_max'))}`",
        f"- **Chế độ chia:** `{spl.get('mode', '—')}` | **Purge/Embargo `horizon_h`:** `{spl.get('horizon_h', '—')}`",
        "",
    ]
    if spl.get("segments"):
        lines += [
            "| Phân đoạn | Số dòng | Bắt đầu | Kết thúc | Số dòng loại (Embargo) | Phân bố lớp (Class Counts) |",
            "| :--- | ---: | :--- | :--- | ---: | :--- |",
        ]
        for seg in spl["segments"]:
            cc = seg.get("class_counts") or {}
            cc_str = ", ".join(f"{ck}:{cv}" for ck, cv in cc.items()) if cc else "—"
            lines.append(
                f"| `{seg.get('name')}` | {seg.get('n_rows', '—')} | {_short_date(seg.get('t_start'))} | "
                f"{_short_date(seg.get('t_end'))} | {seg.get('rows_dropped_before', 0)} | `{cc_str}` |"
            )
        lines.append("")

    # 4. Feature Funnel
    lines += ["## 4. Phễu Lọc Tính Năng (Phase 02)", ""]
    if d["funnel"]:
        lines += [
            "| Tầng lọc | Đầu vào | Đầu ra | Đã loại | Tỷ lệ loại (%) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for st in d["funnel"]:
            n_in = int(st.get("n_in", 0))
            n_out = int(st.get("n_out", 0))
            dropped = len(st.get("dropped") or {})
            drop_pct = (dropped / n_in * 100.0) if n_in > 0 else 0.0
            lines.append(f"| `{st.get('stage')}` | {n_in} | {n_out} | {dropped} | {drop_pct:.1f}% |")
        lines.append("")
    sel_feats = (d["selected_features"] or {}).get("selected_features")
    if sel_feats:
        lines.append(f"**Các tính năng được chọn ({len(sel_feats)}):** " + ", ".join(f"`{f}`" for f in sel_feats))
        lines.append("")

    fdiag = d.get("feature_diagnostics")
    if fdiag and fdiag.get("rows"):
        n_f = fdiag["n_features"]
        z_thr = fdiag.get("drift_z_threshold", 3.0)
        dead_str = f"`{fdiag['n_dead']}/{n_f}` dead (0 splits)" if fdiag.get("has_splits") else "*(chạy bằng `.venv/bin/python` để hiện ONNX split %)*"
        lines += [
            "### Đánh Giá Các Tính Năng Được Chọn (Selected Features Diagnostics)",
            "",
            f"- **Tóm tắt ({n_f} features):** {dead_str} | "
            f"**Giữ dấu IC (Train → OOS):** `{fdiag['same_sign_ic']}/{fdiag['ic_pairs']}` "
            f"(đảo dấu mạnh: `{fdiag['n_flipped']}`) | "
            f"**Median |IC|:** `{_fmt(fdiag['median_train_abs_ic'])}` → `{_fmt(fdiag['median_oos_abs_ic'])}` | "
            f"**Drift OOS:** `{fdiag['n_drifted']}/{n_f}` | **Outlier (`|z|>{z_thr:g}` > 1%):** `{fdiag['n_outlier']}/{n_f}`",
            "",
        ]
        if fdiag.get("has_factorized"):
            lines += [
                "| Tính năng | Split % (Dir / Reg) | Train IC | OOS IC | OOS NaN% | Z-shift | SD ratio | %\\|z\\|>3 | Cảnh báo |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        else:
            lines += [
                "| Tính năng | Split % | Train IC | OOS IC | OOS NaN% | Z-shift | SD ratio | %\\|z\\|>3 | Cảnh báo |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        for row in fdiag["rows"]:
            if fdiag.get("has_factorized"):
                sp_str = f"{_fmt(row['split_pct'], '.1f', '%')} ({_fmt(row['dir_pct'], '.1f')}/{_fmt(row['reg_pct'], '.1f')})"
            else:
                sp_str = _fmt(row["split_pct"], ".1f", "%")
            flag_str = ", ".join(row["flags"]) if row["flags"] else "OK"
            lines.append(
                f"| `{row['name']}` | {sp_str} | {_fmt(row['train_ic'])} | {_fmt(row['oos_ic'])} | "
                f"{_pct(row['oos_nan_pct'], 1)} | {_fmt(row['z_shift'], '+.2f')} | {_fmt(row['sd_ratio'], '.2f')} | "
                f"{_pct(row['outlier_pct'], 1)} | `{flag_str}` |"
            )
        lines.append("")

    # 5. Model Tournament, Decision & Tuning
    lines += ["## 5. Đấu Loại Mô Hình, Quyết Định & Tối Ưu Siêu Tham Số (Phase 03)", ""]
    if d["tournament"]:
        lines += [
            "### Kết Quả Tốt Nhất Theo Từng Họ Mô Hình (Tournament)",
            "",
            "| Mô hình | Số thử nghiệm | Best IC Sharpe | Mean IC | Fold IC Min | Fold IC Max | Fold IC Std |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in d["tournament"]:
            lines.append(
                f"| `{row['model_name']}` | {row['n_trials']} | {_fmt(row['best_ic_sharpe'])} | "
                f"{_fmt(row['mean_ic'])} | {_fmt(row['fold_min'])} | {_fmt(row['fold_max'])} | "
                f"{_fmt(row['fold_std'])} |"
            )
        lines.append("")

    dec = d["decision"] or {}
    if dec:
        corrs = dec.get("pairwise_correlations") or {}
        corr_str = ", ".join(f"`{ck}={cv:.3f}`" for ck, cv in corrs.items()) if corrs else "—"
        pruned = dec.get("pruned_models") or []
        pruned_str = f" | **Đã cắt tỉa (Pruned):** `{pruned}`" if pruned else ""
        lines += [
            "### Bộ Quyết Định (Decision Engine)",
            "",
            f"- **Quyết định:** `{dec.get('decision')}` → `{dec.get('selected_models')}`{pruned_str}",
            f"- **Điểm đa dạng (Diversity Score):** `{_fmt(dec.get('diversity_score'))}` | **Lợi ích biên (Marginal Gain):** `{_fmt(dec.get('marginal_gain'))}` | "
            f"**Độ nhất quán WF:** `{_pct(dec.get('wf_consistency'), 1)}`",
            f"- **Tương quan theo cặp:** {corr_str}",
            f"- **Lý do:** {dec.get('rationale', '—')}",
            "",
        ]

    tun = d["tuning"] or {}
    if tun.get("tuned_candidates"):
        lines += [
            "### Tối Ưu Siêu Tham Số (Optuna Tuning)",
            "",
            "| Mô hình | Best Score | Best IC Sharpe | Độ phức tạp | Số thử nghiệm (Bị cắt tỉa) | Tham số chính |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
        summaries = tun.get("study_summaries") or {}
        for cand in tun["tuned_candidates"]:
            mname = cand.get("model_name", "—")
            s = summaries.get(mname) or {}
            trials_str = f"{s.get('n_trials', '—')} ({s.get('n_pruned', '—')})"
            bp = cand.get("best_params") or {}
            bp_str = _format_best_params(bp)
            lines.append(
                f"| `{mname}` | {_fmt(cand.get('best_score'))} | {_fmt(cand.get('best_ic_sharpe'))} | "
                f"{_fmt(cand.get('complexity_score'))} | {trials_str} | `{bp_str}` |"
            )
        lines.append("")

    # 6. Ensemble, Calibration & Packaging
    ens = d["ensemble"] or {}
    cal = d["calibration"] or {}
    bnd = d["bundle"] or {}
    lines += [
        "## 6. Ensemble, Hiệu Chuẩn & Đóng Gói ONNX (Phase 04–05)",
        "",
        "| Giai đoạn | Chỉ số chính |",
        "| :--- | :--- |",
        f"| **Ensemble (Cal-A)** | `weights={ens.get('weights', '—')}`, `ic_sharpe={_fmt(ens.get('ensemble_ic_sharpe'))}`, "
        f"`overall_rank_ic={_fmt(ens.get('overall_rank_ic'))}`, `hurdle={_pct(ens.get('hurdle_ratio_achieved'), 2)}`, "
        f"`fallback={ens.get('fallback_reason')}` |",
        f"| **Hiệu chuẩn xác suất (Cal-B)** | `method={cal.get('method', '—')}`, `T={_fmt(cal.get('temperature'))}`, "
        f"`ECE: {_fmt(cal.get('uncalibrated_ece'))} → {_fmt(cal.get('calibrated_ece'))}`, "
        f"`rank_ic_preserved={cal.get('rank_ic_preserved', '—')}` |",
        f"| **Đóng gói ONNX (Val)** | `n_models={bnd.get('n_models', '—')}`, `max_abs_diff={_fmt(bnd.get('max_abs_diff'), '.2e')}` "
        f"(< 1e-4: {_badge(bnd.get('max_abs_diff') < 1e-4 if bnd.get('max_abs_diff') is not None else None)}) |",
        "",
    ]

    # 7. Backtest Evaluation (Phase 06)
    bt = d["backtest"] or {}
    rw = d["realworld"] or {}
    lines += ["## 7. Đánh Giá Backtest (Phase 06)", ""]
    if bt:
        gates = bt.get("gates") or {}
        bcfg = bt.get("config") or {}
        lines += [
            "### Tier 1 — Các Cổng Kiểm Duyệt OOS Vector Hóa (Hard Gates)",
            "",
            "| Cổng kiểm duyệt | Thực tế | Ngưỡng yêu cầu | Trạng thái |",
            "| :--- | ---: | ---: | :---: |",
            f"| Rank IC | {_fmt(bt.get('rank_ic'))} | > {_fmt(bcfg.get('min_rank_ic'))} | {_badge(gates.get('rank_ic'))} |",
            f"| ICIR | {_fmt(bt.get('icir'))} | > {_fmt(bcfg.get('min_icir'))} | {_badge(gates.get('icir'))} |",
            f"| Net Sharpe | {_fmt(bt.get('net_sharpe'), '.2f')} | > {_fmt(bcfg.get('min_net_sharpe'), '.2f')} | {_badge(gates.get('net_sharpe'))} |",
            f"| Max Drawdown | {_pct(bt.get('max_drawdown'))} | < {_pct(bcfg.get('max_mdd'))} | {_badge(gates.get('mdd'))} |",
            f"| Downside IC | {_fmt(bt.get('downside_ic'))} | > {_fmt(bcfg.get('min_downside_ic'), '.2f')} | {_badge(gates.get('downside_ic'))} |",
            f"| Độ trễ (Latency) | {_fmt(bt.get('latency_ms'), '.3f', ' ms')} | < 5.000 ms | {_badge(gates.get('latency'))} |",
            "",
            f"- **Số nến OOS:** `{bt.get('n_bars', '—')}` | **Số nến biến động mạnh (Stress Bars):** `{bt.get('n_stress_bars', '—')}` | "
            f"**Khoảng nhảy qua đêm (Overnight Gaps):** `{bt.get('n_overnight_gaps', '—')}` | **Số kỳ/năm:** `{_fmt(bt.get('periods_per_year'), '.1f')}`",
            "",
        ]

    cls = bt.get("classification_metrics") if bt else None
    if isinstance(cls, dict):
        lines += [
            "### Đánh Giá Dự Đoán Nhãn OOS (Classification Metrics)",
            "",
            f"- **Accuracy:** `{_pct(cls.get('accuracy'), 2)}` | **Balanced Accuracy:** `{_pct(cls.get('balanced_accuracy'), 2)}` | "
            f"**Macro-F1:** `{_fmt(cls.get('macro_f1'))}` | **Weighted-F1:** `{_fmt(cls.get('weighted_f1'))}`",
            f"- **Log Loss:** `{_fmt(cls.get('log_loss'))}` | **ROC-AUC:** `{_fmt(cls.get('roc_auc'))}` | "
            f"**OOS ECE:** `{_fmt(cls.get('ece'))}`",
            "",
        ]
        per_class = cls.get("per_class") or []
        if per_class:
            lines += [
                "| Lớp | Precision | Recall | F1 | Số mẫu (Support) |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
            for pc in per_class:
                lines.append(
                    f"| `{pc.get('label', '—')}` | {_fmt(pc.get('precision'))} | "
                    f"{_fmt(pc.get('recall'))} | {_fmt(pc.get('f1'))} | {pc.get('support', '—')} |"
                )
            lines.append("")
        cm_rows = cls.get("confusion_matrix") or []
        cls_labels = cls.get("classes") or []
        if cm_rows and cls_labels and len(cm_rows) == len(cls_labels):
            cm_header = "| Thực tế \\ Dự đoán | " + " | ".join(f"`{c}`" for c in cls_labels) + " |"
            cm_sep = "| :--- | " + " | ".join("---:" for _ in cls_labels) + " |"
            lines += [cm_header, cm_sep]
            for lbl, row_vals in zip(cls_labels, cm_rows):
                lines.append(f"| `{lbl}` | " + " | ".join(str(v) for v in row_vals) + " |")
            lines.append("")

    if rw:
        lines += [
            "### Tier 2 — Khớp Lệnh Thực Tế (`tempusonebt`)",
            "",
            "| Chỉ số | Giá trị | Chỉ số | Giá trị |",
            "| :--- | ---: | :--- | ---: |",
            f"| Tổng số lệnh | {_fmt(rw.get('n_trades'), 'd')} | Vốn cuối kỳ / Đỉnh vốn | {_fmt(rw.get('equity_final'), ',.2f')} / {_fmt(rw.get('equity_peak'), ',.2f')} |",
            f"| Tỷ lệ thắng (Win Rate) | {_pct(rw.get('win_rate'), 2)} | Lợi nhuận % vs Buy & Hold | {_pct(rw.get('return_pct'), 2, True)} vs {_pct(rw.get('buy_hold_return_pct'), 2, True)} |",
            f"| Profit Factor | {_fmt(rw.get('profit_factor'), '.3f')} | Sharpe / Sortino / Calmar | {_fmt(rw.get('sharpe_ratio_bt'), '.2f')} / {_fmt(rw.get('sortino_ratio'), '.2f')} / {_fmt(rw.get('calmar_ratio'), '.2f')} |",
            f"| Thời gian giữ lệnh TB (nến) | {_fmt(rw.get('avg_holding_bars'), '.2f')} | Max Drawdown % | {_pct(rw.get('max_drawdown_pct'), 2, True)} |",
            f"| Lệnh lỗ nặng nhất | -{_pct(rw.get('max_trade_loss_pct'), 2, True)} | — | — |",
            "",
        ]

    tr = d["trades"]
    if tr and tr.get("n", 0) > 0:
        lg, sh = tr["long"], tr["short"]
        lines += [
            "### Phân Tích Chi Tiết Lịch Sử Giao Dịch (`trades.csv`)",
            "",
            "| Chiều giao dịch | Số lệnh | Số lệnh thắng | Tỷ lệ thắng | Tổng PnL | PnL trung bình |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
            f"| Long | {lg['n']} | {lg['wins']} | {_pct(lg['win_rate'], 1)} | {_fmt(lg['total_pnl'], ',.2f')} | {_fmt(lg['avg_pnl'], ',.2f')} |",
            f"| Short | {sh['n']} | {sh['wins']} | {_pct(sh['win_rate'], 1)} | {_fmt(sh['total_pnl'], ',.2f')} | {_fmt(sh['avg_pnl'], ',.2f')} |",
            f"| **Tổng cộng** | **{tr['n']}** | **{lg['wins'] + sh['wins']}** | **{_pct((lg['wins'] + sh['wins']) / tr['n'], 1)}** | **{_fmt(tr['total_pnl'], ',.2f')}** | **{_fmt(tr['total_pnl'] / tr['n'], ',.2f')}** |",
            "",
            f"- **Tổng phí giao dịch (Commission):** `{_fmt(tr.get('total_commission'), ',.2f')}` | "
            f"**Lệnh lãi tốt nhất / lỗ nặng nhất:** `{_pct(tr.get('best_ret_pct'), 2, True)}` / `{_pct(tr.get('worst_ret_pct'), 2, True)}` | "
            f"**Thời gian giữ lệnh trung vị / tối đa (nến):** `{_fmt(tr.get('median_bars'), '.1f')}` / `{tr.get('max_bars', '—')}`",
            "",
        ]

    if d["returns_curve"] is not None:
        rel_img = os.path.relpath(d["returns_curve"], out_file.resolve().parent).replace("\\", "/")
        lines += [
            "### Đường Cong Lợi Nhuận Tích Lũy (Cumulative PnL)",
            "",
            f"![Đường cong PnL tích lũy]({rel_img})",
            "",
        ]

    diag = d["diagnostics"]
    if diag and isinstance(diag.get("segments"), dict):
        lines += [
            "### Chẩn Đoán Xuyên Chế Độ Thị Trường (`03_regime_diagnostics.json`)",
            "",
            "| Phân đoạn | Chế độ khớp | Trạng thái | Rank IC | ICIR | Gross Sharpe | Net Sharpe | Daily Net Sharpe | MDD | Nghiệm thu |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for seg_name, seg_val in diag["segments"].items():
            for mode in ("close", "next_open"):
                m = (seg_val or {}).get(mode) or {}
                if not m:
                    continue
                lines.append(
                    f"| `{seg_name}` | `{mode}` | {m.get('status', '—')} | {_fmt(m.get('rank_ic'))} | "
                    f"{_fmt(m.get('icir'))} | {_fmt(m.get('gross_sharpe'), '.2f')} | "
                    f"{_fmt(m.get('net_sharpe'), '.2f')} | {_fmt(m.get('daily_net_sharpe'), '.2f')} | "
                    f"{_pct(m.get('max_drawdown'))} | {_badge(m.get('quant_accepted'))} |"
                )
        lines.append("")

    mc = d.get("monte_carlo")
    if isinstance(mc, dict) and mc.get("block_bootstrap"):
        mb = mc.get("block_bootstrap") or {}
        mp = mc.get("execution_perturbation") or {}
        mpm = mc.get("permutation_test") or {}
        lines += [
            "### Kiểm Định Độ Bền Monte Carlo OOS (`04_monte_carlo_report.json`)",
            "",
            "| Bài kiểm định | Tham số mô phỏng | Chỉ số chính |",
            "| :--- | :--- | :--- |",
            f"| **Block Bootstrap** | `freq={mb.get('frequency', '—')}`, `obs={mb.get('n_observations', '—')}`, "
            f"`block={mb.get('block_size', '—')}`, `N={mb.get('n_simulations', '—')}` | "
            f"Sharpe P05/P50/P95: `{_fmt(mb.get('sharpe_p05'), '.2f')}` / `{_fmt(mb.get('sharpe_p50'), '.2f')}` / `{_fmt(mb.get('sharpe_p95'), '.2f')}` \\| "
            f"MDD P50/P95/P99: `{_pct(mb.get('mdd_p50'))}` / `{_pct(mb.get('mdd_p95'))}` / `{_pct(mb.get('mdd_p99'))}` \\| "
            f"P(Loss): `{_pct(mb.get('prob_loss'), 1)}`, P(MDD>=Gate): `{_pct(mb.get('prob_mdd_exceeds_gate'), 1)}` |",
            f"| **Execution Perturbation** | `N={mp.get('n_simulations', '—')}`, `episodes={mp.get('n_trade_episodes', '—')}`, "
            f"`slip_cv={_fmt(mp.get('slippage_jitter_cv'), '.2f')}`, `drop={_pct(mp.get('drop_trade_prob'), 0)}`, `delay={_pct(mp.get('delay_bar_prob'), 0)}` | "
            f"Net Sharpe P05/P50/P95: `{_fmt(mp.get('net_sharpe_p05'), '.2f')}` / `{_fmt(mp.get('net_sharpe_p50'), '.2f')}` / `{_fmt(mp.get('net_sharpe_p95'), '.2f')}` \\| "
            f"MDD P95: `{_pct(mp.get('mdd_p95'))}` \\| Survival(>Gate / >0): `{_pct(mp.get('survival_rate_sharpe_gate'), 1)}` / `{_pct(mp.get('survival_rate_positive'), 1)}` |",
            f"| **Permutation Null Test** | `N={mpm.get('n_permutations', '—')}`, `guard={mpm.get('guard_bars', '—')} bars` | "
            f"Obs Sharpe: `{_fmt(mpm.get('observed_net_sharpe'), '.2f')}` vs Null Mean/P95: `{_fmt(mpm.get('null_sharpe_mean'), '.2f')}` / `{_fmt(mpm.get('null_sharpe_p95'), '.2f')}` \\| "
            f"**p-value: `{_fmt(mpm.get('p_value'), '.4f')}`** (`z={_fmt(mpm.get('z_score'), '.2f')}`) |",
            "",
        ]

    # 8. Placeholder for Agent Qualitative Synthesis
    lines += [
        "## 8. Phân Tích Định Lượng & Hành Động Tiếp Theo",
        "",
        "<!-- AGENT_INSIGHTS_SECTION: Thay thế phần giữ chỗ này bằng chẩn đoán định lượng súc tích bằng tiếng Việt -->",
        "- **Điểm mạnh:** _TBD_",
        "- **Rủi ro & Điểm nghẽn:** _TBD_",
        "- **Thử nghiệm tiếp theo:** _TBD_",
        "",
    ]
    return "\n".join(lines)


def render_comparison_report(runs: list[dict[str, Any]]) -> str:
    kpis = [_extract_kpis(r) for r in runs]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    names = [k["report_id"] for k in kpis]
    header = "| Chỉ số | " + " | ".join(f"`{n}`" for n in names) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in names) + " |"

    rows_spec: list[tuple[str, Any]] = [
        ("Kết quả", lambda k: _badge(k["accepted"])),
        ("Nhãn", lambda k: f"`{k['label_col'] or '—'}`"),
        ("Loại bài toán", lambda k: f"`{k['task_type'] or '—'}`"),
        ("Tính năng gốc → Đã chọn", lambda k: f"{k['n_raw_features'] or '—'} → {k['n_selected_features'] or '—'}"),
        ("Mô hình được chọn", lambda k: f"`{k['selected_models'] or '—'}`"),
        ("Quyết định", lambda k: f"`{k['decision'] or '—'}`"),
        ("Cal-A Ensemble IC Sharpe", lambda k: _fmt(k["ensemble_ic_sharpe"])),
        ("Hiệu chuẩn T / ECE", lambda k: f"{_fmt(k['temperature'], '.3f')} / {_fmt(k['calibrated_ece'])}"),
        ("Sai số tối đa ONNX", lambda k: _fmt(k["onnx_max_diff"], ".2e")),
        ("**OOS Rank IC**", lambda k: f"**{_fmt(k['rank_ic'])}**"),
        ("**OOS ICIR**", lambda k: f"**{_fmt(k['icir'])}**"),
        ("Gross Sharpe", lambda k: _fmt(k["gross_sharpe"], ".2f")),
        ("**Net Sharpe (Tier 1)**", lambda k: f"**{_fmt(k['net_sharpe'], '.2f')}**"),
        ("Hao hụt phí/trượt giá (Gross-Net)", lambda k: _fmt(k["friction_drag"], ".2f")),
        ("**Daily Net Sharpe**", lambda k: f"**{_fmt(k['daily_net_sharpe'], '.2f')}**"),
        ("Deflated Sharpe (DSR)", lambda k: _fmt(k["dsr"])),
        ("Tier 1 MDD", lambda k: _pct(k["mdd"])),
        ("Downside IC", lambda k: _fmt(k["downside_ic"])),
        ("Vòng quay TB (Mean Turnover)", lambda k: _pct(k["mean_turnover"])),
        ("Độ trễ (ms)", lambda k: _fmt(k["latency_ms"], ".3f")),
        ("Giá khớp / Phí+Trượt giá", lambda k: f"`{k['execution_price'] or '—'}` / {_fmt(k['fee_slip_bps'], '.1f', ' bps')}"),
        ("Execution Policy (`next_open`)", lambda k: f"`{k['exec_policy'] or '—'}`"),
        ("**Execution OOS Net Sharpe**", lambda k: f"**{_fmt(k['exec_oos_net_sharpe'], '.2f')}**"),
        ("Execution Val Net Sharpe", lambda k: _fmt(k["exec_val_net_sharpe"], ".2f")),
        ("**Lợi nhuận Tier 2 %**", lambda k: f"**{_pct(k['rw_return_pct'], 2, True)}**"),
        ("Tier 2 Buy & Hold %", lambda k: _pct(k["rw_buy_hold_pct"], 2, True)),
        ("**Tier 2 Sharpe (BT)**", lambda k: f"**{_fmt(k['rw_sharpe'], '.2f')}**"),
        ("Tier 2 Sortino / Calmar", lambda k: f"{_fmt(k['rw_sortino'], '.2f')} / {_fmt(k['rw_calmar'], '.2f')}"),
        ("Tier 2 MDD %", lambda k: _pct(k["rw_mdd_pct"], 2, True)),
        ("Tier 2 Số lệnh", lambda k: _fmt(k["rw_trades"], "d")),
        ("Tier 2 Win Rate", lambda k: _pct(k["rw_win_rate"], 1)),
        ("Tier 2 Profit Factor", lambda k: _fmt(k["rw_profit_factor"], ".2f")),
        ("Tier 2 Thời gian giữ TB (nến)", lambda k: _fmt(k["rw_avg_bars"], ".1f")),
    ]
    if any(k["cls_accuracy"] is not None for k in kpis):
        rows_spec += [
            ("OOS Accuracy", lambda k: _pct(k["cls_accuracy"], 2)),
            ("OOS Balanced Accuracy", lambda k: _pct(k["cls_balanced_accuracy"], 2)),
            ("OOS Macro-F1", lambda k: _fmt(k["cls_macro_f1"])),
            ("OOS Log Loss", lambda k: _fmt(k["cls_log_loss"])),
            ("OOS ROC-AUC", lambda k: _fmt(k["cls_roc_auc"])),
        ]
    if any(k["mc_mdd_p95"] is not None for k in kpis):
        rows_spec += [
            ("MC Block-Boot MDD P95", lambda k: _pct(k["mc_mdd_p95"])),
            ("MC Perturbation Survival (>Gate)", lambda k: _pct(k["mc_pert_survival_gate"], 1)),
            ("MC Permutation p-value", lambda k: _fmt(k["mc_perm_p_value"], ".4f")),
        ]

    lines = [
        f"# So Sánh Các Lần Chạy: {' vs '.join(f'`{n}`' for n in names)}",
        "",
        f"> **Thời điểm tạo:** {now} | **Số lần chạy so sánh:** {len(runs)}",
        "",
        "## 1. Bảng So Sánh Chỉ Số KPI",
        "",
        header,
        sep,
    ]
    for label, fn in rows_spec:
        vals = " | ".join(str(fn(k)) for k in kpis)
        lines.append(f"| {label} | {vals} |")

    lines += [
        "",
        "## 2. Phân Tích So Sánh & Khuyến Nghị",
        "",
        "<!-- AGENT_INSIGHTS_SECTION: Thay thế phần giữ chỗ này bằng phân tích so sánh bằng tiếng Việt -->",
        "- **Mô hình vượt trội & Lý do:** _TBD_",
        "- **Yếu tố tạo khác biệt chính:** _TBD_",
        "- **Khuyến nghị lần chạy tiếp theo:** _TBD_",
        "",
    ]
    return "\n".join(lines)


def _flatten_config(cfg: dict[str, Any] | None, prefix: str = "") -> dict[str, Any]:
    if not cfg:
        return {}
    out: dict[str, Any] = {}
    for key in sorted(cfg.keys()):
        val = cfg[key]
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, dict):
            out.update(_flatten_config(val, full_key))
        else:
            out[full_key] = val
    return out


def _config_hash(flat_cfg: dict[str, Any]) -> str | None:
    if not flat_cfg:
        return None
    canonical = json.dumps(flat_cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _diff_configs(
    parent_flat: dict[str, Any], child_flat: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    diff: dict[str, dict[str, Any]] = {}
    for key in sorted(set(parent_flat) | set(child_flat)):
        old_val = parent_flat.get(key)
        new_val = child_flat.get(key)
        if old_val != new_val:
            diff[key] = {"from": old_val, "to": new_val}
    return diff


def _git_short_rev() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        return res.stdout.strip() or None
    except Exception:
        return None


def _extract_oos_window(d: dict[str, Any]) -> str | None:
    spl = d.get("split") or {}
    for seg in spl.get("segments") or []:
        if seg.get("name") == "oos":
            return f"{_short_date(seg.get('t_start'))} -> {_short_date(seg.get('t_end'))}"
    return None


def _detect_failure_modes(d: dict[str, Any], k: dict[str, Any]) -> list[str]:
    modes: list[str] = []
    if k.get("accepted") is False:
        modes.append("failed_hard_gates")
    fdrag = k.get("friction_drag")
    ex_cost = k.get("exec_oos_cost_drag_pct")
    ex_gross = k.get("exec_oos_gross_return_pct")
    if (fdrag is not None and fdrag > 0.80) or (
        ex_cost is not None and ex_gross is not None and ex_gross > 0 and (ex_cost / ex_gross) > 0.30
    ):
        modes.append("friction_drag")
    if (
        k.get("execution_price") == "close"
        and k.get("net_sharpe") is not None
        and k.get("exec_oos_net_sharpe") is not None
        and (k["net_sharpe"] - k["exec_oos_net_sharpe"]) > 0.20
    ):
        modes.append("close_vs_next_open_gap")
    if k.get("decision") == "single_model":
        modes.append("single_model_fallback")
    tr = d.get("trades") or {}
    if tr.get("n", 0) > 0:
        lg_pnl = (tr.get("long") or {}).get("total_pnl", 0.0)
        sh_pnl = (tr.get("short") or {}).get("total_pnl", 0.0)
        if (lg_pnl < 0 < sh_pnl) or (sh_pnl < 0 < lg_pnl):
            modes.append("long_short_asymmetry")
    cls = (d.get("backtest") or {}).get("classification_metrics") or {}
    per_cls = cls.get("per_class") or []
    if any((c.get("support") or 0) > 0 and (c.get("recall") or 0.0) == 0.0 for c in per_cls):
        modes.append("tail_class_collapse")
    oos_ece = k.get("cls_ece")
    cal_ece = k.get("calibrated_ece")
    if (oos_ece is not None and oos_ece > 0.05) or (
        oos_ece is not None and cal_ece is not None and (oos_ece - cal_ece) > 0.025
    ):
        modes.append("oos_ece_drift")
    if k.get("rw_profit_factor") is not None and k["rw_profit_factor"] < 1.15:
        modes.append("low_tier2_edge")
    n_sel = k.get("n_selected_features") or 0
    n_drift = k.get("feat_n_drifted")
    if n_sel > 0 and n_drift is not None and (n_drift / n_sel) >= 0.30:
        modes.append("high_feature_drift")
    if k.get("mc_perm_p_value") is not None and k["mc_perm_p_value"] > 0.05:
        modes.append("mc_not_significant")
    bt_max_mdd = ((d.get("backtest") or {}).get("config") or {}).get("max_mdd", 0.18)
    if k.get("mc_mdd_p95") is not None and k["mc_mdd_p95"] >= bt_max_mdd:
        modes.append("mc_tail_mdd_risk")
    return modes


def _round_opt(val: Any, digits: int = 4) -> Any:
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, float):
        return round(val, digits) if math.isfinite(val) else None
    return val


def load_registry(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entries.append(json.loads(line))
    return entries


def _write_registry(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + ("\n" if entries else "")
    path.write_text(text, encoding="utf-8")


def _rel_run_dir(run_dir: Path) -> str:
    resolved = run_dir.resolve()
    cwd = Path.cwd().resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        return os.path.relpath(resolved, cwd).replace("\\", "/")


def _run_datetime(run_dir: Path) -> datetime:
    for candidate in (
        run_dir / "00_run_manifest.json",
        run_dir / "07_backtest" / "01_backtest_report.json",
        run_dir / "06_backtest" / "01_backtest_report.json",
        run_dir,
    ):
        if candidate.exists():
            return datetime.fromtimestamp(candidate.stat().st_mtime)
    return datetime.now()


def _format_yearmonth(dt: datetime) -> str:
    return f"{dt.year}{_MONTH_ABBR[dt.month - 1].capitalize()}"


def _run_yearmonth(run_dir: Path) -> str:
    return _format_yearmonth(_run_datetime(run_dir))


def _run_date_prefix(run_dir: Path) -> str:
    dt = _run_datetime(run_dir)
    return f"{_MONTH_ABBR[dt.month - 1]}{dt.day:02d}"


def _resolve_report_id(
    run_dir: Path,
    *,
    explicit_id: str | None,
    insights_dir: Path,
    existing_entries: list[dict[str, Any]],
    reserved_ids: set[str],
) -> str:
    if explicit_id:
        return explicit_id.strip()

    rel_dir = _rel_run_dir(run_dir)
    for entry in existing_entries:
        if entry.get("run_dir") == rel_dir:
            return str(entry["run_id"])
    for entry in existing_entries:
        if not entry.get("run_dir") and entry.get("run_id") == run_dir.name:
            return str(entry["run_id"])

    prefix = _run_date_prefix(run_dir)
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    seqs: list[int] = []
    for entry in existing_entries:
        m = pat.match(str(entry.get("run_id") or ""))
        if m:
            seqs.append(int(m.group(1)))
    if insights_dir.is_dir():
        for md_file in insights_dir.rglob(f"{prefix}_*.md"):
            m = pat.match(md_file.stem)
            if m:
                seqs.append(int(m.group(1)))
    for rid in reserved_ids:
        m = pat.match(rid)
        if m:
            seqs.append(int(m.group(1)))
    next_seq = max(seqs, default=0) + 1
    return f"{prefix}_{next_seq:02d}"


def build_registry_entry(
    d: dict[str, Any],
    *,
    parent_run_id: str | None,
    hypothesis: str | None,
    verdict: str | None,
    existing: dict[str, Any] | None,
    entries_by_id: dict[str, dict[str, Any]],
    report_path: str | None = None,
) -> dict[str, Any]:
    k = _extract_kpis(d)
    flat_cfg = _flatten_config(d.get("config"))
    cfg_hash = _config_hash(flat_cfg)
    prev = existing or {}

    resolved_parent = parent_run_id if parent_run_id is not None else prev.get("parent_run_id")
    resolved_hyp = hypothesis if hypothesis is not None else prev.get("hypothesis")
    resolved_verdict = verdict if verdict is not None else prev.get("verdict")

    config_diff: dict[str, dict[str, Any]] = {}
    if resolved_parent:
        parent_flat: dict[str, Any] = {}
        parent_entry = entries_by_id.get(resolved_parent)
        if parent_entry and isinstance(parent_entry.get("config_flat"), dict):
            parent_flat = parent_entry["config_flat"]
        else:
            candidate_cfg = d["path"].parent / resolved_parent / "config.toml"
            if candidate_cfg.is_file():
                parent_flat = _flatten_config(_load_toml(candidate_cfg))
        if parent_flat and flat_cfg:
            config_diff = _diff_configs(parent_flat, flat_cfg)

    ing = d.get("ingestion") or {}
    report_id = d.get("report_id") or d["name"]
    resolved_report_path = (
        report_path
        or prev.get("report_path")
        or f"insights/{_run_yearmonth(d['path'])}/{report_id}.md"
    )
    return {
        "run_id": report_id,
        "run_name": d["name"],
        "run_dir": _rel_run_dir(d["path"]),
        "report_path": resolved_report_path,
        "parent_run_id": resolved_parent,
        "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": prev.get("git_commit") or _git_short_rev(),
        "label": k["label_col"],
        "task_type": k["task_type"],
        "date_range": f"{_short_date(ing.get('t_min'))} -> {_short_date(ing.get('t_max'))}",
        "oos_window": _extract_oos_window(d),
        "config_hash": cfg_hash,
        "hypothesis": resolved_hyp,
        "config_diff": config_diff,
        "verdict": resolved_verdict,
        "accepted": k["accepted"],
        "failed_gates": k["failed_gates"],
        "failure_modes": _detect_failure_modes(d, k),
        "models": {
            "decision": k["decision"],
            "selected": (d.get("decision") or {}).get("selected_models") or [],
            "n_selected_features": k["n_selected_features"],
        },
        "metrics": {
            "oos_rank_ic": _round_opt(k["rank_ic"], 4),
            "oos_icir": _round_opt(k["icir"], 4),
            "tier1_gross_sharpe": _round_opt(k["gross_sharpe"], 3),
            "tier1_net_sharpe": _round_opt(k["net_sharpe"], 3),
            "tier1_friction_drag": _round_opt(k["friction_drag"], 3),
            "tier1_mdd": _round_opt(k["mdd"], 4),
            "dsr": _round_opt(k["dsr"], 4),
            "downside_ic": _round_opt(k["downside_ic"], 4),
            "exec_policy": k["exec_policy"],
            "exec_price": k["exec_price"],
            "exec_val_net_sharpe": _round_opt(k["exec_val_net_sharpe"], 3),
            "exec_oos_net_sharpe": _round_opt(k["exec_oos_net_sharpe"], 3),
            "exec_oos_net_return_pct": _round_opt(k["exec_oos_net_return_pct"], 2),
            "exec_oos_cost_drag_pct": _round_opt(k["exec_oos_cost_drag_pct"], 2),
            "tier2_sharpe": _round_opt(k["rw_sharpe"], 3),
            "tier2_profit_factor": _round_opt(k["rw_profit_factor"], 3),
            "tier2_return_pct": _round_opt(k["rw_return_pct"], 2),
            "tier2_win_rate": _round_opt(k["rw_win_rate"], 4),
            "oos_accuracy": _round_opt(k["cls_accuracy"], 4),
            "oos_balanced_accuracy": _round_opt(k["cls_balanced_accuracy"], 4),
            "oos_macro_f1": _round_opt(k["cls_macro_f1"], 4),
            "oos_roc_auc": _round_opt(k["cls_roc_auc"], 4),
            "cal_b_ece": _round_opt(k["calibrated_ece"], 4),
            "oos_ece": _round_opt(k["cls_ece"], 4),
            "mc_sharpe_p05": _round_opt(k["mc_sharpe_p05"], 3),
            "mc_mdd_p95": _round_opt(k["mc_mdd_p95"], 4),
            "mc_prob_loss": _round_opt(k["mc_prob_loss"], 4),
            "mc_pert_survival_gate": _round_opt(k["mc_pert_survival_gate"], 4),
            "mc_perm_p_value": _round_opt(k["mc_perm_p_value"], 4),
        },
        "config_flat": flat_cfg,
    }


def upsert_registry_entry(path: Path, entry: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    entries = load_registry(path)
    replaced = False
    for idx, item in enumerate(entries):
        if item.get("run_id") == entry["run_id"]:
            entries[idx] = entry
            replaced = True
            break
    if not replaced:
        entries.append(entry)
    _write_registry(path, entries)
    oos_win = entry.get("oos_window")
    same_oos_count = sum(1 for e in entries if oos_win and e.get("oos_window") == oos_win)
    return entries, same_oos_count


def check_config_against_registry(config_path: Path, registry_path: Path) -> int:
    if not config_path.is_file():
        raise SystemExit(f"Config file not found: {config_path}")
    flat_cfg = _flatten_config(_load_toml(config_path))
    cfg_hash = _config_hash(flat_cfg)
    entries = load_registry(registry_path)
    print(f"Candidate config: {_rel_run_dir(config_path)} | hash={cfg_hash} | registry_runs={len(entries)}")
    if not entries:
        print("Registry is empty — safe to run.")
        return 0

    dupes = [e for e in entries if e.get("config_hash") == cfg_hash]
    if dupes:
        print("DUPLICATE CONFIG DETECTED — matches prior run(s):")
        for e in dupes:
            m = e.get("metrics") or {}
            print(
                f"  - {e['run_id']} | verdict={e.get('verdict')} | accepted={e.get('accepted')} | "
                f"RankIC={m.get('oos_rank_ic')} | T1_NetSharpe={m.get('tier1_net_sharpe')} | "
                f"Exec_NetSharpe={m.get('exec_oos_net_sharpe')} | failures={e.get('failure_modes')}"
            )
        return 2

    scored: list[tuple[int, dict[str, Any], dict[str, dict[str, Any]]]] = []
    for e in entries:
        prev_flat = e.get("config_flat") or {}
        if not prev_flat:
            continue
        diff = _diff_configs(prev_flat, flat_cfg)
        scored.append((len(diff), e, diff))
    scored.sort(key=lambda t: t[0])

    print("No exact duplicate found. Closest prior runs:")
    for n_diff, e, diff in scored[:3]:
        m = e.get("metrics") or {}
        diff_keys = ", ".join(list(diff.keys())[:8]) + (" ..." if len(diff) > 8 else "")
        print(
            f"  - {e['run_id']} ({n_diff} key(s) differ: {diff_keys}) | verdict={e.get('verdict')} | "
            f"RankIC={m.get('oos_rank_ic')} | ExecSharpe={m.get('exec_oos_net_sharpe')} | "
            f"Acc={m.get('oos_accuracy')} | failures={e.get('failure_modes')}"
        )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract standardized QuantAutoML run insights.")
    parser.add_argument("run_dirs", nargs="*", type=Path, help="One or more run output directories")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output markdown path (default: insights/<YYYYMmm>/<mmm><dd>_<NN>.md, e.g. insights/2026Dec/dec17_01.md)",
    )
    parser.add_argument(
        "--id",
        dest="report_id",
        type=str,
        default=None,
        help="Explicit standardized report ID override (default: auto <mmm><dd>_<NN>)",
    )
    parser.add_argument("--compare", action="store_true", help="Force multi-run comparison table mode")
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("insights") / "registry.jsonl",
        help="Experiment registry JSONL path (default: insights/registry.jsonl)",
    )
    parser.add_argument("--no-registry", action="store_true", help="Skip updating insights/registry.jsonl")
    parser.add_argument(
        "--registry-only",
        action="store_true",
        help="Update insights/registry.jsonl without overwriting Markdown report",
    )
    parser.add_argument("--parent", type=str, default=None, help="Parent run_id for lineage and config_diff")
    parser.add_argument("--hypothesis", type=str, default=None, help="1-sentence experiment hypothesis")
    parser.add_argument(
        "--verdict",
        choices=["baseline", "improved", "neutral", "regressed", "dead_end"],
        default=None,
        help="Experiment verdict tag",
    )
    parser.add_argument(
        "--check-config",
        type=Path,
        default=None,
        help="Check candidate config.toml against registry.jsonl before running (exits 2 if duplicate)",
    )
    args = parser.parse_args()

    if args.check_config is not None:
        raise SystemExit(check_config_against_registry(args.check_config, args.registry))

    if not args.run_dirs:
        parser.error("Provide at least one run directory or --check-config PATH")

    for rd in args.run_dirs:
        if not rd.is_dir():
            raise SystemExit(f"Run directory not found: {rd}")

    runs = [load_run_data(rd) for rd in args.run_dirs]
    is_compare = args.compare or len(runs) > 1
    insights_dir = args.out.parent if args.out is not None else Path("insights")
    existing_list = load_registry(args.registry)
    reserved_ids: set[str] = set()
    for idx, run_data in enumerate(runs):
        explicit = args.report_id if (len(runs) == 1 and idx == 0) else None
        rid = _resolve_report_id(
            run_data["path"],
            explicit_id=explicit,
            insights_dir=insights_dir,
            existing_entries=existing_list,
            reserved_ids=reserved_ids,
        )
        run_data["report_id"] = rid
        reserved_ids.add(rid)

    out_path: Path | None = None
    if not args.registry_only:
        if args.out is not None:
            out_path = args.out
        elif is_compare:
            slug = "_vs_".join(r["report_id"] for r in runs)
            ym = _format_yearmonth(max(_run_datetime(r["path"]) for r in runs))
            out_path = Path("insights") / ym / f"compare_{slug}.md"
        else:
            ym = _run_yearmonth(runs[0]["path"])
            out_path = Path("insights") / ym / f"{runs[0]['report_id']}.md"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        md = render_comparison_report(runs) if is_compare else render_single_report(runs[0], out_path)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote insights report: {_rel_run_dir(out_path)}")

    if not args.no_registry:
        entries_by_id = {e["run_id"]: e for e in existing_list if "run_id" in e}
        single_report_path = (
            _rel_run_dir(out_path)
            if (out_path is not None and not is_compare and len(runs) == 1)
            else None
        )
        for run_data in runs:
            entry = build_registry_entry(
                run_data,
                parent_run_id=args.parent if len(runs) == 1 else None,
                hypothesis=args.hypothesis if len(runs) == 1 else None,
                verdict=args.verdict if len(runs) == 1 else None,
                existing=entries_by_id.get(run_data["report_id"]),
                entries_by_id=entries_by_id,
                report_path=single_report_path,
            )
            updated, same_oos = upsert_registry_entry(args.registry, entry)
            entries_by_id[entry["run_id"]] = entry
            print(
                f"Updated registry: {args.registry} | run_id={entry['run_id']} ({entry['run_dir']}) | "
                f"config_hash={entry['config_hash']} | failures={entry['failure_modes']} | "
                f"oos_window_runs={same_oos}/{len(updated)}"
            )


if __name__ == "__main__":
    main()
