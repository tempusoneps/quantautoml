"""Command-line entrypoint: ``quantautoml run --config config.toml --out out/``."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from quantautoml.backtest.diagnostics import diagnose_run_dir
from quantautoml.common.exceptions import QuantAutoMLError
from quantautoml.execution.runner import run_execution_on_run_dir
from quantautoml.pipeline import run_pipeline, run_walkforward_pipeline


def _format_duration(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    if total_ms < 60_000:
        return f"{seconds:.2f}s"
    mins, rem_s = divmod(seconds, 60.0)
    if mins < 60:
        return f"{int(mins)}m {rem_s:.2f}s"
    hours, rem_m = divmod(int(mins), 60)
    return f"{hours}h {rem_m}m {rem_s:.2f}s"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quantautoml")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("run", help="run the Quant AutoML pipeline")
    prep.add_argument(
        "--config",
        type=Path,
        default=Path("config.toml"),
        help="path to TOML config (default: config.toml)",
    )
    prep.add_argument(
        "--out",
        type=Path,
        default=Path("runs/default"),
        help="output directory (default: runs/default)",
    )
    diag = sub.add_parser(
        "diagnose", help="run read-only cross-regime diagnostics on a completed run"
    )
    diag.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/default"),
        help="path to a completed run directory (default: runs/default)",
    )
    diag.add_argument(
        "--out",
        type=Path,
        default=None,
        help="optional output JSON path (default: <run-dir>/07_backtest/03_regime_diagnostics.json)",
    )
    exe = sub.add_parser(
        "execution",
        help="run independent Predict-to-Order policy selection & export on a completed run",
    )
    exe.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/default"),
        help="path to a completed run directory containing 01_data/ and 05_packaging/bundle/",
    )
    exe.add_argument(
        "--config",
        type=Path,
        default=None,
        help="optional TOML file with [execution] overrides",
    )
    exe.add_argument(
        "--out",
        type=Path,
        default=None,
        help="optional output directory (default: <run-dir>/06_execution)",
    )
    wf = sub.add_parser(
        "walkforward",
        help="run multi-window purged Walk-Forward OOS validation",
    )
    wf.add_argument(
        "--config",
        type=Path,
        default=Path("config.toml"),
        help="path to TOML config (default: config.toml)",
    )
    wf.add_argument(
        "--out",
        type=Path,
        default=Path("runs/walkforward"),
        help="output directory (default: runs/walkforward)",
    )
    wf.add_argument(
        "--n-windows",
        type=int,
        default=4,
        help="number of chronological OOS windows (>= 2, default: 4)",
    )
    wf.add_argument(
        "--min-train-ratio",
        type=float,
        default=0.5,
        help="minimum initial training prefix ratio in (0, 1) (default: 0.5)",
    )
    wf.add_argument(
        "--min-oos-bars",
        type=int,
        default=200,
        help="minimum bars per OOS window (default: 200)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    start_dt = datetime.now()
    t0 = time.perf_counter()
    if args.command == "walkforward":
        try:
            report = run_walkforward_pipeline(
                args.config,
                args.out,
                n_windows=args.n_windows,
                min_train_ratio=args.min_train_ratio,
                min_oos_bars=args.min_oos_bars,
            )
        except (QuantAutoMLError, ValidationError, OSError) as exc:
            elapsed = time.perf_counter() - t0
            end_dt = datetime.now()
            print(
                f"error: {exc} (end={end_dt.strftime('%Y-%m-%d %H:%M:%S')} duration={_format_duration(elapsed)})",
                file=sys.stderr,
            )
            return 1
        elapsed = time.perf_counter() - t0
        print(
            f"windows={report.n_windows} completed={report.n_completed} "
            f"accepted={report.n_accepted} ({report.acceptance_rate:.0%}) "
            f"mean_ic={report.mean_rank_ic:+.4f} mean_net_sharpe={report.mean_net_sharpe:.3f} "
            f"worst_mdd={report.worst_mdd*100:.2f}% duration={_format_duration(elapsed)} -> {args.out}"
        )
        return 0
    if args.command == "execution":
        try:
            res = run_execution_on_run_dir(
                args.run_dir,
                config_path=args.config,
                out_dir=args.out,
            )
        except (QuantAutoMLError, ValidationError, OSError) as exc:
            elapsed = time.perf_counter() - t0
            end_dt = datetime.now()
            print(
                f"error: {exc} (end={end_dt.strftime('%Y-%m-%d %H:%M:%S')} duration={_format_duration(elapsed)})",
                file=sys.stderr,
            )
            return 1
        art = res.selection.artifact
        oos = res.oos_summary
        val = res.selection.selected_candidate.val_metrics
        print(
            f"policy={art.policy_name} exec={art.execution_price} "
            f"val_net_sharpe={val.net_sharpe:.3f} val_net_ret={val.net_return_pct:+.2f}% | "
            f"oos_gross_sharpe={oos.gross_sharpe:.3f} oos_net_sharpe={oos.net_sharpe:.3f} "
            f"oos_net_ret={oos.net_return_pct:+.2f}% mdd={oos.max_drawdown*100:.2f}% "
            f"trades={oos.n_trades} avg_hold={oos.avg_hold_bars:.1f} -> {res.out_dir}"
        )
        return 0
    if args.command == "diagnose":
        try:
            diagnostics = diagnose_run_dir(args.run_dir, out_path=args.out)
        except (QuantAutoMLError, ValidationError, OSError) as exc:
            elapsed = time.perf_counter() - t0
            end_dt = datetime.now()
            print(
                f"error: {exc} (end={end_dt.strftime('%Y-%m-%d %H:%M:%S')} duration={_format_duration(elapsed)})",
                file=sys.stderr,
            )
            return 1
        for seg_name, diag_res in diagnostics.items():
            if diag_res.status != "ok" or diag_res.close is None:
                print(f"{seg_name}: skipped ({diag_res.reason})")
                continue
            c = diag_res.close
            o = diag_res.next_open
            open_str = (
                f"next_open_net_sharpe={o.net_sharpe:.3f}"
                if o is not None and o.status == "ok" and o.net_sharpe is not None
                else "next_open=skipped"
            )
            print(
                f"{seg_name}: rank_ic={c.rank_ic:+.4f} icir={c.icir:+.3f} "
                f"close_net_sharpe={c.net_sharpe:.3f} {open_str}"
            )
        return 0
    print(f"start={start_dt.strftime('%Y-%m-%d %H:%M:%S')} config={args.config} out={args.out}", flush=True)
    try:
        result = run_pipeline(args.config, args.out)
    except (QuantAutoMLError, ValidationError, OSError) as exc:
        elapsed = time.perf_counter() - t0
        end_dt = datetime.now()
        print(
            f"error: {exc} (end={end_dt.strftime('%Y-%m-%d %H:%M:%S')} duration={_format_duration(elapsed)})",
            file=sys.stderr,
        )
        return 1
    elapsed = time.perf_counter() - t0
    end_dt = datetime.now()
    rep = result.split.report
    print(
        f"task={result.dataset.task_type.value if result.dataset.task_type else None} "
        f"mode={rep.mode.value} rows={rep.n_rows} -> {args.out}"
    )
    print(
        f"end={end_dt.strftime('%Y-%m-%d %H:%M:%S')} duration={_format_duration(elapsed)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
