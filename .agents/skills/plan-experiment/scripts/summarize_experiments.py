#!/usr/bin/env python3
"""Summarize insights/registry.jsonl into a compact optimization briefing.

Usage:
    python3 .agents/skills/plan-experiment/scripts/summarize_experiments.py
    python3 .agents/skills/plan-experiment/scripts/summarize_experiments.py --sort-by macro_f1
    python3 .agents/skills/plan-experiment/scripts/summarize_experiments.py --label tb5_label --top 10
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

_SNOOPING_WARN_THRESHOLD = 15

_SORT_KEYS: dict[str, tuple[str, ...]] = {
    "exec_sharpe": ("exec_oos_net_sharpe", "tier1_net_sharpe"),
    "tier1_sharpe": ("tier1_net_sharpe", "exec_oos_net_sharpe"),
    "rank_ic": ("oos_rank_ic",),
    "icir": ("oos_icir",),
    "macro_f1": ("oos_macro_f1", "oos_accuracy"),
    "accuracy": ("oos_accuracy", "oos_macro_f1"),
}


def _load_registry(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _num(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    return None


def _fmt(val: Any, spec: str = ".3f", pct: bool = False) -> str:
    n = _num(val)
    if n is None:
        return "—"
    if pct:
        return f"{n * 100.0:.2f}%"
    return f"{n:{spec}}"


def _delta(old: Any, new: Any, spec: str = "+.3f", pct: bool = False) -> str:
    a, b = _num(old), _num(new)
    if a is None or b is None:
        return "—"
    d = b - a
    if pct:
        return f"{d * 100.0:+.2f}pp"
    return f"{d:{spec}}"


def _score_entry(entry: dict[str, Any], sort_by: str) -> float:
    metrics = entry.get("metrics") or {}
    for key in _SORT_KEYS[sort_by]:
        val = _num(metrics.get(key))
        if val is not None:
            return val
    return float("-inf")


def render_summary(
    entries: list[dict[str, Any]],
    *,
    sort_by: str = "exec_sharpe",
    top_n: int = 15,
    label_filter: str | None = None,
) -> str:
    if label_filter:
        entries = [e for e in entries if e.get("label") == label_filter]

    if not entries:
        return (
            "# Experiment Summary\n\n"
            "> Không tìm thấy bản ghi nào trong registry"
            + (f" cho nhãn `{label_filter}`" if label_filter else "")
            + ".\n"
        )

    by_id = {str(e.get("run_id")): e for e in entries if e.get("run_id")}
    ranked = sorted(entries, key=lambda e: _score_entry(e, sort_by), reverse=True)
    best = ranked[0]
    latest = entries[-1]

    verdict_counts = Counter(str(e.get("verdict") or "unset") for e in entries)
    oos_counts = Counter(str(e.get("oos_window") or "unknown") for e in entries)
    labels = sorted({str(e.get("label") or "unknown") for e in entries})

    lines: list[str] = [
        "# Experiment Registry Briefing",
        "",
        f"- **Tổng số runs:** `{len(entries)}` | **Nhãn:** `{', '.join(labels)}` | "
        f"**Sắp xếp theo:** `{sort_by}`",
        f"- **Verdicts:** "
        + ", ".join(f"`{k}={v}`" for k, v in sorted(verdict_counts.items())),
        f"- **Best run:** `{best.get('run_id')}` (`{best.get('report_path') or 'insights/' + str(best.get('run_id')) + '.md'}`) | "
        f"**Latest run:** `{latest.get('run_id')}` (`{latest.get('report_path') or 'insights/' + str(latest.get('run_id')) + '.md'}`)",
    ]

    for win, cnt in oos_counts.most_common():
        warn = " ⚠️ CẢNH BÁO OOS SNOOPING (>= 15 runs)" if cnt >= _SNOOPING_WARN_THRESHOLD else ""
        lines.append(f"- **OOS window `{win}`:** `{cnt}` run(s){warn}")

    # Section 1: Leaderboard
    lines += [
        "",
        f"## 1. Leaderboard (Top {min(top_n, len(ranked))})",
        "",
        "| Run ID | Parent | Verdict | Gates | Rank IC | ICIR | T1 NetSh | Exec Val→OOS Sh | T2 Sh / PF | Acc / Macro-F1 / AUC | OOS ECE | Feat | Active Failures |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for e in ranked[:top_n]:
        m = e.get("metrics") or {}
        mod = e.get("models") or {}
        gate = "✅" if e.get("accepted") else ("❌" if e.get("accepted") is False else "—")
        exec_sh = f"{_fmt(m.get('exec_val_net_sharpe'), '.2f')}→{_fmt(m.get('exec_oos_net_sharpe'), '.2f')}"
        t2 = f"{_fmt(m.get('tier2_sharpe'), '.2f')}/{_fmt(m.get('tier2_profit_factor'), '.2f')}"
        cls_s = (
            f"{_fmt(m.get('oos_accuracy'), pct=True)}/"
            f"{_fmt(m.get('oos_macro_f1'), '.3f')}/"
            f"{_fmt(m.get('oos_roc_auc'), '.3f')}"
        )
        fails = ", ".join(e.get("failure_modes") or []) or "none"
        lines.append(
            f"| `{e.get('run_id')}` | `{e.get('parent_run_id') or '—'}` | `{e.get('verdict') or '—'}` | "
            f"{gate} | {_fmt(m.get('oos_rank_ic'), '.4f')} | {_fmt(m.get('oos_icir'), '.3f')} | "
            f"{_fmt(m.get('tier1_net_sharpe'), '.2f')} | {exec_sh} | {t2} | {cls_s} | "
            f"{_fmt(m.get('oos_ece'), '.4f')} | {mod.get('n_selected_features') or '—'} | `{fails}` |"
        )

    # Section 2: Lineage & Empirical Parameter Effects
    transitions = [e for e in entries if e.get("parent_run_id") and str(e["parent_run_id"]) in by_id]
    lines += ["", "## 2. Quan Hệ Nhân Quả Đã Thử (`parent -> child`)", ""]
    if not transitions:
        lines.append("_Chưa có cặp `parent_run_id -> run_id` nào trong registry._")
    else:
        for child in transitions:
            parent = by_id[str(child["parent_run_id"])]
            pm = parent.get("metrics") or {}
            cm = child.get("metrics") or {}
            diff = child.get("config_diff") or {}
            diff_str = (
                "; ".join(f"`{k}: {v.get('from')} -> {v.get('to')}`" for k, v in diff.items())
                if diff
                else "`(no diff recorded)`"
            )
            p_fail = set(parent.get("failure_modes") or [])
            c_fail = set(child.get("failure_modes") or [])
            resolved = sorted(p_fail - c_fail)
            added = sorted(c_fail - p_fail)

            lines.append(
                f"- **`{parent['run_id']}` → `{child['run_id']}`** (`verdict={child.get('verdict') or '—'}`):"
            )
            if child.get("hypothesis"):
                lines.append(f"  - *Giả thuyết:* {child['hypothesis']}")
            lines.append(f"  - *Config diff:* {diff_str}")
            lines.append(
                "  - *Delta KPI:* "
                f"`RankIC {_delta(pm.get('oos_rank_ic'), cm.get('oos_rank_ic'), '+.4f')}`, "
                f"`ICIR {_delta(pm.get('oos_icir'), cm.get('oos_icir'), '+.3f')}`, "
                f"`T1_Sharpe {_delta(pm.get('tier1_net_sharpe'), cm.get('tier1_net_sharpe'), '+.2f')}`, "
                f"`Exec_Sharpe {_delta(pm.get('exec_oos_net_sharpe'), cm.get('exec_oos_net_sharpe'), '+.2f')}`, "
                f"`Acc {_delta(pm.get('oos_accuracy'), cm.get('oos_accuracy'), pct=True)}`, "
                f"`MacroF1 {_delta(pm.get('oos_macro_f1'), cm.get('oos_macro_f1'), '+.3f')}`, "
                f"`ROC_AUC {_delta(pm.get('oos_roc_auc'), cm.get('oos_roc_auc'), '+.3f')}`, "
                f"`ECE {_delta(pm.get('oos_ece'), cm.get('oos_ece'), '+.4f')}`"
            )
            if resolved or added:
                lines.append(
                    f"  - *Failure modes:* resolved=`{resolved or []}` | newly_added=`{added or []}`"
                )

    # Section 3: Active Bottlenecks & Guardrails
    fail_counts = Counter(fm for e in entries for fm in (e.get("failure_modes") or []))
    best_fails = best.get("failure_modes") or []
    dead_runs = [e for e in entries if e.get("verdict") in {"dead_end", "regressed"}]

    lines += ["", "## 3. Điểm Nghẽn Tồn Đọng & Guardrails", ""]
    lines.append(
        f"- **Điểm nghẽn hiện tại trên Best run (`{best.get('run_id')}`):** "
        + (", ".join(f"`{f}`" for f in best_fails) if best_fails else "`không có`")
    )
    if fail_counts:
        lines.append(
            "- **Tần suất failure modes toàn bộ lịch sử:** "
            + ", ".join(f"`{k} ({v})`" for k, v in fail_counts.most_common())
        )
    if dead_runs:
        lines.append("- **Các nhánh `regressed` / `dead_end` (tránh lặp lại):**")
        for dr in dead_runs:
            lines.append(
                f"  - `{dr.get('run_id')}` (`{dr.get('verdict')}`): {dr.get('hypothesis') or '—'} | "
                f"diff=`{list((dr.get('config_diff') or {}).keys())}`"
            )

    lines += [
        "",
        "## 4. Tệp Chi Tiết Cần Đọc Tiếp (Progressive Disclosure)",
        "",
        f"- Luôn đọc: `insights/LESSONS.md`",
        f"- Mở sâu (tối đa 2 file): `{best.get('report_path') or 'insights/' + str(best.get('run_id')) + '.md'}`"
        + (
            f", `{latest.get('report_path') or 'insights/' + str(latest.get('run_id')) + '.md'}`"
            if latest.get("run_id") != best.get("run_id")
            else ""
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize insights/registry.jsonl for next-experiment optimization planning."
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("insights") / "registry.jsonl",
        help="Path to registry.jsonl (default: insights/registry.jsonl)",
    )
    parser.add_argument(
        "--sort-by",
        choices=list(_SORT_KEYS.keys()),
        default="exec_sharpe",
        help="Primary ranking metric (default: exec_sharpe)",
    )
    parser.add_argument("--top", type=int, default=15, help="Max leaderboard rows (default: 15)")
    parser.add_argument("--label", type=str, default=None, help="Filter runs by target label column")
    args = parser.parse_args()

    entries = _load_registry(args.registry)
    print(render_summary(entries, sort_by=args.sort_by, top_n=args.top, label_filter=args.label))


if __name__ == "__main__":
    main()
