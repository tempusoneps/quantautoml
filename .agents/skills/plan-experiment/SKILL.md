---
name: plan-experiment
description: Use when planning the next QuantAutoML optimization run, proposing config/feature/model improvements across historical insights, or generating a validated candidate config.toml without repeating past dead ends.
---

# Plan Experiment (QuantAutoML Pre-Run Optimizer)

## Overview

Design the next **clean, falsifiable A/B optimization experiment** in Vietnamese (Tiếng Việt) by synthesizing the full experiment history in `insights/` via **progressive disclosure** — without flooding context with dozens of raw Markdown reports and without ever repeating confirmed dead ends or duplicate configs.

**Symmetry with `get-insights` & `get-lessons`:**
- `plan-experiment` (**Pre-run**): `registry.jsonl` + `LESSONS.md` + top 1–2 reports → A/B optimization proposals → validated `config.*.toml` (`--check-config`).
- `get-insights` (**Post-run report**): `runs/<dir>` → `insights/<YYYYMmm>/<mmm><dd>_<NN>.md` + `registry.jsonl` (then asks user whether to save lessons).
- `get-lessons` (**Opt-in playbook distillation**): confirmed insight report(s) → `insights/LESSONS.md` (`< 150` lines).

## When to Use

- User asks how to optimize Sharpe, Accuracy, Macro-F1, Rank IC, or ECE based on past runs/insights.
- User asks "nên chạy thử nghiệm gì tiếp theo?" / "đề xuất phương án tối ưu từ các report".
- Before creating or modifying a `config.toml` for a new `quantautoml run`.

## Hard Guardrails (NEVER Violate)

1. **Fixed trading constraints:** NEVER suggest adding, removing, or changing `eod_flat_time`, `signal_ema_span`, or `min_hold_bars`.
2. **Anti-regression:** NEVER propose a parameter change that repeats a `Dead End` in `insights/LESSONS.md` or a `dead_end` / `regressed` entry in `insights/registry.jsonl` unless a **new, explicit falsifiable mechanism** explains why the outcome should differ.
3. **Clean A/B isolation:** Each proposed run should change **one logical group of parameters** (e.g., model capacity/refit OR feature redundancy/quota OR execution thresholds) so the resulting `config_diff` stays attributable.
4. **Honest evaluation:** Prioritize `Exec next_open Net Sharpe` (and `OOS Macro-F1` / `OOS Accuracy` / `OOS ECE`) over Tier 1 `execution_price = "close"` Sharpe when ranking or deciding wins.
5. **OOS data-snooping check:** Always report the current OOS window trial count from `summarize_experiments.py`. If `>= 15` runs share the same OOS window, explicitly flag the multiple-testing risk and recommend Walk-Forward OOS validation (`backtest/walkforward.py`) or a fresh OOS period.

## Workflow

### Step 1: Summarize the Entire Registry (Tier 1 — Always First)

Run the deterministic briefing script from the repository root:

```bash
python3 .agents/skills/plan-experiment/scripts/summarize_experiments.py
# Optional filters/sorts:
python3 .agents/skills/plan-experiment/scripts/summarize_experiments.py --sort-by macro_f1 --label tb5_label
```

Inspect:
- **Leaderboard:** Best vs latest run across `Exec next_open Net Sharpe`, `OOS Rank IC`, `OOS Accuracy / Macro-F1`, and `OOS ECE`.
- **Lineage (`parent -> child`):** Empirical `config_diff -> delta KPI` and which `failure_modes` were resolved vs newly introduced.
- **Active bottlenecks & OOS window trial count.**

### Step 2: Read Distilled Lessons + Selective Reports (Tier 2 — Bounded Context)

1. Read `insights/LESSONS.md` in full (`Proven Wins`, `Dead Ends`, `Open Hypotheses`).
2. Read **at most 2** detailed reports using the `report_path` printed by `summarize_experiments.py` (e.g. `insights/<YYYYMmm>/<best_run_id>.md`, and `<latest_run_id>` if different — or one additional report directly relevant to the targeted `failure_mode`). Never read all historical `insights/**/*.md` files raw.

### Step 3: Propose 2–3 Concrete A/B Optimization Options (in Vietnamese)

Present **2–3 ranked experiment options** tailored to the user's target objective (default: jointly improving `Exec next_open Net Sharpe` and `OOS Accuracy / Macro-F1`):

For each option, specify:
- **Mã đề xuất & Run cha (`parent_run_id`):** e.g., `Phương án A (từ dec15_01)`.
- **Giả thuyết 1 câu (`hypothesis`):** Falsifiable cause-and-effect statement.
- **Thay đổi cấu hình (`config_diff`):** Exact TOML keys and `old -> new` values (single logical group; zero forbidden parameters).
- **Kỳ vọng KPI & Tiêu chí ĐẠT/TRƯỢT:** Explicit numeric targets (e.g., `Exec next_open Net Sharpe > 1.30`, `Macro-F1 > 0.28`, `OOS ECE < 0.035`).
- **Rủi ro đánh đổi (Trade-off):** What could regress based on past lineage (e.g., cutting `regime_max_features` too far collapses tail recall).

Ask the user which option they want to materialize into a config file (unless they already asked to generate one directly).

### Step 4: Materialize & Validate Candidate Config (When Confirmed)

Once the user picks an option:
1. Copy the parent's `runs/<parent>/config.toml` to a candidate config path (e.g., `config.<exp_slug>.toml`) and apply only the agreed `config_diff`.
2. Run the mandatory duplicate & similarity guard:

```bash
python3 .agents/skills/get-insights/scripts/extract_insights.py --check-config config.<exp_slug>.toml
```

- If exit code is **`2` (exact duplicate)**, stop and inform the user — never run a duplicate config.
- If exit code is **`0`**, verify the printed diff vs closest prior run matches the intended A/B isolation.

3. Provide the ready-to-run pair of commands so lineage is preserved end-to-end:

```bash
# Run pipeline
uv run quantautoml run --config config.<exp_slug>.toml --out runs/<exp_slug>

# Post-run analysis & registry update (auto-named insights/<YYYYMmm>/<mmm><dd>_<NN>.md)
python3 .agents/skills/get-insights/scripts/extract_insights.py runs/<exp_slug> \
  --parent <parent_run_id> \
  --hypothesis "<1-sentence hypothesis>"
```

## Common Mistakes

| Mistake | Fix |
| :--- | :--- |
| Reading every `insights/*.md` raw into context | Always start with `summarize_experiments.py` + `LESSONS.md`, then open at most 2 reports. |
| Changing features + models + execution all in one run | Isolate 1 logical parameter group per experiment so `config_diff -> delta KPI` stays causal. |
| Optimizing only Tier 1 `close` Sharpe | Rank and judge experiments primarily on `Exec next_open Net Sharpe` + classification metrics. |
| Forgetting `--check-config` before handing off a config | Always run `extract_insights.py --check-config <file>` to guarantee no duplicate runs. |
| Suggesting changes to `eod_flat_time`, `signal_ema_span`, or `min_hold_bars` | Treat all 3 as fixed trading constraints; never propose modifying them. |
