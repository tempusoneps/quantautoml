---
name: get-lessons
description: Use when the user confirms saving lessons after get-insights or explicitly asks to distill, curate, or update insights/LESSONS.md from one or more QuantAutoML insight reports or runs.
---

# Get Lessons (QuantAutoML Playbook Curator)

## Overview

Distill verified empirical findings from completed QuantAutoML insight reports (`insights/<YYYYMmm>/<id>.md`) and `insights/registry.jsonl` into the concise, long-term playbook **`insights/LESSONS.md`** (in Vietnamese / Tiếng Việt).

**Separation from `get-insights`:**
- `get-insights` generates the per-run report (`insights/<YYYYMmm>/<id>.md`) and updates `insights/registry.jsonl`, then **asks** the user whether to save lessons.
- `get-lessons` runs **only when the user explicitly requests or confirms saving lessons**. Never run it unprompted inside `get-insights`.

## When to Use

- User confirms *"có, lưu lesson đi"* / *"lưu bài học từ run này"* after `get-insights`.
- User explicitly asks to extract, summarize, prune, or update `insights/LESSONS.md` from one or more reports in `insights/`.
- User wants to record a confirmed Proven Win, a Dead End, or re-prioritize Open Hypotheses in `insights/LESSONS.md`.

## Hard Guardrails (NEVER Violate)

1. **Evidence-backed only:** Every entry in `insights/LESSONS.md` MUST cite exact `run_id`(s) (e.g., `dec23_03`, `dec24_01 → dec26_01`), concrete `config_diff` or mechanism, and measured numeric KPI deltas (prioritizing `Exec next_open Net Sharpe`, Tier 2 metrics, `OOS Rank IC` / `ICIR`, and `OOS ECE` / `LogLoss` / `Macro-F1`).
2. **AutoML-First (`RULE-8`):** Distill **generalizable mechanisms** (scale-invariant rules, causal debiasing, drift/variance hygiene, friction control) — never record dataset-specific hand-tuning hacks as Proven Wins.
3. **Fixed trading constraints:** NEVER record recommendations that add, remove, or modify `eod_flat_time`, `signal_ema_span`, or `min_hold_bars`.
4. **Conciseness budget (`< 150` lines):** Keep `insights/LESSONS.md` strictly under **150 lines**. If adding a new entry pushes it over 150 lines, merge superseded entries or tighten prose without losing exact `run_id` citations and key numbers.
5. **No raw giant JSONs:** Read only the generated Markdown report(s) (`insights/<YYYYMmm>/<id>.md`), `insights/LESSONS.md`, and `insights/registry.jsonl` (or `summarize_experiments.py`).

## Workflow

### Step 1: Read Current Memory & Target Report(s)

1. Read `insights/LESSONS.md` in full to see existing IDs (`[L-xx]`, `[D-xx]`, `[H-xx]`), current line count, and Section 4 (OOS Snooping Guard).
2. Read the target insight report(s) `insights/<YYYYMmm>/<report_id>.md` (especially Section 1, 2, 4, 7, and 8).
3. Check the corresponding entry in `insights/registry.jsonl` (verdict, `parent_run_id`, `config_diff`, `oos_window`, total runs per OOS window).

### Step 2: Classify & Draft the Lesson(s)

Decide which section(s) of `insights/LESSONS.md` should be updated:
- **`## 1. Đã Chứng Minh Hiệu Quả (Proven Wins)` (`[L-xx]`):** Reusable improvement confirmed on OOS (`next_open` / Tier 2 / Classification / ECE) with clear cause-and-effect and noted trade-offs.
- **`## 2. Ngõ Cụt & Vết Xe Đổ (Dead Ends)` (`[D-xx]`):** Confirmed regression, fragility across windows, or structural failure mode to never repeat without a new falsifiable hypothesis.
- **`## 3. Giả Thuyết Đang Mở (Open Hypotheses Backlog)` (`[H-xx]`):** Mark tested hypotheses as resolved/removed or add/re-rank the next high-value falsifiable hypothesis.
- **`## 4. Nhắc Nhở Kiểm Soát Đa Kiểm Định (OOS Snooping Guard)`:** Update total recorded runs and per-`oos_window` trial counts from `insights/registry.jsonl`; warn explicitly if any window reaches `>= 15` runs.

### Step 3: Update `insights/LESSONS.md` (and Sync Verdict if Needed)

1. Apply surgical edits to `insights/LESSONS.md`, preserving its exact 4-section Vietnamese structure and verifying total line count `< 150`.
2. If the run's `--verdict` in `insights/registry.jsonl` was still missing or changed after lesson distillation, sync it with:
   ```bash
   .venv/bin/python .agents/skills/get-insights/scripts/extract_insights.py runs/<run_dir> \
     --registry-only --verdict <baseline|improved|neutral|regressed|dead_end>
   ```

### Step 4: Reply to the User

Link `[LESSONS.md](file:///.../insights/LESSONS.md)` and report in 2–4 concise Vietnamese bullets:
- Which lesson ID(s) (`[L-xx]` / `[D-xx]` / `[H-xx]`) were added, updated, or merged.
- Current `LESSONS.md` line count (`< 150`) and updated OOS window trial count (flagging snooping risk if `>= 15`).

## Common Mistakes

| Mistake | Fix |
| :--- | :--- |
| Running `get-lessons` automatically inside `get-insights` | Only update `LESSONS.md` after the user confirms or explicitly invokes `get-lessons`. |
| Letting `insights/LESSONS.md` bloat past 150 lines | Compact or merge superseded entries whenever approaching 150 lines. |
| Logging vague takeaways without numbers or `run_id` | Always cite exact `run_id`, `config_diff`, and before/after KPIs. |
| Recording `close`-only Tier 1 Sharpe as a Proven Win | Ground wins on `Exec next_open Net Sharpe`, Tier 2, and OOS Classification/ECE. |
| Recommending edits to `eod_flat_time`, `signal_ema_span`, or `min_hold_bars` | Never include those 3 fixed constraints in lessons or hypotheses. |
