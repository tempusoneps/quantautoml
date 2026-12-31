---
trigger: always_on
description: Consult insights/registry.jsonl and insights/LESSONS.md before proposing config/model/feature experiments; log reports via get-insights and only update LESSONS.md via get-lessons after user confirmation.
---

## Experiment Memory & Anti-Regression Protocol

Before proposing a new pipeline run, config change, or feature/model optimization:
- Read `insights/LESSONS.md` (especially **Dead Ends** and **Open Hypotheses**) and check `insights/registry.jsonl` so you never repeat a previously failed configuration without a new falsifiable hypothesis.
- Run `.venv/bin/python .agents/skills/get-insights/scripts/extract_insights.py --check-config <config.toml>` to verify the candidate config is not an exact duplicate (`exit 2`) and inspect the closest prior runs and their `failure_modes`.
- Prefer clean A/B isolation (change one logical group of parameters per run) and record a clear `parent_run_id` and 1-sentence `hypothesis`.

After analyzing any completed run in `runs/<run_name>`:
- Run `extract_insights.py` (via the **`get-insights`** skill) with `--parent`, `--hypothesis`, and `--verdict` so `insights/registry.jsonl` stays current with exact `config_diff`, `config_hash`, and `failure_modes`, and write Section 8 of the report.
- **NEVER** automatically modify `insights/LESSONS.md` during `get-insights`. Always **ask the user** whether they want to save/distill lessons from the run.
- Only when the user confirms (or explicitly asks), invoke the **`get-lessons`** skill to distill reusable wins, dead ends, hypothesis updates, and OOS window snooping counts into `insights/LESSONS.md` (`< 150` lines).
