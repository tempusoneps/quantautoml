---
trigger: always_on
description: Consult insights/registry.jsonl and insights/LESSONS.md before proposing config/model/feature experiments, and log completed runs back to both.
---

## Experiment Memory & Anti-Regression Protocol

Before proposing a new pipeline run, config change, or feature/model optimization:
- Read `insights/LESSONS.md` (especially **Dead Ends** and **Open Hypotheses**) and check `insights/registry.jsonl` so you never repeat a previously failed configuration without a new falsifiable hypothesis.
- Run `python3 .agents/skills/get-insights/scripts/extract_insights.py --check-config <config.toml>` to verify the candidate config is not an exact duplicate (`exit 2`) and inspect the closest prior runs and their `failure_modes`.
- Prefer clean A/B isolation (change one logical group of parameters per run) and record a clear `parent_run_id` and 1-sentence `hypothesis`.

After analyzing any completed run in `runs/<run_name>`:
- Run `extract_insights.py` (via the `get-insights` skill) with `--parent`, `--hypothesis`, and `--verdict` so `insights/registry.jsonl` stays current with exact `config_diff`, `config_hash`, and `failure_modes`.
- Distill any reusable win, confirmed dead end, or updated hypothesis priority into `insights/LESSONS.md` (keep it concise, `< 150` lines), and note the OOS window trial count to guard against OOS data snooping.
