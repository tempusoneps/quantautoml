---
trigger: always_on
description: Never run quantautoml run (via .venv/bin/quantautoml run or uv run quantautoml run) automatically.
---

## No Autonomous Pipeline Runs

- **NEVER** execute `.venv/bin/quantautoml run`, `uv run quantautoml run`, `quantautoml run`, or `python -m quantautoml run` on your own — even if the user asks to execute a plan or optimize the system.
- Instead, prepare and validate the candidate `config.toml` (e.g., via `extract_insights.py --check-config` and schema validation), then provide the exact command for the user to run manually.
