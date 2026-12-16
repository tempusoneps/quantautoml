---
trigger: always_on
description: Always update the corresponding documentation, specs, and generated markdown files whenever code changes affect behavior, configs, interfaces, outputs, or repository structure.
---

## Keep Documentation in Sync with Code Changes

Whenever you modify code, **update the affected documentation in the same task before finishing**. Do not leave docs, specs, or generated files (`README.md`, `AGENTS.md`, `GEMINI.md`, `CLAUDE.md`) out of sync with the codebase.

Skip doc updates only for pure internal refactors that do not change behavior, formulas, configs, CLI/APIs, output artifacts, or file structure.

### Change-to-Documentation Mapping

| Code Change Area | Files / Packages | Documentation to Update |
| :--- | :--- | :--- |
| **Phase 01: Data Ingestion & Split** | `src/quantautoml/data/`, `src/quantautoml/stages/data.py` | `docs/specs/01-ingestion-split.md`; `docs/diagrams/01-data-ingestion-split.{html,svg}` (if stage flow changes) |
| **Phase 02: Feature Funnel & Filters** | `src/quantautoml/features/`, `src/quantautoml/stages/features.py` | `docs/specs/02-feature-selection.md`, `docs/FEATURES.md`; `docs/diagrams/02-feature-selection.{html,svg}` (if filter stages/flow change) |
| **Phase 03a: Model Selection & CV** | `src/quantautoml/models/{candidates,factorized,validation,tournament,decision_engine}.py`, `src/quantautoml/stages/{models,candidates}.py` | `docs/specs/03a-model-selection.md`; `docs/diagrams/03a-model-selection.{html,svg}` (if selection flow changes) |
| **Phase 03b: Tuning & Refit** | `src/quantautoml/models/tuner.py`, tuning/refit logic in `src/quantautoml/stages/models.py` | `docs/specs/03b-tuning.md`; `docs/diagrams/03b-model-tuning.{html,svg}` (if tuning/refit flow changes) |
| **Phase 04: Ensemble & Calibration** | `src/quantautoml/ensemble/`, `src/quantautoml/stages/ensemble.py`, `src/quantautoml/metrics/calibration.py` | `docs/specs/04-ensemble-calibration.md` |
| **Phase 05: ONNX Packaging** | `src/quantautoml/packaging/`, `src/quantautoml/stages/packaging.py` | `docs/specs/05-packaging.md`; `docs/OUTPUTS.md` (if `bundle/` contents change) |
| **Phase 06: Predict-to-Order Execution** | `src/quantautoml/execution/`, `src/quantautoml/stages/execution.py` | `docs/specs/06-execution.md`; `docs/diagrams/predict-to-order.{html,svg}` (if execution flow changes); `docs/OUTPUTS.md` (if `06_execution/` artifacts change) |
| **Phase 07: Backtest & OOS Evaluation** | `src/quantautoml/backtest/`, `src/quantautoml/metrics/classification.py`, `src/quantautoml/stages/backtest.py` | `docs/specs/07-backtest.md`; `docs/OUTPUTS.md` (if `07_backtest/` or Tier 1/2 reports change) |
| **Shared Metrics** | `src/quantautoml/metrics/{ic,fdr,calibration,classification}.py` | Relevant phase spec (`docs/specs/*.md`) and `docs/STRUCTURE.md` (if exported symbols/files change) |
| **Config Schema & Defaults** | `src/quantautoml/common/config.py`, `scripts/generate_config.py`, `config.toml.example` | `docs/CONFIGURATION.md`, `config.toml.example`, `scripts/generate_config.py`, and the relevant phase spec (`docs/specs/*.md`) |
| **CLI, Entry-Points & Setup** | `src/quantautoml/cli.py`, `src/quantautoml/__main__.py`, `pyproject.toml` | `docs/QUICKSTART.md`, `docs/OVERVIEW.md` (if main usage/commands change) |
| **Pipeline Orchestration & Artifacts** | `src/quantautoml/pipeline.py`, `src/quantautoml/artifacts.py`, `src/quantautoml/stages/context.py` | `docs/ARCHITECTURE.md`, `docs/EXTENDING.md`, `docs/OUTPUTS.md`; `docs/diagrams/architecture.{html,svg}` (if inter-stage flow changes) |
| **File / Module / Package Structure** | Adding, removing, renaming, or moving modules/scripts | `docs/STRUCTURE.md` (directory tree & responsibility matrix) |
| **Rules & Agent Guidelines** | `.agents/rules/*.md`, `docs/.ai/{RULES,AI_AGENT_GUIDELINE,GIT_CONVENTIONS}.md` | Keep `.agents/rules/` and `docs/.ai/RULES.md` aligned for core rules |

### Regenerate Derived Markdown Files (Mandatory)

Never edit generated files directly. After editing their source docs, always run:

- **`bash scripts/generate_readme.sh`** → regenerates `README.md` whenever any of `docs/{OVERVIEW,QUICKSTART,CONFIGURATION,OUTPUTS,FEATURES,ARCHITECTURE,STRUCTURE}.md` changes.
- **`bash scripts/generate_agents_markdown.sh`** → regenerates `AGENTS.md`, `GEMINI.md`, and `CLAUDE.md` whenever any of `docs/.ai/{AI_AGENT_GUIDELINE,RULES,GIT_CONVENTIONS}.md` or `docs/STRUCTURE.md` changes.
