---
trigger: always_on
description: Always update the corresponding documentation, specs, diagrams (HTML/SVG), and generated markdown files whenever code changes affect behavior, configs, interfaces, outputs, or repository structure.
---

## Keep Documentation & Diagrams in Sync with Code Changes

Whenever you modify code, **update ALL affected documentation AND diagrams (`docs/diagrams/*.{svg,html}`) in the same task before finishing**. Do not leave docs, specs, diagrams, or generated files (`README.md`, `AGENTS.md`, `GEMINI.md`, `CLAUDE.md`) out of sync with the codebase.

Skip doc/diagram updates only for pure internal refactors that do not change behavior, formulas, configs, CLI/APIs, output artifacts, or file structure.

### Change-to-Documentation & Diagram Mapping

| Code Change Area | Files / Packages | Documentation & Diagrams to Update |
| :--- | :--- | :--- |
| **Phase 01: Data Ingestion & Split** | `src/quantautoml/data/`, `src/quantautoml/stages/data.py` | `docs/specs/01-ingestion-split.md`; **`docs/diagrams/01-data-ingestion-split.svg`** |
| **Phase 02: Feature Funnel & Filters** | `src/quantautoml/features/`, `src/quantautoml/stages/features.py` | `docs/specs/02-feature-selection.md`, `docs/FEATURES.md`; **`docs/diagrams/02-feature-selection.svg`** |
| **Phase 03a: Model Selection & CV** | `src/quantautoml/models/{candidates,factorized,validation,tournament,decision_engine}.py`, `src/quantautoml/stages/{models,candidates}.py` | `docs/specs/03a-model-selection.md`; **`docs/diagrams/03a-model-selection.svg`** |
| **Phase 03b: Tuning & Refit** | `src/quantautoml/models/tuner.py`, tuning/refit logic in `src/quantautoml/stages/models.py` | `docs/specs/03b-tuning.md`; **`docs/diagrams/03b-model-tuning.svg`** |
| **Phase 04: Ensemble & Calibration** | `src/quantautoml/ensemble/`, `src/quantautoml/stages/ensemble.py`, `src/quantautoml/metrics/calibration.py` | `docs/specs/04-ensemble-calibration.md`; **`docs/diagrams/04-ensemble-calibration.svg`** |
| **Phase 05: ONNX Packaging** | `src/quantautoml/packaging/`, `src/quantautoml/stages/packaging.py` | `docs/specs/05-packaging.md`, `docs/OUTPUTS.md`; **`docs/diagrams/05-packaging.svg`** |
| **Phase 06: Predict-to-Order Execution** | `src/quantautoml/execution/`, `src/quantautoml/stages/execution.py` | `docs/specs/06-execution.md`, `docs/OUTPUTS.md`; **`docs/diagrams/06-execution.svg`**, **`docs/diagrams/predict-to-order.{html,svg}`** |
| **Phase 07: Backtest & OOS Evaluation** | `src/quantautoml/backtest/`, `src/quantautoml/metrics/classification.py`, `src/quantautoml/stages/backtest.py` | `docs/specs/07-backtest.md`, `docs/OUTPUTS.md`; **`docs/diagrams/07-backtest.svg`** |
| **Shared Metrics** | `src/quantautoml/metrics/{ic,fdr,calibration,classification}.py` | Relevant phase spec (`docs/specs/*.md`) and `docs/STRUCTURE.md` (if exported symbols/files change) |
| **Config Schema & Defaults** | `src/quantautoml/common/config.py`, `scripts/generate_config.py`, `config.default.toml` | `docs/CONFIGURATION.md`, `config.default.toml`, `scripts/generate_config.py`, relevant phase spec & diagram |
| **CLI, Entry-Points & Setup** | `src/quantautoml/cli.py`, `src/quantautoml/__main__.py`, `pyproject.toml` | `docs/QUICKSTART.md`, `docs/OVERVIEW.md` (if main usage/commands change) |
| **Pipeline Orchestration & Artifacts** | `src/quantautoml/pipeline.py`, `src/quantautoml/artifacts.py`, `src/quantautoml/stages/context.py` | `docs/ARCHITECTURE.md`, `docs/EXTENDING.md`, `docs/OUTPUTS.md`; **`docs/diagrams/architecture.{html,svg}`** |
| **File / Module / Package Structure** | Adding, removing, renaming, or moving modules/scripts | `docs/STRUCTURE.md` (directory tree & responsibility matrix) |
| **Rules & Agent Guidelines** | `.agents/rules/*.md`, `docs/.ai/{RULES,AI_AGENT_GUIDELINE,GIT_CONVENTIONS}.md` | Keep `.agents/rules/` and `docs/.ai/RULES.md` aligned for core rules |

### Mandatory Checklist Before Finishing Any Code Change

1. **Update affected diagrams (`docs/diagrams/*.{svg,html}`)** whenever stages, gates, branching, inputs/outputs, or key defaults shown in a diagram change (preserve the editorial SVG design tokens and verify XML well-formedness).
2. **Regenerate derived Markdown files** (never edit generated files directly):
   - **`bash scripts/generate_readme.sh`** → regenerates `README.md` whenever any of `docs/{OVERVIEW,QUICKSTART,CONFIGURATION,OUTPUTS,FEATURES,ARCHITECTURE,STRUCTURE}.md` changes.
   - **`bash scripts/generate_agents_markdown.sh`** → regenerates `AGENTS.md`, `GEMINI.md`, and `CLAUDE.md` whenever any of `docs/.ai/{AI_AGENT_GUIDELINE,RULES,GIT_CONVENTIONS}.md` or `docs/STRUCTURE.md` changes.
3. **Refresh the knowledge graph** with `graphify update .`.
