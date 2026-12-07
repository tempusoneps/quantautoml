---
name: create-notebook
description: Use when creating, scaffolding, or editing Jupyter notebooks (`.ipynb`) that walk a QuantAutoML run end to end (data, features, models, ensemble, ONNX bundle, execution, backtest) or replace `quantautoml run` step-by-step via the Python API; leverages the bundled templates and new_notebook.py.
---

# Jupyter Notebook Skill (`create-notebook`)

Build reproducible notebooks for a **full Quant AutoML pipeline** under `runs/<run_name>`, one section per phase, plus a free analytics section at the end.

Supports two modes:
- **`analysis` (default)**: reads existing artifacts from `runs/<run_name>` without recomputing (uses `assets/run-analysis-template.ipynb`).
- **`pipeline`**: replaces `uv run quantautoml run --config <config> --out runs/<run>` by running every phase step-by-step via the Python API and writing the exact same artifacts + `00_run_manifest.json` (uses `assets/run-pipeline-template.ipynb`).

---

## Golden Rules

1. **Full pipeline, one section per phase.** Cover all 7 phases: Data & Split -> Feature Funnel -> Model Tournament/Decision/Tuning -> Ensemble & Calibration -> ONNX Bundle -> Execution -> Backtest (+ Tier-2 Realworld) -> Analytics. Do not drop a phase; a skipped phase must print a clear message, not crash.
2. **Respect the chosen mode.**
   - In **`analysis`** mode: read artifacts from `runs/<run_name>/` (`01_data/segments/*.npz`, `*_report.json`, `bundle/`). Do not retrain or refit inside the notebook, except behind the explicit `RUN_PIPELINE = True` switch.
   - In **`pipeline`** mode: call the exact `quantautoml` phase APIs (`DataIngestion`, `AdaptiveTimeSeriesSplitter`, `FeatureFunnel`, `ModelTournament`, `ModelDecisionEngine`, `DeepOptunaTuner`, `BootstrapShrinkageEngine`, `TemperatureCalibrator`, `ONNXBundleExporter`, `run_execution_on_run_dir`, `OOSBacktestRunner`) and persist every report, `.npz`, `config.toml` snapshot, and `00_run_manifest.json` identically to `src/quantautoml/pipeline.py`.
3. **Phase folders get renumbered** (`06_backtest` -> `07_backtest`, `06_execution` added). In `analysis` mode, always locate them via `find_phase_dir("0*_backtest")`, never a hard-coded number.
4. **Quant metrics, per project rules.**
   - Rank IC (Spearman) and IC Sharpe via `quantautoml.metrics.ic`, never MSE or raw accuracy (RULE-02).
   - Compare Train vs Val for anything fitted on Train; never tune or choose on OOS (RULE-01).
   - Acceptance numbers are **net** of fees + slippage (RULE-09), plus Tier-2 realworld summary (`02_realworld_report.json`) when enabled.
   - Show the hard-gate checks: temperature scaling preserves rank (RULE-03), ensemble hurdle (RULE-05), ONNX `max_abs_diff < 1e-4` (RULE-06), `predictor.py` imports only numpy/onnxruntime (RULE-07).
5. **Charts.** At least one clear chart per phase section (bar, box, line, or image of the saved equity curve). Label axes, titles, and keep figures readable (`viridis`, `coolwarm`).
6. **Clean top-to-bottom execution.** No hidden state, no absolute paths; the repo root is found by walking up to `pyproject.toml`.

---

## Scaffolding Workflow

### Mode 1: Step-by-step Python API pipeline (replaces CLI)
```bash
uv run python .agents/skills/create-notebook/scripts/new_notebook.py \
  --mode pipeline \
  --title "tb5_label_dec04v1 full pipeline" \
  --run tb5_label_dec04v1 \
  --config examples/config_tb_label.toml \
  --out notebooks/tb5_label_dec04v1.ipynb
```

### Mode 2: Read-only artifact analysis (existing run)
```bash
uv run python .agents/skills/create-notebook/scripts/new_notebook.py \
  --mode analysis \
  --title "tb5_label full pipeline" \
  --run tb5_label \
  --config examples/config_tb_label.toml \
  --out notebooks/tb5_label.ipynb
```

- `--run` fills `RUN_NAME` (warns in `analysis` mode if `runs/<run>` does not exist).
- `--config` fills `CONFIG_FILE` (warns in `pipeline` mode if the config path does not exist).
- Default output: `notebooks/<slug>.ipynb`. Use `--force` to overwrite.

Cell edits after scaffolding: put custom work in the final `## 11. Analytics` section, or add new sections that keep the `## N. Phase ...` naming.

## Dependencies

`matplotlib` and `ipykernel` are declared in `[dependency-groups] dev` of `pyproject.toml`. If a cell fails to import in a minimal environment, sync dev dependencies (`uv sync --dev`) rather than editing cells to avoid them.

## Reference Map

- `assets/run-pipeline-template.ipynb`: step-by-step Python API pipeline template (`--mode pipeline`).
- `assets/run-analysis-template.ipynb`: read-only artifact analysis template (`--mode analysis`).
- `references/analytics-patterns.md`: per-phase artifact map and chart patterns.
- `references/notebook-structure.md`: `.ipynb` JSON conventions.
- `references/quality-checklist.md`: delivery checklist.
