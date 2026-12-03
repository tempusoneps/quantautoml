---
name: create-notebook
description: Use when creating, scaffolding, or editing Jupyter notebooks (`.ipynb`) that walk a QuantAutoML run end to end (data, features, models, ensemble, ONNX bundle, execution, backtest) or explore its artifacts under runs/<run_name>; leverages the bundled full-pipeline template and new_notebook.py.
---

# Jupyter Notebook Skill (`create-notebook`)

Build reproducible notebooks that walk the **full Quant AutoML pipeline** for one run directory (`runs/<run_name>`), one section per phase, plus a free analytics section at the end.

---

## Golden Rules

1. **Full pipeline, one section per phase.** Inherit `assets/run-analysis-template.ipynb`: Data & Split -> Feature Funnel -> Model Tournament/Decision/Tuning -> Ensemble & Calibration -> ONNX Bundle -> Execution -> Backtest -> Analytics. Do not drop a phase; a skipped phase must print "no X phase in this run", not crash.
2. **Read artifacts, never recompute the pipeline.** Load from `runs/<run_name>/` (`01_data/segments/*.npz`, `*_report.json`, `bundle/`). Do not retrain or refit inside the notebook, except behind the explicit `RUN_PIPELINE = True` switch (it shells out to `quantautoml run`).
3. **Phase folders get renumbered** (`06_backtest` -> `07_backtest`, `06_execution` added). Always locate them via `find_phase_dir("0*_backtest")`, never a hard-coded number.
4. **Quant metrics, per project rules.**
   - Rank IC (Spearman) and IC Sharpe via `quantautoml.metrics.ic`, never MSE or raw accuracy (RULE-02).
   - Compare Train vs Val for anything fitted on Train; never tune or choose on OOS (RULE-01).
   - Acceptance numbers are **net** of fees + slippage (RULE-09).
   - Show the hard-gate checks: temperature scaling preserves rank (RULE-03), ensemble hurdle (RULE-05), ONNX `max_abs_diff < 1e-4` (RULE-06), `predictor.py` imports only numpy/onnxruntime (RULE-07).
5. **Charts.** At least one clear chart per phase section (bar, box, line, or image of the saved equity curve). Label axes, titles, and keep figures readable (`viridis`, `coolwarm`).
6. **Clean top-to-bottom execution.** No hidden state, no absolute paths; the repo root is found by walking up to `pyproject.toml`.

---

## Scaffolding Workflow

```bash
uv run python .agents/skills/create-notebook/scripts/new_notebook.py \
  --title "tb5_label full pipeline" \
  --run tb5_label \
  --out notebooks/tb5_label.ipynb
```

- `--run` fills `RUN_NAME` and checks that `runs/<run>` exists (warns if not).
- Default output: `notebooks/<slug>.ipynb`. Use `--force` to overwrite.

Cell edits after scaffolding: put custom work in the final `## 11. Analytics` section, or add new sections that keep the `## N. Phase ...` naming.

## Dependencies

The notebook needs `matplotlib`, `pandas` and a Jupyter kernel. These are **not** declared in `pyproject.toml`; if a cell fails to import, install them in the dev environment (for example `uv add --dev matplotlib ipykernel`) rather than editing cells to avoid them.

## Reference Map

- `assets/run-analysis-template.ipynb`: full-pipeline template.
- `references/analytics-patterns.md`: per-phase artifact map and chart patterns.
- `references/notebook-structure.md`: `.ipynb` JSON conventions.
- `references/quality-checklist.md`: delivery checklist.
