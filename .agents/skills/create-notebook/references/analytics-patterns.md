# Per-Phase Artifact Map & Patterns

Run layout (`pipeline.py` docstring is the source of truth; folder numbers may change, so locate with `find_phase_dir`):

| Phase | Artifacts (under `runs/<run>/`) | What to show | Rule checked |
| :--- | :--- | :--- | :--- |
| 01 data | `01_data/02_task.json`, `03_split_report.json`, `segments/*.npz` (`X`, `y`, `timestamps`, `index`) | split table, label counts and % per segment (100% stacked bar) | RULE-01 |
| 02 features | `02_features/01_funnel_report.json` (list of `{stage, n_in, n_out}`), `02_selected_features.json` | survivors per stage; Rank IC Train vs Val; rolling IC | RULE-02, 08 |
| 03 models | `01_tournament_report.json` (`rankings`, `best_per_model`), `02_decision_report.json`, `03_tuning_report.json` | top trials by `ic_sharpe`; box plot per model; decision and rationale; pruned trials | RULE-02 |
| 04 ensemble | `01_ensemble_report.json`, `02_calibration_report.json` | hurdle numbers and weights; ECE before/after, `rank_ic_preserved` | RULE-03, 04, 05 |
| 05 packaging | `05_packaging/bundle/bundle_manifest.json`, `predictor.py` | `max_abs_diff` vs 1e-4; AST import check of `predictor.py` | RULE-06, 07 |
| 06 execution | `*_execution/*.json`, `03_oos_order_plan.npz` (`target_weights`) | policy report, OOS weight series | RULE-09 |
| 07 backtest | `*_backtest/01_backtest_report.json`, `returns_curve.png`, `trades.csv` | metrics and gates table, equity curve image | RULE-09 |

Notes:
- `y` in the `.npz` segments is a class index (0..K-1); the split report keeps original labels (e.g. -2..2). Spearman against the class index is meaningful for ordinal labels.
- Old runs may lack phases (no execution, no ensemble). Always guard with `if report is None`.
- Feature names come from `01_data/02_task.json["feature_names"]`; the column order matches `X`.

## Pattern: Rank IC by segment
```python
from quantautoml.metrics.ic import calc_rank_ic
ic, p = calc_rank_ic(seg["X"][:, col[name]], seg["y"])
```

## Pattern: Rolling IC (non-overlapping windows)
```python
from quantautoml.metrics.ic import calc_rolling_ic
series = calc_rolling_ic(seg["X"][:, col[name]], seg["y"], window=500)
```

## Pattern: Gate table
```python
display(pd.Series(report["gates"], name="passed").to_frame())
```
