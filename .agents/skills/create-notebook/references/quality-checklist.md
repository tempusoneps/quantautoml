# Quality Checklist for Full-Pipeline Notebooks

Before delivering or executing a notebook:

- [ ] **Run exists**: `RUN_NAME` points at an existing `runs/<run_name>`; `RUN_PIPELINE` is `False` unless retraining was requested.
- [ ] **All phases present**: Data, Features, Models, Ensemble/Calibration, Bundle, Execution, Backtest sections exist and each degrades gracefully when its phase is missing.
- [ ] **Phase lookup is robust**: folders located with `find_phase_dir`, no hard-coded `06_`/`07_` numbers.
- [ ] **Correct metrics**: Rank IC / IC Sharpe (RULE-02); Train vs Val for fitted components (RULE-01); Net Sharpe after friction (RULE-09).
- [ ] **Hard gates visible**: calibration rank preserved (RULE-03), ensemble hurdle (RULE-05), ONNX diff < 1e-4 (RULE-06), predictor imports clean (RULE-07).
- [ ] **One chart per phase section**, with title, labelled axes, readable colormap.
- [ ] **Clean top-to-bottom execution** with a fresh kernel; no absolute paths, no hidden state.
- [ ] **Outputs cleared** before commit (`execution_count: null`, `outputs: []`); notebooks are not committed with embedded run data.
- [ ] **Domain summary**: markdown cell after each phase states the takeaway in one or two lines.
