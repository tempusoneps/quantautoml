---
trigger: always_on
description: Always design suggestions and ideas for a general-purpose AutoML platform that self-adapts across any asset, timeframe, and fee schedule — never hand-tune for a single dataset.
---

## AutoML-First Generalizability

- **ALWAYS** treat `quantautoml` as a **general-purpose AutoML system**, NOT a bespoke trading system built for a single asset or dataset.
- Every suggestion, idea, feature, or optimization **MUST be self-adapting across any asset, timeframe, volatility regime, label schema, and fee schedule** (e.g., scale-invariant normalization, quantile/distribution-driven search spaces, automated debiasing/regularization, and causal learning on `Train`/`Cal` with zero look-ahead leakage).
- **NEVER** propose dataset-specific hand-tuning as a primary solution (e.g., hard-coded asset-specific bps thresholds, hard-coded session-hour blacklists, manual Long/Short overrides, or overfitting config knobs to a single OOS window). If a run exposes a weakness on one dataset, diagnose the general underlying mechanism and propose an AutoML-level solution that generalizes across unseen datasets.
