---
trigger: always_on
description: Keep test cases fast and syntax/interface-focused only; never write slow or heavy logic-verification tests.
---

## Fast Syntax-Only Test Cases

- Test cases written or maintained by the agent should **only check syntax, imports, schemas, and basic interface/type contracts** — do **NOT** write heavy business-logic or statistical-behavior tests.
- **NEVER** introduce or leave behind slow / long-running test cases (no large synthetic datasets, multi-fold GBDT/Optuna training loops, or multi-second runs inside tests). Every test case must finish near-instantly.
