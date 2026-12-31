---
name: get-insights
description: Use when analyzing, summarizing, or comparing QuantAutoML pipeline run output directories (e.g. runs/<run_name>) into a standardized markdown insight report in insights/ (without automatically modifying LESSONS.md)
---

# Get Insights (QuantAutoML Run Analyzer)

## Overview

Generate a **uniform, scannable, side-by-side comparable** Markdown insight report **in Vietnamese (Tiếng Việt)** from any QuantAutoML run directory (`runs/<any_folder_name>`) and save it under a YearMonth subfolder with a standardized date-sequence name `insights/<YYYYMmm>/<mmm><dd>_<NN>.md` (e.g., `insights/2026Dec/dec15_01.md`, `insights/2026Dec/dec15_02.md`; or `insights/2026Dec/compare_<id1>_vs_<id2>.md` for multi-run comparisons).

**Scope boundary (Important):**
- `get-insights` ONLY generates the insight report (`insights/<YYYYMmm>/<id>.md`) and updates `insights/registry.jsonl`.
- **NEVER** automatically edit `insights/LESSONS.md` during `get-insights`. Always ask the user at the end of the reply whether they want to distill and save lessons from this run via the separate **`get-lessons`** skill.

**Core principle:** Use the deterministic extraction script first so every run has identical tables, units, and precision — never read huge JSONs like `01_tournament_report.json` raw into context — then write Section 8 (quantitative diagnosis & next actions) **in Vietnamese** from the extracted facts. Keep standard quant terminology and config/code identifiers (e.g., `Rank IC`, `ICIR`, `Sharpe`, `Sortino`, `Calmar`, `Max Drawdown`, `Profit Factor`, `ONNX`, `signal_ema_span`) intact where natural.

## When to Use

- User asks to analyze, review, or extract insights from a run folder (e.g., `runs/tb5_label_nov24v5`).
- User asks to compare 2+ runs side by side.
- After a `quantautoml run` completes and you want a permanent experiment report in `insights/` + structured record in `insights/registry.jsonl`.

## Workflow

### Step 1: Run the Deterministic Extractor

From the repository root:

```bash
# Single run -> auto-named insights/<YYYYMmm>/<mmm><dd>_<NN>.md + auto-upsert insights/registry.jsonl
# (Use .venv/bin/python for full ONNX split importance; python3 still works with NumPy-only fallback)
.venv/bin/python .agents/skills/get-insights/scripts/extract_insights.py runs/<any_run_dir> \
  --parent <parent_report_id> \
  --hypothesis "1-sentence hypothesis tested in this run" \
  --verdict improved

# Explicit ID override (optional)
.venv/bin/python .agents/skills/get-insights/scripts/extract_insights.py runs/<any_run_dir> --id dec15_05

# Update registry.jsonl only (preserve hand-edited Section 8 in insights/<YYYYMmm>/<id>.md)
.venv/bin/python .agents/skills/get-insights/scripts/extract_insights.py runs/<any_run_dir> --registry-only --verdict improved

# Multi-run comparison -> insights/<YYYYMmm>/compare_<id1>_vs_<id2>.md (+ upsert both to registry.jsonl)
.venv/bin/python .agents/skills/get-insights/scripts/extract_insights.py runs/<run1> runs/<run2> --compare

# Pre-run guard: check candidate config.toml against prior runs (exits 2 if exact duplicate)
.venv/bin/python .agents/skills/get-insights/scripts/extract_insights.py --check-config config.toml
```

The script automatically:
- Assigns a standardized `<mmm><dd>_<NN>` report ID (e.g., `dec15_01`, `dec15_02`) and YearMonth directory `<YYYYMmm>` (e.g., `2026Dec`) from the run's completion date (`00_run_manifest.json` mtime), picking the next free sequence number across `insights/` (recursively) and `insights/registry.jsonl`. Re-running on the same `run_dir` is idempotent (reuses its assigned ID instead of creating duplicates). For `--compare`, the comparison report is saved under the latest run's `<YYYYMmm>` subfolder.
- Parses Phases `01_data` through `07_backtest` (including Phase `06_execution` `next_open` metrics and Phase `07_backtest` `04_monte_carlo_report.json` when present, gracefully skipping missing optional artifacts).
- Auto-upserts a structured record into `insights/registry.jsonl` with `config_hash`, `parent_run_id`, exact `config_diff`, deterministic `failure_modes`, key metrics (Tier 1, Execution `next_open`, Tier 2, OOS classification), and tracks the count of runs sharing the same OOS window (multiple-testing guard).
- Renders OOS label-prediction metrics (Accuracy, Balanced Accuracy, Macro/Weighted F1, Log Loss, ROC-AUC, OOS ECE, per-class Precision/Recall/F1, and Confusion Matrix) when `classification_metrics` is present in `01_backtest_report.json`.
- Aggregates `01_tournament_report.json` (which can exceed 100k lines) into a compact best-per-family table.
- Computes per-feature **Selected Features Diagnostics** in Section 4 (`Split %` from `model_*.onnx` including `Dir / Reg` breakdown when factorized, Train vs OOS univariate Spearman Rank IC & sign-flip detection, `OOS NaN%`, `Z-shift`, `SD ratio`, `% |z| > drift_z_threshold`, and `DEAD` / `DRIFT` / `OUTLIER` / `FLIP` flags).
- Computes Long vs Short trade breakdowns from `trades.csv` and friction drag (`gross_sharpe - net_sharpe`).
- Embeds `returns_curve.png` via relative path when present.

### Step 2: Inspect the Generated Report & Fill Section 8 (in Vietnamese)

1. Read the generated file `insights/<YYYYMmm>/<report_id>.md` (or `insights/<YYYYMmm>/compare_...md`).
2. Replace the `<!-- AGENT_INSIGHTS_SECTION -->` placeholder in the final section with **concise, evidence-backed quantitative analysis written in Vietnamese** (`Điểm mạnh`, `Rủi ro & Điểm nghẽn`, `Thử nghiệm tiếp theo`; or for comparisons: `Mô hình vượt trội & Lý do`, `Yếu tố tạo khác biệt chính`, `Khuyến nghị lần chạy tiếp theo`) covering:
   - **Điểm mạnh (Strengths):** Highlight what passed with strong margin (Rank IC, ICIR, DSR, Tier 2 Profit Factor / Sortino, ONNX precision).
   - **Rủi ro & Điểm nghẽn (Risks & Bottlenecks):** Explicitly check for:
     - **Friction drag:** `gross_sharpe - net_sharpe` > 0.8 or high `mean_turnover`.
     - **Close vs Next-Open gap:** Tier 1 `execution_price="close"` vs Tier 2 `trade_on_close=False` (or `03_regime_diagnostics.json` close vs next_open drop).
     - **Model diversity:** `single_model` fallback due to pairwise correlation >= 0.88 or low marginal gain.
     - **Side asymmetry:** Long vs Short PnL / win-rate imbalance in `trades.csv`.
     - **Regime / Fold variance:** Wide `Fold IC Min` vs `Fold IC Max`, or segment drop in `03_regime_diagnostics.json`.
     - **Generalization:** Cal-A / Train IC Sharpe vs OOS Rank IC / ICIR.
     - **Selected features health:** Dead-weight features (`0` splits), high-split features with OOS `DRIFT` (`|Z-shift| > 0.5` or `SD ratio` outside `[0.5, 2.0]`), `OUTLIER` (`%|z|>3 > 1%`), or `FLIP` (Train → OOS IC sign flip).
   - **Thử nghiệm tiếp theo (2–3 concrete actions):** Focus on AutoML-generalizable labels, features, model/training behavior, or allowed config parameters (`RULE-8`) with expected effect. **NEVER** suggest changing `eod_flat_time`, `signal_ema_span`, or `min_hold_bars`.

### Step 3: Reply to the User & Ask Before Saving Lessons (Mandatory)

1. Link the saved report (`[<report_id>.md](file:///...)`) and give a 3–5 bullet executive takeaway in Vietnamese (verdict, headline Tier 1 / Execution `next_open` / Tier 2 metrics, top bottleneck, top next action). Do not dump the entire report table again in chat.
2. **DO NOT edit `insights/LESSONS.md`.**
3. **ALWAYS end by explicitly asking the user** whether they want to save/distill lessons from this run into `insights/LESSONS.md` (using the **`get-lessons`** skill), briefly stating in 1 sentence what candidate lesson(s) would be logged (e.g., Proven Win / Dead End / Open Hypothesis update) if they say yes.

## Output Contract (Fixed Schema — Vietnamese)

Every single-run report in `insights/<YYYYMmm>/<report_id>.md` MUST be written in **Vietnamese** and preserve these exact 8 sections in order so diffs and visual comparisons across runs always align:

1. `## 1. Bảng Điểm Tổng Quan (Executive Scorecard)`
2. `## 2. Cấu Hình Chính (Configuration Snapshot)`
3. `## 3. Dữ Liệu & Phân Chia Thời Gian (Phase 01)`
4. `## 4. Phễu Lọc Tính Năng (Phase 02)`
5. `## 5. Đấu Loại Mô Hình, Quyết Định & Tối Ưu Siêu Tham Số (Phase 03)`
6. `## 6. Ensemble, Hiệu Chuẩn & Đóng Gói ONNX (Phase 04–05)`
7. `## 7. Đánh Giá Backtest (Phase 06)`
8. `## 8. Phân Tích Định Lượng & Hành Động Tiếp Theo`

## Common Mistakes

| Mistake | Fix |
| :--- | :--- |
| Reading `01_tournament_report.json` directly with `read_file` | Always use `extract_insights.py` (raw file is 100k+ lines). |
| Automatically editing `insights/LESSONS.md` during `get-insights` | Never auto-write `LESSONS.md`; always ask the user first and invoke `get-lessons` only on confirmation. |
| Leaving `_TBD_` placeholders or writing Section 8 in English | Always edit the generated `.md` to fill Section 8 with real quant diagnosis **in Vietnamese**. |
| Changing table columns or section order between runs | Keep the script's fixed 8-section schema so runs stay visually comparable. |
| Ignoring Tier 1 vs Tier 2 execution mismatch | Check `execution_price` (`close` vs `next_open`) against `trade_on_close` (`false` = next open). |
| Suggesting changes to `eod_flat_time`, `signal_ema_span`, or `min_hold_bars` | Treat these 3 backtest parameters as fixed trading constraints; never recommend modifying them. |
