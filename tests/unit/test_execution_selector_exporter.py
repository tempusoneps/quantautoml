"""Unit tests for PolicySelector (RULE-01, RULE-05) and standalone OrderEngine exporter (RULE-07)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from quantautoml.common.config import ExecutionConfig
from quantautoml.common.exceptions import DataLeakageError
from quantautoml.execution.contracts import ExecutionContext
from quantautoml.execution.exporter import build_engine_from_artifact, export_order_engine
from quantautoml.execution.selector import PolicySelector


def _synthetic_segment(n: int, seed: int, start_offset: int) -> tuple[ExecutionContext, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 8.0 * np.pi, n)
    signal = np.sin(t)
    # 5-class probabilities aligned with signal
    logits = np.column_stack(
        [
            -1.0 - 1.2 * signal + rng.normal(0, 0.2, n),
            -0.2 - 0.6 * signal + rng.normal(0, 0.2, n),
            0.2 + rng.normal(0, 0.2, n),
            -0.2 + 0.6 * signal + rng.normal(0, 0.2, n),
            -1.0 + 1.2 * signal + rng.normal(0, 0.2, n),
        ]
    )
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    classes = (-2.0, -1.0, 0.0, 1.0, 2.0)
    scores = (proba @ np.asarray(classes, dtype=np.float32)).astype(np.float32)

    rets = 0.0006 * signal + rng.normal(0, 0.001, n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_px = np.concatenate([[close[0]], close[:-1]])
    high_px = np.maximum(open_px, close) * 1.0005
    low_px = np.minimum(open_px, close) * 0.9995
    ts = np.arange("2025-01-01T09:00", n, dtype="datetime64[5m]").astype("datetime64[us]")
    y = np.asarray(classes)[np.argmax(proba, axis=1)].astype(np.int32)
    index = np.arange(start_offset, start_offset + n, dtype=np.int64)
    ctx = ExecutionContext(
        proba=proba,
        scores=scores,
        classes=classes,
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        close_px=close,
        timestamps=ts,
        cost_bps=2.5,
    )
    return ctx, y, index


def test_selector_rejects_oos_overlap_rule_01() -> None:
    cal_ctx, cal_y, cal_idx = _synthetic_segment(300, seed=1, start_offset=0)
    val_ctx, _, val_idx = _synthetic_segment(300, seed=2, start_offset=350)
    oos_idx = np.arange(250, 500, dtype=np.int64)  # overlaps cal and val!

    cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone"],
        cost_multiplier_grid=[1.5, 2.5],
        rebalance_delta_grid=[0.0],
        rank_window=40,
        min_trades_per_segment=1,
    )
    selector = PolicySelector(cfg)
    with pytest.raises(DataLeakageError, match="OOS"):
        selector.select(
            fit_y=cal_y,
            fit_close=cal_ctx.close_px,
            cal_contexts=[("cal_a", cal_ctx, cal_idx)],
            val_context=("val", val_ctx, val_idx),
            oos_index=oos_idx,
        )


def test_selector_fits_on_cal_selects_on_val_and_exports_standalone(tmp_path: Path) -> None:
    cal_ctx, cal_y, cal_idx = _synthetic_segment(400, seed=10, start_offset=0)
    val_ctx, _, val_idx = _synthetic_segment(400, seed=20, start_offset=500)
    oos_ctx, _, oos_idx = _synthetic_segment(300, seed=30, start_offset=1000)

    cfg = ExecutionConfig(
        candidates=["cost_aware_deadzone", "neutral_cross", "continuous_vol_target"],
        edge_horizon=10,
        cost_multiplier_grid=[1.5, 2.5],
        rebalance_delta_grid=[0.0, 0.3],
        enter_pct_grid=[0.15],
        exit_pct_grid=[0.50],
        rank_window=40,
        vol_lookback=20,
        min_trades_per_segment=2,
    )
    selector = PolicySelector(cfg)
    result = selector.select(
        fit_y=cal_y,
        fit_close=cal_ctx.close_px,
        cal_contexts=[("cal_a", cal_ctx, cal_idx)],
        val_context=("val", val_ctx, val_idx),
        oos_index=oos_idx,
    )
    artifact = result.artifact
    assert artifact.selected_on_segment == "val"
    assert len(result.candidates) >= 3

    # Export standalone pure-numpy order_engine.py (RULE-07)
    artifact_path, engine_path = export_order_engine(artifact, tmp_path)
    assert artifact_path.is_file()
    assert engine_path.is_file()

    # Parity check: Python ComposedOrderEngine vs isolated subprocess running order_engine.py
    py_engine = build_engine_from_artifact(artifact)
    py_weights = py_engine.generate_batch(oos_ctx).target_weights

    npz_path = tmp_path / "inputs.npz"
    np.savez(npz_path, proba=oos_ctx.proba, scores=oos_ctx.scores, close=oos_ctx.close_px)
    out_npy = tmp_path / "standalone_weights.npy"

    script = f"""
import importlib.util, sys
from pathlib import Path
import numpy as np

# Ensure quantautoml is NOT importable in this isolated test (RULE-07)
sys.path = [p for p in sys.path if "quantautoml" not in p]
spec = importlib.util.spec_from_file_location("order_engine", {str(engine_path)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

eng = mod.OrderEngine({str(artifact_path)!r})
d = np.load({str(npz_path)!r})
w = eng.generate_batch(d["proba"], d["scores"], d["close"], cost_bps=2.5)
np.save({str(out_npy)!r}, w)
"""
    proc = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
    # Fallback if -I hides numpy in venv: run with current python without src/ on sys.path
    if proc.returncode != 0 and "No module named 'numpy'" in proc.stderr:
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"standalone order_engine failed: {proc.stderr}"

    standalone_weights = np.load(out_npy)
    np.testing.assert_allclose(py_weights, standalone_weights, atol=1e-10, rtol=0.0)

    # Verify JSON artifact is valid and readable
    parsed = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert parsed["policy_name"] == artifact.policy_name
