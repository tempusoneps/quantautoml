"""Integration tests for Task 7: Zero-Leakage Pre-Refit Bridge in execution/runner.py (RULE-01)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from quantautoml.common.exceptions import ExecutionError
from quantautoml.execution.runner import run_execution_on_run_dir
from quantautoml.execution.selector import PolicySelector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unit"))
from bundle_helper import INPUT_NAMES, make_bundle  # noqa: E402


def _write_seg(path: Path, X: np.ndarray, y: np.ndarray, idx: np.ndarray, start_min: int) -> None:
    base = np.datetime64("2025-01-02T09:05:00", "us")
    ts = base + (np.arange(len(X)) * 5 + start_min).astype("timedelta64[m]")
    np.savez(path, X=X, y=y, timestamps=ts, index=idx)


def test_execution_runner_uses_pre_refit_oos_cal_cache_and_rejects_index_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rdir = tmp_path / "run"
    fx = make_bundle(rdir / "05_packaging", n_classes=3, seed=7, names=INPUT_NAMES)
    seg_dir = rdir / "01_data" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    # Make Close strictly positive for return calculations
    X_pos = fx.X_raw.copy()
    X_pos[:, 5] = (1000.0 + np.cumsum(np.random.default_rng(3).normal(0.0, 1.5, len(X_pos)))).astype(
        np.float32
    )
    _write_seg(seg_dir / "train.npz", X_pos[:240], fx.y[:240], np.arange(0, 240, dtype=np.int64), 0)
    _write_seg(seg_dir / "cal_a.npz", X_pos[250:340], fx.y[250:340], np.arange(250, 340, dtype=np.int64), 1500)
    _write_seg(seg_dir / "cal_b.npz", X_pos[350:440], fx.y[350:440], np.arange(350, 440, dtype=np.int64), 2100)
    _write_seg(seg_dir / "val.npz", X_pos[450:520], fx.y[450:520], np.arange(450, 520, dtype=np.int64), 2700)
    _write_seg(seg_dir / "oos.npz", X_pos[530:600], fx.y[530:600], np.arange(530, 600, dtype=np.int64), 3200)

    # Write distinct sentinel OOS cache in 04_ensemble/03_cal_oos_predictions.npz
    ens_dir = rdir / "04_ensemble"
    ens_dir.mkdir(parents=True, exist_ok=True)
    sentinel_a = np.tile(np.array([[0.15, 0.25, 0.60]], dtype=np.float32), (90, 1))
    sentinel_b = np.tile(np.array([[0.60, 0.25, 0.15]], dtype=np.float32), (90, 1))
    classes_arr = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    np.savez(
        ens_dir / "03_cal_oos_predictions.npz",
        cal_a_proba=sentinel_a,
        cal_a_scores=(sentinel_a @ classes_arr).astype(np.float32),
        cal_a_index=np.arange(250, 340, dtype=np.int64),
        cal_b_proba=sentinel_b,
        cal_b_scores=(sentinel_b @ classes_arr).astype(np.float32),
        cal_b_index=np.arange(350, 440, dtype=np.int64),
    )

    seen_cal: dict[str, np.ndarray] = {}
    orig_select = PolicySelector.select

    def spy_select(self, **kw):  # type: ignore[no-untyped-def]
        for name, ctx, _ in kw["cal_contexts"]:
            seen_cal[name] = ctx.proba.copy()
        return orig_select(self, **kw)

    monkeypatch.setattr(PolicySelector, "select", spy_select)
    run_execution_on_run_dir(rdir)
    np.testing.assert_allclose(seen_cal["cal_a"], sentinel_a, atol=1e-6)
    np.testing.assert_allclose(seen_cal["cal_b"], sentinel_b, atol=1e-6)

    # Tampered index in cache must raise ExecutionError (RULE-01 safety gate)
    np.savez(
        ens_dir / "03_cal_oos_predictions.npz",
        cal_a_proba=sentinel_a,
        cal_a_scores=(sentinel_a @ classes_arr).astype(np.float32),
        cal_a_index=np.arange(251, 341, dtype=np.int64),  # shifted by 1
        cal_b_proba=sentinel_b,
        cal_b_scores=(sentinel_b @ classes_arr).astype(np.float32),
        cal_b_index=np.arange(350, 440, dtype=np.int64),
    )
    with pytest.raises(ExecutionError, match="index mismatch"):
        run_execution_on_run_dir(rdir)
