"""Golden digest of full pipeline runs: the safety net for refactoring ``run_pipeline``.

Baseline lives in ``tests/fixtures/pipeline_golden.json``; regenerate deliberately with
``UPDATE_GOLDEN=1``. Floats compare with ``abs=1e-4`` (LightGBM threading may jitter).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from golden_digest import digest_run
from quantautoml.pipeline import run_pipeline

GOLDEN = Path(__file__).parent.parent / "fixtures" / "pipeline_golden.json"
P = 5
BASE_TOML = """
[data]
features_path = "{feat}"
labels_path = "{lab}"

[labels]
selected = "target"

[split]
horizon_h = 5

[models]
tournament_trials = 2
tuning_trials = 2
n_wf_folds = 2
enabled_models = ["lightgbm"]
{models_extra}
[ensemble]
n_bootstrap = 10

[packaging]
"""
SCENARIOS = {
    "static": (12000, ""),
    "oof": (3000, ""),
    "refit": (12000, "refit_on_train_cal = true\n"),
}


def _write_inputs(tmp_path: Path, n: int) -> tuple[Path, Path]:
    rng = np.random.default_rng(42)
    ts = np.datetime64("2024-01-01T00:00:00", "us") + np.arange(n).astype("timedelta64[s]")
    feats: dict[str, np.ndarray] = {"timestamp": ts}
    for i in range(P):
        feats[f"feat_{i}"] = rng.standard_normal(n).astype(np.float32)
    prob = 1.0 / (1.0 + np.exp(-0.6 * feats["feat_0"]))
    y = rng.binomial(1, prob).astype(np.int32)
    feat_path, lab_path = tmp_path / "f.parquet", tmp_path / "l.parquet"
    pl.DataFrame(feats).write_parquet(feat_path)
    pl.DataFrame({"timestamp": ts, "target": y}).write_parquet(lab_path)
    return feat_path, lab_path


def _assert_close(actual: object, expected: object, path: str = "") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), path
        for k in expected:
            _assert_close(actual[k], expected[k], f"{path}/{k}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _assert_close(a, e, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-4), path
    else:
        assert actual == expected, path


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_run_matches_golden(scenario: str, tmp_path: Path) -> None:
    n, models_extra = SCENARIOS[scenario]
    feat, lab = _write_inputs(tmp_path, n)
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(BASE_TOML.format(feat=feat, lab=lab, models_extra=models_extra))
    out = tmp_path / "out"
    run_pipeline(cfg, out)
    digest = digest_run(out)

    if os.environ.get("UPDATE_GOLDEN") == "1":
        golden = json.loads(GOLDEN.read_text()) if GOLDEN.is_file() else {}
        golden[scenario] = digest
        GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
        return
    golden = json.loads(GOLDEN.read_text())
    if scenario not in golden:
        pytest.skip(f"golden for '{scenario}' not captured; run with UPDATE_GOLDEN=1")
    _assert_close(digest, golden[scenario], scenario)
