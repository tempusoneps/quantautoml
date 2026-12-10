"""Unit tests for Task 5: Multi-head ONNX bundle export, predict_class() & class_multipliers metrics."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from bundle_helper import SPEC
from test_preprocessor_spec import apply_spec_numpy

from quantautoml.common.config import PackagingConfig
from quantautoml.common.types import TaskType
from quantautoml.ensemble import CalibrationResult, EnsembleWeightsResult
from quantautoml.metrics.classification import calc_classification_metrics
from quantautoml.models.candidates import create_candidate
from quantautoml.models.tuner import TunedCandidate
from quantautoml.packaging.bundle import ONNXBundleExporter
from quantautoml.packaging.predictor_loader import load_predictor


def _make_5class_raw(n: int = 700, seed: int = 13) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    vol = np.abs(X[:, 0])
    s = X[:, 1]
    p_pos = 1.0 / (1.0 + np.exp(-1.2 * s))
    is_pos = rng.uniform(0.0, 1.0, size=n) < p_pos
    u = rng.uniform(0.0, 1.0, size=n)
    y = np.empty(n, dtype=np.int32)
    for i in range(n):
        p_tail = 0.05 + 0.15 * min(float(vol[i]), 2.0)
        if u[i] < p_tail:
            y[i] = 4 if is_pos[i] else 0
        elif u[i] < p_tail + 0.28:
            y[i] = 2
        else:
            y[i] = 3 if is_pos[i] else 1
    return X, y


def test_factorized_onnx_bundle_precision_predict_class_and_rule07(tmp_path: Path) -> None:
    X_raw, y = _make_5class_raw(n=700, seed=13)
    X_train_raw, X_val_raw = X_raw[:500], X_raw[500:]
    X_train_m = apply_spec_numpy(SPEC, X_train_raw)
    X_val_m = apply_spec_numpy(SPEC, X_val_raw)
    y_train = y[:500]

    models = [
        create_candidate(
            name,
            TaskType.MULTICLASS_CLASSIFICATION,
            params={"n_estimators": 20, "learning_rate": 0.05},
            random_state=42,
            multiclass_mode="factorized",
        ).fit(X_train_m, y_train)
        for name in ("lightgbm", "xgboost")
    ]
    cands = [
        TunedCandidate(
            model_name=m.name,
            best_params={},
            best_score=0.1,
            best_ic_sharpe=0.1,
            complexity_score=m.complexity_score(),
            fitted_model=m,
        )
        for m in models
    ]
    ens = EnsembleWeightsResult(
        weights=[0.55, 0.45],
        raw_weights=[0.55, 0.45],
        shrunk_weights=[0.55, 0.45],
        bootstrap_std=[0.01, 0.01],
        is_ensemble_accepted=True,
        ensemble_ic_sharpe=1.0,
        best_single_ic_sharpe=0.9,
        equal_weights_ic_sharpe=0.9,
        hurdle_ratio_achieved=0.11,
        fallback_reason=None,
    )
    mults = [1.0, 0.45, 0.42, 0.45, 1.0]
    cal = CalibrationResult(
        temperature=1.15,
        uncalibrated_ece=0.04,
        calibrated_ece=0.03,
        rank_ic_preserved=True,
        class_multipliers=mults,
        prior_power_beta=0.5,
    )

    out_dir = tmp_path / "bundle"
    manifest = ONNXBundleExporter(PackagingConfig()).export(
        out_dir=out_dir,
        preprocessor_spec=SPEC,
        candidates=cands,
        ensemble=ens,
        calibration=cal,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        input_features=[f"x{i}" for i in range(6)],
        classes=[0, 1, 2, 3, 4],
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_val_model=X_val_m,
    )
    assert manifest.max_abs_diff < 1e-4
    assert (out_dir / "model_0_regime.onnx").is_file()
    assert (out_dir / "model_0_dir.onnx").is_file()
    assert (out_dir / "model_1_regime.onnx").is_file()
    assert (out_dir / "model_1_dir.onnx").is_file()

    meta = json.loads((out_dir / "ensemble_meta.json").read_text(encoding="utf-8"))
    assert meta["architecture"] == "factorized"
    assert meta["models"] == []
    assert len(meta["factorized_models"]) == 2
    assert meta["class_multipliers"] == pytest.approx(mults)

    pred = load_predictor(out_dir / "predictor.py").Predictor(out_dir)
    proba = pred.predict_proba(X_val_raw)
    cls_pred = pred.predict_class(X_val_raw)
    assert cls_pred.dtype == np.int32
    assert cls_pred.shape == (len(X_val_raw),)
    expected_cls = np.argmax(proba * np.asarray(mults, dtype=np.float32), axis=1).astype(np.int32)
    np.testing.assert_array_equal(cls_pred, expected_cls)

    # Decoupled-inference AST check on standalone predictor.py
    tree = ast.parse((out_dir / "predictor.py").read_text(encoding="utf-8"))
    allowed = {"__future__", "json", "warnings", "pathlib", "numpy", "onnxruntime"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed


def test_classification_metrics_class_multipliers_preserves_prob_metrics() -> None:
    probs = np.array(
        [
            [0.24, 0.26, 0.25, 0.15, 0.10],
            [0.10, 0.15, 0.25, 0.26, 0.24],
            [0.05, 0.20, 0.50, 0.20, 0.05],
        ],
        dtype=np.float32,
    )
    y_true = np.array([0, 4, 2], dtype=np.int32)
    m_raw = calc_classification_metrics(y_true, probs, classes=[0, 1, 2, 3, 4])
    m_dec = calc_classification_metrics(
        y_true, probs, classes=[0, 1, 2, 3, 4], class_multipliers=[1.0, 0.5, 0.5, 0.5, 1.0]
    )
    assert m_raw.per_class[0].recall == 0.0 and m_raw.per_class[4].recall == 0.0
    assert m_dec.per_class[0].recall == 1.0 and m_dec.per_class[4].recall == 1.0
    assert m_dec.log_loss == pytest.approx(m_raw.log_loss)
    assert m_dec.ece == pytest.approx(m_raw.ece)
    assert m_dec.roc_auc == pytest.approx(m_raw.roc_auc)
