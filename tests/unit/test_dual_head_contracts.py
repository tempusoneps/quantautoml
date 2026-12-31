"""Fast schema and interface contract tests for dual-head Optuna & factorized ONNX contracts."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import (
    DataConfig,
    FeaturesConfig,
    ModelsConfig,
    PackagingConfig,
    PipelineConfig,
    SplitConfig,
)
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import (
    Dataset,
    IngestionReport,
    PreprocessorSpec,
    Segment,
    SplitMode,
    SplitReport,
    SplitResult,
    TaskType,
)
from quantautoml.ensemble import CalibrationResult, EnsembleWeightsResult
from quantautoml.models.candidates import create_candidate
from quantautoml.models.tournament import ModelTournament
from quantautoml.models.tuner import DeepOptunaTuner, TunedCandidate
from quantautoml.packaging.bundle import ONNXBundleExporter
from quantautoml.packaging.predictor_loader import load_predictor
from quantautoml.stages.candidates import fit_oof_candidates, unpack_head_params


def test_unified_features_config_rejects_removed_dual_gbdt_fields() -> None:
    cfg = FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5)
    assert cfg.min_features == 20
    assert cfg.max_features_ratio == pytest.approx(0.15)
    assert cfg.regime_max_ratio == pytest.approx(0.05)

    with pytest.raises(ValidationError):
        FeaturesConfig(mode="dual_gbdt", ic_horizons={5: "fwd_ret_5"}, target_horizon=5)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5, dual_regime_max_features=20)  # type: ignore[call-arg]


def test_dual_head_models_config_defaults_and_validation() -> None:
    cfg = ModelsConfig(
        tuning_objective="dual_head",
        regime_tuning_trials=30,
        regime_complexity_penalty=0.02,
        direction_logloss_weight=0.25,
        tournament_logloss_weight=0.25,
    )
    assert cfg.tuning_objective == "dual_head"
    assert cfg.regime_tuning_trials == 30
    assert cfg.regime_complexity_penalty == 0.02

    default_cfg = ModelsConfig()
    assert default_cfg.tuning_objective == "ic_sharpe"

    with pytest.raises(ValidationError):
        ModelsConfig(tuning_objective="invalid_obj")  # type: ignore[arg-type]


def _tiny_split(
    n: int = 80,
    p: int = 6,
    *,
    multiclass: bool = True,
) -> tuple[SplitResult, Dataset]:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(n, p)).astype(np.float32)
    if multiclass:
        y = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.int32), n // 5 + 1)[:n]
        task_type = TaskType.MULTICLASS_CLASSIFICATION
        classes = np.array([-2, -1, 0, 1, 2], dtype=np.int32)
    else:
        y = np.tile(np.array([0, 1], dtype=np.int32), n // 2 + 1)[:n]
        task_type = TaskType.BINARY_CLASSIFICATION
        classes = np.array([0, 1], dtype=np.int32)
    ts = np.datetime64("2020-01-01T00:00:00", "us") + np.arange(n).astype("timedelta64[m]")
    idx = np.arange(n, dtype=np.int64)
    train_seg = Segment(X=X[:60], y=y[:60], labels_aux={}, timestamps=ts[:60], index=idx[:60])
    val_seg = Segment(X=X[60:70], y=y[60:70], labels_aux={}, timestamps=ts[60:70], index=idx[60:70])
    oos_seg = Segment(X=X[70:], y=y[70:], labels_aux={}, timestamps=ts[70:], index=idx[70:])
    split = SplitResult(
        mode=SplitMode.STATIC_5WAY,
        train=train_seg,
        val=val_seg,
        oos=oos_seg,
        cal_a=None,
        cal_b=None,
        oof_folds=None,
        report=SplitReport(
            mode=SplitMode.STATIC_5WAY,
            n_rows=n,
            horizon_h=1,
            segments=(),
            oof_fold_sizes=None,
            warnings=(),
        ),
    )
    names = tuple(f"f{i}" for i in range(p))
    report = IngestionReport(
        n_feature_rows=n,
        n_label_rows=n,
        n_joined_rows=n,
        n_unmatched_dropped=0,
        n_trailing_label_nan_dropped=0,
        source_timezone="utc",
        naive_utc_assumed=False,
        n_features=p,
        n_nan=0,
        n_inf=0,
        t_min="2020-01-01T00:00:00",
        t_max="2020-01-01T01:20:00",
        label_nan_counts={},
        max_trailing_nan=0,
        horizon_h=1,
    )
    ds = Dataset(
        X=X,
        y=y,
        labels_aux={},
        timestamps=ts,
        feature_names=names,
        selected_label="tb5_label",
        task_type=task_type,
        classes_=classes,
        report=report,
    )
    return split, ds


def _tiny_multiclass_split(n: int = 80, p: int = 6) -> tuple[SplitResult, Dataset]:
    return _tiny_split(n=n, p=p, multiclass=True)


def test_factorized_candidate_decoupled_heads_and_bounds() -> None:
    split, _ = _tiny_multiclass_split(n=80, p=6)
    X_tr, y_tr = split.train.X, split.train.y
    assert y_tr is not None

    reg_p = {"n_estimators": 8, "max_depth": 4, "learning_rate": 0.05}
    dir_p = {"n_estimators": 6, "max_depth": 3, "learning_rate": 0.03}
    cand = create_candidate(
        "lightgbm",
        TaskType.MULTICLASS_CLASSIFICATION,
        random_state=42,
        multiclass_mode="factorized",
        regime_params=reg_p,
        direction_params=dir_p,
        regime_feature_idx=(0, 1, 2),
        direction_feature_idx=(3, 4, 5),
    )
    cand.fit(X_tr, y_tr)
    probs = cand.predict_proba(split.val.X)
    assert probs.shape == (len(split.val.X), 5)
    assert probs.dtype == np.float32
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert getattr(cand, "is_factorized_") is True
    assert getattr(cand, "regime_feature_idx_") == (0, 1, 2)
    assert getattr(cand, "direction_feature_idx_") == (3, 4, 5)
    assert getattr(cand, "regime_params_") == reg_p
    assert getattr(cand, "direction_params_") == dir_p
    assert 0.0 <= cand.complexity_score() <= 1.0

    # unpack_head_params handles both flat and nested dicts
    assert unpack_head_params({"regime": reg_p, "direction": dir_p}) == (reg_p, dir_p)
    assert unpack_head_params(reg_p) == (reg_p, reg_p)

    # fit_oof_candidates forwards nested params and per-head feature indices
    tuned = TunedCandidate(
        model_name="lightgbm",
        best_params={"regime": reg_p, "direction": dir_p},
        best_score=0.1,
        best_ic_sharpe=0.1,
        complexity_score=cand.complexity_score(),
        fitted_model=cand,
    )
    oof_cands = fit_oof_candidates(
        [tuned],
        X_tr,
        y_tr,
        np.arange(len(X_tr)),
        TaskType.MULTICLASS_CLASSIFICATION,
        random_state=42,
        multiclass_mode="factorized",
        regime_feature_idx=(0, 1, 2),
        direction_feature_idx=(3, 4, 5),
    )
    assert len(oof_cands) == 1
    assert getattr(oof_cands[0].fitted_model, "regime_feature_idx_") == (0, 1, 2)
    assert getattr(oof_cands[0].fitted_model, "direction_feature_idx_") == (3, 4, 5)
    assert getattr(oof_cands[0].fitted_model, "regime_params_") == reg_p
    assert getattr(oof_cands[0].fitted_model, "direction_params_") == dir_p

    # Out-of-bounds feature index raises InvalidDataError
    bad = create_candidate(
        "lightgbm",
        TaskType.MULTICLASS_CLASSIFICATION,
        multiclass_mode="factorized",
        regime_feature_idx=(0, 99),
    )
    with pytest.raises(InvalidDataError):
        bad.fit(X_tr, y_tr)


def test_tournament_dual_head_logloss_and_feature_routing_contract() -> None:
    split, _ = _tiny_multiclass_split(n=80, p=6)
    X_tr, y_tr = split.train.X, split.train.y
    assert y_tr is not None

    cfg = ModelsConfig(
        enabled_models=["lightgbm"],
        tournament_trials=1,
        n_wf_folds=2,
        multiclass_mode="factorized",
        tuning_objective="dual_head",
        tournament_logloss_weight=0.25,
        random_state=42,
    )
    res = ModelTournament(cfg=cfg, task_type=TaskType.MULTICLASS_CLASSIFICATION).run(
        X_tr,
        y_tr,
        embargo_bars=1,
        regime_feature_idx=(0, 1, 2),
        direction_feature_idx=(3, 4, 5),
    )
    assert len(res.rankings) == 1
    score = res.rankings[0]
    assert score.mean_logloss is not None
    assert np.isfinite(score.mean_logloss) and score.mean_logloss > 0.0
    assert len(res.oof_predictions["lightgbm"]) == len(res.test_indices)


def test_deep_optuna_tuner_dual_head_contract() -> None:
    split, _ = _tiny_multiclass_split(n=80, p=6)
    X_tr, y_tr = split.train.X, split.train.y
    assert y_tr is not None

    cfg = ModelsConfig(
        enabled_models=["lightgbm"],
        n_wf_folds=2,
        tuning_objective="dual_head",
        regime_tuning_trials=1,
        tuning_trials=1,
        complexity_penalty=0.06,
        regime_complexity_penalty=0.02,
        direction_logloss_weight=0.25,
        multiclass_mode="factorized",
    )
    tuner = DeepOptunaTuner(cfg, TaskType.MULTICLASS_CLASSIFICATION)
    res = tuner.tune(
        ["lightgbm"],
        X_tr,
        y_tr,
        embargo_bars=2,
        regime_feature_idx=(0, 1, 2),
        direction_feature_idx=(3, 4, 5),
    )
    assert len(res.tuned_candidates) == 1
    cand = res.tuned_candidates[0]
    assert isinstance(cand.best_params.get("regime"), dict)
    assert isinstance(cand.best_params.get("direction"), dict)
    summary = res.study_summaries["lightgbm"]
    assert summary["mode"] == "dual_head"
    assert summary["n_trials"] == 2
    assert "n_pruned" in summary
    assert "regime" in summary and "direction" in summary
    assert summary["regime"]["n_trials"] == 1
    assert np.isfinite(summary["regime"]["best_logloss"])
    assert summary["direction"]["n_trials"] == 1
    assert np.isfinite(summary["direction"]["best_ic_sharpe"])
    assert getattr(cand.fitted_model, "regime_feature_idx_") == (0, 1, 2)
    assert getattr(cand.fitted_model, "direction_feature_idx_") == (3, 4, 5)
    assert getattr(cand.fitted_model, "regime_params_") == cand.best_params["regime"]
    assert getattr(cand.fitted_model, "direction_params_") == cand.best_params["direction"]
    probs = cand.fitted_model.predict_proba(split.val.X)
    assert probs.shape == (len(split.val.X), 5)
    assert probs.dtype == np.float32
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def _load_extract_insights_module():
    script_path = (
        Path(__file__).resolve().parents[2]
        / ".agents"
        / "skills"
        / "get-insights"
        / "scripts"
        / "extract_insights.py"
    )
    spec = importlib.util.spec_from_file_location("extract_insights_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_onnx_bundle_dual_head_feature_routing_precision_and_rule2(tmp_path: Path) -> None:
    split, ds = _tiny_multiclass_split(n=80, p=6)
    X_tr, y_tr = split.train.X, split.train.y
    assert y_tr is not None

    reg_idx = (0, 1, 2)
    dir_idx = (2, 3, 4, 5)  # intentionally different lengths & partial overlap
    cand_model = create_candidate(
        "lightgbm",
        TaskType.MULTICLASS_CLASSIFICATION,
        random_state=42,
        multiclass_mode="factorized",
        regime_params={"n_estimators": 8, "max_depth": 4, "learning_rate": 0.05},
        direction_params={"n_estimators": 6, "max_depth": 3, "learning_rate": 0.03},
        regime_feature_idx=reg_idx,
        direction_feature_idx=dir_idx,
    )
    cand_model.fit(X_tr, y_tr)
    tuned = TunedCandidate(
        model_name="lightgbm",
        best_params={
            "regime": {"n_estimators": 8, "max_depth": 4, "learning_rate": 0.05},
            "direction": {"n_estimators": 6, "max_depth": 3, "learning_rate": 0.03},
        },
        best_score=0.5,
        best_ic_sharpe=0.5,
        complexity_score=0.2,
        fitted_model=cand_model,
    )
    spec = PreprocessorSpec(
        n_in=6,
        bool_fill=(),
        indicator_idx=(),
        keep_idx=(0, 1, 2, 3, 4, 5),
        final_idx=(0, 1, 2, 3, 4, 5),
        output_names=ds.feature_names,
    )
    ens = EnsembleWeightsResult(
        weights=[1.0],
        raw_weights=[1.0],
        shrunk_weights=[1.0],
        bootstrap_std=[0.0],
        is_ensemble_accepted=True,
        ensemble_ic_sharpe=0.5,
        best_single_ic_sharpe=0.5,
        equal_weights_ic_sharpe=0.5,
        hurdle_ratio_achieved=0.0,
        overall_rank_ic=0.05,
    )
    cal = CalibrationResult(
        temperature=1.0,
        uncalibrated_ece=0.02,
        calibrated_ece=0.02,
        rank_ic_preserved=True,
    )
    bundle_dir = tmp_path / "bundle"
    manifest = ONNXBundleExporter(PackagingConfig()).export(
        out_dir=bundle_dir,
        preprocessor_spec=spec,
        candidates=[tuned],
        ensemble=ens,
        calibration=cal,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        input_features=ds.feature_names,
        classes=[0, 1, 2, 3, 4],
        X_train_raw=X_tr,
        X_val_raw=split.val.X,
        X_val_model=split.val.X,
    )
    assert manifest.max_abs_diff < 1e-4

    meta = json.loads((bundle_dir / "ensemble_meta.json").read_text(encoding="utf-8"))
    fdesc = meta["factorized_models"][0]
    assert fdesc["regime_feature_indices"] == list(reg_idx)
    assert fdesc["direction_feature_indices"] == list(dir_idx)

    # RULE-2 check: predictor.py imports only stdlib, numpy, onnxruntime
    tree = ast.parse((bundle_dir / "predictor.py").read_text(encoding="utf-8"))
    allowed = {"__future__", "json", "warnings", "pathlib", "numpy", "onnxruntime"}
    imported = {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "quantautoml" not in imported
    assert imported <= allowed

    pred = load_predictor(bundle_dir / "predictor.py").Predictor(bundle_dir)
    probs = pred.predict_proba(split.val.X)
    assert probs.shape == (len(split.val.X), 5)
    assert probs.dtype == np.float32
    py_probs = cand_model.predict_proba(split.val.X)
    assert float(np.max(np.abs(probs - py_probs))) < 1e-4

    # extract_insights maps local ONNX feature IDs back to union indices via ensemble_meta.json
    ei = _load_extract_insights_module()
    splits = ei._extract_onnx_split_shares(bundle_dir, n_features=6)
    assert splits is not None
    assert splits["has_factorized"] is True
    assert splits["reg_pct"] is not None
    assert splits["dir_pct"] is not None
    # Regime head only saw indices (0, 1, 2) -> union cols 3, 4, 5 must have 0% regime splits
    assert all(splits["reg_pct"][i] == 0.0 for i in (3, 4, 5))
    # Direction head only saw indices (2, 3, 4, 5) -> union cols 0, 1 must have 0% direction splits
    assert all(splits["dir_pct"][i] == 0.0 for i in (0, 1))
    assert sum(splits["reg_pct"]) == pytest.approx(100.0, abs=1e-4)
    assert sum(splits["dir_pct"]) == pytest.approx(100.0, abs=1e-4)

    # extract_insights formats nested dual-head best_params cleanly vs flat params
    dual_str = ei._format_best_params(
        {"regime": {"max_depth": 4, "lr": 0.05}, "direction": {"max_depth": 3, "lr": 0.03}}
    )
    assert dual_str == r"Reg(max_depth=4, lr=0.05) \| Dir(max_depth=3, lr=0.03)"
    assert ei._format_best_params({"max_depth": 4, "lr": 0.05}) == "max_depth=4, lr=0.05"

    # Legacy bundle backward compatibility: missing feature_indices keys still work on full-feature models
    legacy_model = create_candidate(
        "lightgbm",
        TaskType.MULTICLASS_CLASSIFICATION,
        random_state=42,
        multiclass_mode="factorized",
        params={"n_estimators": 6, "max_depth": 3, "learning_rate": 0.05},
    ).fit(X_tr, y_tr)
    legacy_tuned = TunedCandidate(
        model_name="lightgbm",
        best_params={"n_estimators": 6},
        best_score=0.5,
        best_ic_sharpe=0.5,
        complexity_score=0.2,
        fitted_model=legacy_model,
    )
    legacy_dir = tmp_path / "legacy_bundle"
    ONNXBundleExporter(PackagingConfig()).export(
        out_dir=legacy_dir,
        preprocessor_spec=spec,
        candidates=[legacy_tuned],
        ensemble=ens,
        calibration=cal,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        input_features=ds.feature_names,
        classes=[0, 1, 2, 3, 4],
        X_train_raw=X_tr,
        X_val_raw=split.val.X,
        X_val_model=split.val.X,
    )
    legacy_meta_path = legacy_dir / "ensemble_meta.json"
    legacy_meta = json.loads(legacy_meta_path.read_text(encoding="utf-8"))
    legacy_meta["factorized_models"][0].pop("regime_feature_indices", None)
    legacy_meta["factorized_models"][0].pop("direction_feature_indices", None)
    legacy_meta_path.write_text(json.dumps(legacy_meta, indent=2), encoding="utf-8")
    legacy_pred = load_predictor(legacy_dir / "predictor.py").Predictor(legacy_dir)
    legacy_probs = legacy_pred.predict_proba(split.val.X)
    assert float(np.max(np.abs(legacy_probs - legacy_model.predict_proba(split.val.X)))) < 1e-4
