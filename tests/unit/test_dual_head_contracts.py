"""Fast schema and interface contract tests for dual_gbdt + dual-head Optuna architecture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import (
    DataConfig,
    FeaturesConfig,
    ModelsConfig,
    PipelineConfig,
    SplitConfig,
)
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.common.types import (
    Dataset,
    IngestionReport,
    Segment,
    SplitMode,
    SplitReport,
    SplitResult,
    TaskType,
)
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.models.candidates import create_candidate
from quantautoml.models.tournament import ModelTournament
from quantautoml.models.tuner import DeepOptunaTuner, TunedCandidate
from quantautoml.stages.candidates import fit_oof_candidates, unpack_head_params
from quantautoml.stages.context import RunContext
from quantautoml.stages.features import run_features_stage


def test_dual_gbdt_features_config_defaults_and_validation() -> None:
    cfg = FeaturesConfig(
        mode="dual_gbdt",
        dual_regime_max_features=20,
        dual_direction_max_features=18,
        dual_direction_use_f3=False,
        dual_regime_balance_power=0.5,
        dual_direction_tier_power=1.0,
    )
    assert cfg.mode == "dual_gbdt"
    assert cfg.dual_regime_max_features == 20
    assert cfg.dual_direction_max_features == 18
    assert cfg.dual_direction_use_f3 is False

    # When dual_direction_use_f3=True, ic_horizons + target_horizon are required
    with pytest.raises(ValidationError):
        FeaturesConfig(mode="dual_gbdt", dual_direction_use_f3=True)

    # Invalid bounds rejected
    with pytest.raises(ValidationError):
        FeaturesConfig(mode="dual_gbdt", dual_regime_max_features=0)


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


def test_feature_funnel_dual_gbdt_contract() -> None:
    split, ds = _tiny_multiclass_split()
    cfg = FeaturesConfig(
        mode="dual_gbdt",
        winsorize_quantiles=(0.01, 0.99),
        max_block_std_ratio=10.0,
        max_temporal_drift=5.0,
        dcor_threshold=0.95,
        dual_regime_max_features=3,
        dual_direction_max_features=3,
        gbdt_mix_models=["lightgbm"],
        gbdt_mix_n_estimators=10,
        gbdt_mix_max_depth=3,
        gbdt_mix_top_k_per_model=4,
    )
    funnel = FeatureFunnel(cfg).fit(split, ds)
    assert funnel.is_fitted_
    assert len(funnel.selected_features_) >= 1
    assert funnel.regime_feature_indices_ is not None
    assert funnel.direction_feature_indices_ is not None
    assert 1 <= len(funnel.regime_feature_indices_) <= 3
    assert 1 <= len(funnel.direction_feature_indices_) <= 3
    n_union = len(funnel.selected_features_)
    assert all(0 <= i < n_union for i in funnel.regime_feature_indices_)
    assert all(0 <= i < n_union for i in funnel.direction_feature_indices_)
    spec = funnel.preprocessor_spec()
    assert spec.output_names == funnel.selected_features_
    assert len(spec.clip_bounds) > 0
    val_out = funnel.transform(split.val)
    assert val_out.X.shape == (len(split.val.X), n_union)
    assert val_out.X.dtype == np.float32


def test_feature_funnel_dual_gbdt_binary_fallback_contract() -> None:
    split, ds = _tiny_split(n=80, p=6, multiclass=False)
    cfg = FeaturesConfig(
        mode="dual_gbdt",
        max_features=4,
        max_temporal_drift=5.0,
        dcor_threshold=0.95,
        gbdt_mix_models=["lightgbm"],
        gbdt_mix_n_estimators=10,
        gbdt_mix_max_depth=3,
        gbdt_mix_top_k_per_model=4,
    )
    funnel = FeatureFunnel(cfg).fit(split, ds)
    assert funnel.is_fitted_
    assert 1 <= len(funnel.selected_features_) <= 4
    assert funnel.regime_feature_indices_ is None
    assert funnel.direction_feature_indices_ is None
    val_out = funnel.transform(split.val)
    assert val_out.X.shape == (len(split.val.X), len(funnel.selected_features_))
    assert val_out.X.dtype == np.float32


def test_features_stage_writes_dual_head_selected_features(tmp_path: Path) -> None:
    split, ds = _tiny_multiclass_split()
    feat_cfg = FeaturesConfig(
        mode="dual_gbdt",
        max_temporal_drift=5.0,
        dcor_threshold=0.95,
        dual_regime_max_features=3,
        dual_direction_max_features=3,
        gbdt_mix_models=["lightgbm"],
        gbdt_mix_n_estimators=10,
        gbdt_mix_max_depth=3,
        gbdt_mix_top_k_per_model=4,
    )
    pipe_cfg = PipelineConfig(
        data=DataConfig(features_path=tmp_path / "dummy.parquet"),
        split=SplitConfig(horizon_h=1),
        features=feat_cfg,
    )
    outcome = run_features_stage(RunContext(cfg=pipe_cfg, out=tmp_path), ds, split)
    assert outcome.funnel is not None
    payload = json.loads((tmp_path / "02_features" / "02_selected_features.json").read_text())
    assert payload["selected_features"] == list(outcome.funnel.selected_features_)
    assert payload["regime_feature_indices"] == list(outcome.funnel.regime_feature_indices_ or ())
    assert payload["direction_feature_indices"] == list(
        outcome.funnel.direction_feature_indices_ or ()
    )
    assert payload["regime_features"] == [
        outcome.funnel.selected_features_[i] for i in (outcome.funnel.regime_feature_indices_ or ())
    ]
    assert payload["direction_features"] == [
        outcome.funnel.selected_features_[i]
        for i in (outcome.funnel.direction_feature_indices_ or ())
    ]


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
