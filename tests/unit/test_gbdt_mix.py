"""Unit tests for FeaturesConfig, F8 GBDTImportanceMixFilter, and unified FeatureFunnel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.exceptions import DataLeakageError
from quantautoml.common.types import (
    Dataset,
    IngestionReport,
    Segment,
    SplitMode,
    SplitReport,
    SplitResult,
    TaskType,
)
from quantautoml.features.base import FitContext
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.features.funnel_8 import GBDTImportanceMixFilter


def _synthetic_data(
    n: int = 400, p: int = 20, *, multiclass: bool = False, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    signal = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 1.2 * X[:, 2]
    if multiclass:
        qs = np.quantile(signal, [0.2, 0.4, 0.6, 0.8])
        raw = np.digitize(signal, qs).astype(np.int32)
        # Non-contiguous labels like [-2, -1, 0, 1, 2]
        y = (raw - 2).astype(np.int32)
    else:
        prob = 1.0 / (1.0 + np.exp(-signal))
        y = rng.binomial(1, prob).astype(np.int32)
    names = tuple(f"f{i}" for i in range(p))
    return X, y, names


def _make_split_and_dataset(
    n_train: int = 300, n_val: int = 80, p: int = 16, *, multiclass: bool = False, seed: int = 7
) -> tuple[SplitResult, Dataset]:
    X, y, names = _synthetic_data(n_train + n_val, p, multiclass=multiclass, seed=seed)
    ts = np.datetime64("2024-01-01T00:00:00", "us") + np.arange(n_train + n_val).astype(
        "timedelta64[m]"
    )
    idx = np.arange(n_train + n_val, dtype=np.int64)
    train = Segment(X=X[:n_train], y=y[:n_train], labels_aux={}, timestamps=ts[:n_train], index=idx[:n_train])
    val = Segment(X=X[n_train:], y=y[n_train:], labels_aux={}, timestamps=ts[n_train:], index=idx[n_train:])
    oos = Segment(
        X=X[n_train:].copy(),
        y=y[n_train:].copy(),
        labels_aux={},
        timestamps=ts[n_train:] + np.timedelta64(10_000, "m"),
        index=idx[n_train:] + 10_000,
    )
    task = TaskType.MULTICLASS_CLASSIFICATION if multiclass else TaskType.BINARY_CLASSIFICATION
    classes = np.unique(y).astype(np.int32)
    dataset = Dataset(
        X=X,
        y=y,
        labels_aux={},
        timestamps=ts,
        feature_names=names,
        selected_label="target",
        task_type=task,
        classes_=classes,
        report=IngestionReport(
            n_feature_rows=n_train + n_val,
            n_label_rows=n_train + n_val,
            n_joined_rows=n_train + n_val,
            n_unmatched_dropped=0,
            n_trailing_label_nan_dropped=0,
            source_timezone="UTC",
            naive_utc_assumed=False,
            n_features=p,
            n_nan=0,
            n_inf=0,
            t_min=str(ts[0]),
            t_max=str(ts[-1]),
            label_nan_counts={},
            max_trailing_nan=0,
            horizon_h=1,
        ),
    )
    split = SplitResult(
        mode=SplitMode.OOF_ASSISTED,
        train=train,
        val=val,
        oos=oos,
        cal_a=None,
        cal_b=None,
        oof_folds=None,
        report=SplitReport(
            mode=SplitMode.OOF_ASSISTED,
            n_rows=n_train + n_val,
            horizon_h=1,
            segments=(),
            oof_fold_sizes=None,
            warnings=(),
        ),
    )
    return split, dataset


# --- Config validation tests ---


def _base_cfg(**overrides) -> FeaturesConfig:
    params = dict(
        ic_horizons={1: "fwd_1"},
        target_horizon=1,
        min_features=1,
        max_features_ratio=1.0,
        gbdt_mix_n_estimators=30,
        gbdt_mix_device="cpu",
    )
    params.update(overrides)
    return FeaturesConfig(**params)


def test_features_config_defaults_and_unified_ratios() -> None:
    cfg = FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1)
    assert cfg.min_features == 20
    assert cfg.max_features_ratio == pytest.approx(0.15)
    assert cfg.regime_max_ratio == pytest.approx(0.05)
    assert cfg.regime_f3_max_ratio == pytest.approx(0.25)
    assert cfg.synergy_top_ratio == pytest.approx(0.15)
    assert cfg.gbdt_mix_models == ["xgboost", "catboost", "lightgbm"]
    assert cfg.gbdt_mix_strategy == "union"
    assert cfg.gbdt_mix_top_ratio_per_model == pytest.approx(0.40)
    assert cfg.gbdt_mix_max_ratio is None


def test_features_config_validation_errors() -> None:
    with pytest.raises(ValidationError):
        FeaturesConfig()  # missing ic_horizons & target_horizon

    with pytest.raises(ValidationError):
        FeaturesConfig(mode="dual_gbdt", ic_horizons={1: "fwd_1"}, target_horizon=1)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, max_features=30)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        FeaturesConfig(ic_horizons={1: "fwd_1"}, target_horizon=1, gbdt_mix_keep_f2=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        _base_cfg(gbdt_mix_models=[])

    with pytest.raises(ValidationError):
        _base_cfg(gbdt_mix_models=["random_forest"])

    with pytest.raises(ValidationError):
        _base_cfg(gbdt_mix_strategy="invalid")

    with pytest.raises(ValidationError):
        _base_cfg(min_features=0)

    with pytest.raises(ValidationError):
        _base_cfg(max_features_ratio=0.10, regime_max_ratio=0.10)


# --- GBDTImportanceMixFilter tests ---


@pytest.mark.parametrize("multiclass", [False, True])
def test_gbdt_mix_recovers_signal_features_union(multiclass: bool) -> None:
    X, y, names = _synthetic_data(n=350, p=15, multiclass=multiclass, seed=1)
    cfg = _base_cfg(
        gbdt_mix_top_ratio_per_model=5 / 15,
        gbdt_mix_strategy="union",
        gbdt_mix_n_estimators=40,
    )
    task = TaskType.MULTICLASS_CLASSIFICATION if multiclass else TaskType.BINARY_CLASSIFICATION
    ctx = FitContext(
        feature_names=names,
        labels_aux={},
        task_type=task,
        n_classes=5 if multiclass else 2,
    )
    filt = GBDTImportanceMixFilter(cfg).fit(X, y, ctx)
    assert filt.name == "f4_gbdt_mix"
    assert {"f0", "f1", "f2"}.issubset(set(filt.output_names_))
    assert 5 <= len(filt.output_names_) <= 15
    Xt = filt.transform(X)
    assert Xt.dtype == np.float32
    assert Xt.shape == (X.shape[0], len(filt.output_names_))
    assert filt.report_ is not None
    assert filt.report_.stage == "f4_gbdt_mix"
    assert filt.report_.n_in == 15
    assert filt.report_.n_out == len(filt.output_names_)


def test_gbdt_mix_strategies_rrf_vote_and_max_features_cap() -> None:
    X, y, names = _synthetic_data(n=350, p=18, multiclass=False, seed=2)
    ctx = FitContext(feature_names=names, labels_aux={}, task_type=TaskType.BINARY_CLASSIFICATION)

    # union with max_ratio cap (6/18 = 1/3)
    cfg_cap = _base_cfg(
        gbdt_mix_top_ratio_per_model=8 / 18,
        gbdt_mix_strategy="union",
        gbdt_mix_max_ratio=6 / 18,
        gbdt_mix_n_estimators=40,
    )
    f_cap = GBDTImportanceMixFilter(cfg_cap).fit(X, y, ctx)
    assert len(f_cap.output_names_) == 6
    assert {"f0", "f1", "f2"}.issubset(set(f_cap.output_names_))

    # rrf (5/18)
    cfg_rrf = _base_cfg(
        gbdt_mix_top_ratio_per_model=8 / 18,
        gbdt_mix_strategy="rrf",
        gbdt_mix_max_ratio=5 / 18,
        gbdt_mix_n_estimators=40,
    )
    f_rrf = GBDTImportanceMixFilter(cfg_rrf).fit(X, y, ctx)
    assert len(f_rrf.output_names_) == 5
    assert {"f0", "f1", "f2"}.issubset(set(f_rrf.output_names_))

    # vote (min_votes=2, 6/18)
    cfg_vote = _base_cfg(
        gbdt_mix_top_ratio_per_model=6 / 18,
        gbdt_mix_strategy="vote",
        gbdt_mix_min_votes=2,
        gbdt_mix_n_estimators=40,
    )
    f_vote = GBDTImportanceMixFilter(cfg_vote).fit(X, y, ctx)
    assert {"f0", "f1", "f2"}.issubset(set(f_vote.output_names_))
    for name in f_vote.output_names_:
        assert f_vote.votes_[name] >= 2


def test_gbdt_mix_temporal_folds_and_determinism() -> None:
    X, y, names = _synthetic_data(n=360, p=12, multiclass=False, seed=3)
    ctx = FitContext(feature_names=names, labels_aux={}, task_type=TaskType.BINARY_CLASSIFICATION)
    cfg = _base_cfg(
        gbdt_mix_top_ratio_per_model=5 / 12,
        gbdt_mix_n_folds=3,
        gbdt_mix_n_estimators=30,
        gbdt_mix_random_state=42,
    )
    f1 = GBDTImportanceMixFilter(cfg).fit(X, y, ctx)
    f2 = GBDTImportanceMixFilter(cfg).fit(X, y, ctx)
    assert f1.output_names_ == f2.output_names_
    np.testing.assert_array_equal(f1.keep_idx_, f2.keep_idx_)


# --- FeatureFunnel integration & zero-leakage tests ---


def _make_funnel_split_and_dataset(
    n_train: int = 400, n_val: int = 80, p: int = 12, *, seed: int = 7
) -> tuple[SplitResult, Dataset]:
    rng = np.random.default_rng(seed)
    n = n_train + n_val
    X = rng.standard_normal((n, p)).astype(np.float32)
    ret1 = (0.4 * X[:, 0] - 0.35 * X[:, 1] + 0.3 * X[:, 2] + rng.standard_normal(n)).astype(
        np.float32
    )
    y = (ret1 > 0.0).astype(np.int32)
    names = tuple(f"f{i}" for i in range(p))
    ts = np.datetime64("2024-01-01T00:00:00", "us") + np.arange(n).astype("timedelta64[m]")
    idx = np.arange(n, dtype=np.int64)
    labels_all = {"fwd_1": ret1}
    train = Segment(
        X=X[:n_train],
        y=y[:n_train],
        labels_aux={"fwd_1": ret1[:n_train]},
        timestamps=ts[:n_train],
        index=idx[:n_train],
    )
    val = Segment(
        X=X[n_train:],
        y=y[n_train:],
        labels_aux={"fwd_1": ret1[n_train:]},
        timestamps=ts[n_train:],
        index=idx[n_train:],
    )
    oos = Segment(
        X=X[n_train:].copy(),
        y=y[n_train:].copy(),
        labels_aux={"fwd_1": ret1[n_train:].copy()},
        timestamps=ts[n_train:] + np.timedelta64(10_000, "m"),
        index=idx[n_train:] + 10_000,
    )
    dataset = Dataset(
        X=X,
        y=y,
        labels_aux=labels_all,
        timestamps=ts,
        feature_names=names,
        selected_label="target",
        task_type=TaskType.BINARY_CLASSIFICATION,
        classes_=np.array([0, 1], dtype=np.int32),
        report=IngestionReport(
            n_feature_rows=n,
            n_label_rows=n,
            n_joined_rows=n,
            n_unmatched_dropped=0,
            n_trailing_label_nan_dropped=0,
            source_timezone="UTC",
            naive_utc_assumed=False,
            n_features=p,
            n_nan=0,
            n_inf=0,
            t_min=str(ts[0]),
            t_max=str(ts[-1]),
            label_nan_counts={},
            max_trailing_nan=0,
            horizon_h=1,
        ),
    )
    split = SplitResult(
        mode=SplitMode.OOF_ASSISTED,
        train=train,
        val=val,
        oos=oos,
        cal_a=None,
        cal_b=None,
        oof_folds=None,
        report=SplitReport(
            mode=SplitMode.OOF_ASSISTED,
            n_rows=n,
            horizon_h=1,
            segments=(),
            oof_fold_sizes=None,
            warnings=(),
        ),
    )
    return split, dataset


def test_feature_funnel_f8_gbdt_mix_and_preprocessor_spec(tmp_path: Path) -> None:
    split, dataset = _make_funnel_split_and_dataset(n_train=400, n_val=60, p=12)
    cfg = _base_cfg(
        rolling_window=40,
        icir_min=0.2,
        min_features=1,
        max_features_ratio=8 / 12,
        gbdt_mix_top_ratio_per_model=3 / 12,
        gbdt_mix_n_estimators=25,
    )
    funnel = FeatureFunnel(cfg).fit(split, dataset)
    stage_names = [r.stage for r in funnel.reports_]
    assert stage_names == [
        "f1_triage",
        "f2a_variance",
        "f2_stationarity",
        "f3_ic_stability",
        "f6_clustering",
        "f7_regime_synergy",
        "f5_collinearity",
        "f4_gbdt_mix",
        "f8_jmi",
    ]
    assert {"f0", "f1", "f2"}.issubset(set(funnel.selected_features_))
    spec = funnel.preprocessor_spec()
    assert spec.output_names == funnel.selected_features_
    val_t = funnel.transform(split.val)
    assert val_t.X.shape == (split.val.X.shape[0], len(funnel.selected_features_))
    assert val_t.X.dtype == np.float32

    import onnxruntime as ort
    from quantautoml.packaging.preprocessor import build_preprocessor_onnx

    onnx_path = tmp_path / "preprocessor.onnx"
    build_preprocessor_onnx(spec, onnx_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_onnx = sess.run(None, {in_name: split.val.X})[0]
    assert np.max(np.abs(val_t.X - out_onnx)) < 1e-4


def test_feature_funnel_f8_gbdt_mix_zero_leakage() -> None:
    split, dataset = _make_funnel_split_and_dataset(n_train=400, n_val=60, p=12)
    cfg = _base_cfg(
        rolling_window=40,
        icir_min=0.2,
        min_features=1,
        max_features_ratio=8 / 12,
        gbdt_mix_top_ratio_per_model=3 / 12,
        gbdt_mix_n_estimators=25,
    )
    f1 = FeatureFunnel(cfg).fit(split, dataset)

    split.val.X[:] = 999.0
    split.oos.X[:] = -999.0
    f2 = FeatureFunnel(cfg).fit(split, dataset)
    assert f1.selected_features_ == f2.selected_features_

    bad_val = Segment(
        X=split.val.X,
        y=split.val.y,
        labels_aux=split.val.labels_aux,
        timestamps=split.val.timestamps,
        index=split.train.index[: len(split.val.X)],
    )
    bad_split = SplitResult(
        mode=split.mode,
        train=split.train,
        val=bad_val,
        oos=split.oos,
        cal_a=None,
        cal_b=None,
        oof_folds=None,
        report=split.report,
    )
    with pytest.raises(DataLeakageError):
        FeatureFunnel(cfg).fit(bad_split, dataset)
