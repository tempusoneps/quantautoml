"""End-to-end Phase 2 zero-leakage test for v1.9 dual-branch FeatureFunnel."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from quantautoml.common.config import FeaturesConfig, PipelineConfig
from quantautoml.common.exceptions import DataLeakageError
from quantautoml.common.types import Dataset, Segment, SplitResult
from quantautoml.data.ingestion import DataIngestion
from quantautoml.data.splitter import AdaptiveTimeSeriesSplitter
from quantautoml.features import FeatureFunnel
from quantautoml.features.base import BaseFeatureFilter, FitContext

H = 10
HORIZONS = (1, 5, 10)
FITTED_STAGES = (
    "f1_num",
    "f2_num",
    "f3_num",
    "f4_num_spearman",
    "f4_num_dcor",
    "f4_num_cluster",
    "f1_cat",
    "f4_cat_dedup",
    "f5_cross_su",
    "f5_regime_synergy",
    "f6_jmi",
)


@dataclass(frozen=True)
class Case:
    cfg: PipelineConfig
    dataset: Dataset
    split: SplitResult

    @property
    def features(self) -> FeaturesConfig:
        assert self.cfg.features is not None
        return self.cfg.features


def _build_mixed_case(root: Path, n: int = 1000, seed: int = 7) -> Case:
    rng = np.random.default_rng(seed)
    n_raw = n + 1
    sig0 = rng.normal(size=n_raw)
    sig1 = rng.normal(size=n_raw)
    cat_code = rng.integers(0, 3, n_raw)
    cat_labels = np.array(["low", "mid", "high"])[cat_code]
    flag = cat_code >= 1

    r = np.zeros(n_raw)
    r[1:] = 0.01 * (
        0.6 * sig0[:-1]
        - 0.5 * sig1[:-1]
        + 0.4 * (cat_code[:-1] - 1.0)
        + rng.normal(size=n_raw - 1)
    )
    logp = np.cumsum(r)
    fwd: dict[int, NDArray[np.float64]] = {}
    for k in HORIZONS:
        arr = np.full(n_raw, np.nan)
        arr[: n_raw - k] = logp[k:] - logp[: n_raw - k]
        fwd[k] = arr
    y_dir = np.where(np.isnan(fwd[1]), np.nan, (fwd[1] > 0).astype(float))

    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    ts = pl.datetime_range(
        start,
        start + timedelta(hours=n_raw - 1),
        interval="1h",
        time_unit="ns",
        time_zone="UTC",
        eager=True,
    ).alias("timestamp")
    root.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [
            ts,
            pl.Series("sig0", sig0),
            pl.Series("sig1", sig1),
            pl.Series("noise0", rng.normal(size=n_raw)),
            pl.Series("noise1", rng.normal(size=n_raw)),
            pl.Series("cat_str", cat_labels),
            pl.Series("flag_bool", flag),
        ]
    ).write_parquet(root / "features.parquet")
    pl.DataFrame(
        [ts, pl.Series("y_dir", y_dir), *[pl.Series(f"fwd_ret_{k}", fwd[k]) for k in HORIZONS]]
    ).write_parquet(root / "labels.parquet")
    cfg = PipelineConfig.model_validate(
        {
            "data": {
                "features_path": str(root / "features.parquet"),
                "labels_path": str(root / "labels.parquet"),
            },
            "labels": {"selected": "y_dir"},
            "split": {"horizon_h": H},
            "features": {
                "ic_horizons": {k: f"fwd_ret_{k}" for k in HORIZONS},
                "target_horizon": 1,
                "rolling_window": 30,
                "min_features": 1,
                "winsorize_quantiles": [0.05, 0.95],
            },
        }
    )
    ds = DataIngestion(cfg).load()
    return Case(cfg=cfg, dataset=ds, split=AdaptiveTimeSeriesSplitter().split(ds, H))


def _corrupt_segment(
    seg: Segment, cat_idx: list[int], num_idx: list[int], rng: np.random.Generator
) -> Segment:
    X = rng.normal(size=seg.X.shape).astype(np.float32)
    for j in num_idx:
        X[:, j] = np.float32(1e6)
    for j in cat_idx:
        X[:, j] = np.float32(777.0)  # unseen categorical code
    y = None if seg.y is None else rng.integers(0, 2, seg.y.size).astype(np.int32)
    return replace(
        seg,
        X=X,
        y=y,
        labels_aux={
            k: rng.normal(size=v.shape).astype(np.float32) for k, v in seg.labels_aux.items()
        },
    )


def test_val_oos_corruption_and_unseen_categories_do_not_leak(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    case = _build_mixed_case(tmp_path_factory.mktemp("zleak"))
    ds, split = case.dataset, case.split
    funnel = FeatureFunnel(case.features).fit(split, ds)
    spec = funnel.preprocessor_spec()
    assert funnel.numeric_features_
    assert funnel.categorical_features_

    cat_orig = [ds.feature_names.index(n) for n in funnel.categorical_features_]
    num_orig = [ds.feature_names.index(n) for n in funnel.numeric_features_]
    rng = np.random.default_rng(99)
    corrupted_val = _corrupt_segment(split.val, cat_orig, num_orig, rng)
    corrupted_oos = _corrupt_segment(split.oos, cat_orig, num_orig, rng)
    noisy_split = replace(split, val=corrupted_val, oos=corrupted_oos)

    outside = np.setdiff1d(np.arange(len(ds.X)), split.train.index)
    X_ds = ds.X.copy()
    X_ds[outside] = np.float32(1e6)
    for j in cat_orig:
        X_ds[outside, j] = np.float32(777.0)
    aux = {k: v.copy() for k, v in ds.labels_aux.items()}
    for v in aux.values():
        v[outside] = rng.normal(size=outside.size).astype(np.float32)
    noisy_ds = replace(ds, X=X_ds, labels_aux=aux)

    refit = FeatureFunnel(case.features).fit(noisy_split, noisy_ds)
    assert refit.selected_features_ == funnel.selected_features_
    assert refit.reports_ == funnel.reports_
    assert refit.preprocessor_spec() == spec
    np.testing.assert_array_equal(
        refit.transform(split.train).X, funnel.transform(split.train).X
    )

    oos_out = refit.transform(corrupted_oos).X
    for pos in spec.categorical_output_idx:
        assert np.isnan(oos_out[:, pos]).all()
    for pos, lo, hi in spec.clip_bounds:
        assert np.all(oos_out[:, pos] <= np.float32(hi))
        assert np.all(oos_out[:, pos] >= np.float32(lo))


def test_every_fitted_stage_sees_train_rows_only(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _build_mixed_case(tmp_path_factory.mktemp("spy"))
    calls: list[tuple[str, NDArray[np.float32], FitContext]] = []
    orig = BaseFeatureFilter.fit

    def spy(
        self: BaseFeatureFilter, X: NDArray[np.float32], y: NDArray[np.int32], ctx: FitContext
    ) -> BaseFeatureFilter:
        calls.append((self.name, X, ctx))
        return orig(self, X, y, ctx)

    monkeypatch.setattr(BaseFeatureFilter, "fit", spy)
    FeatureFunnel(case.features).fit(case.split, case.dataset)
    n_train = len(case.split.train.X)
    assert tuple(name for name, _, _ in calls) == FITTED_STAGES
    for name, X, ctx in calls:
        assert len(X) == n_train, name
        assert X.dtype == np.float32, name
        for col, arr in ctx.labels_aux.items():
            assert arr.shape == (n_train,), (name, col)
            np.testing.assert_array_equal(arr, case.split.train.labels_aux[col])


def test_index_leakage_guards(tmp_path_factory: pytest.TempPathFactory) -> None:
    case = _build_mixed_case(tmp_path_factory.mktemp("idx"))
    split = case.split
    bad_train = replace(split, train=replace(split.train, index=split.train.index[::-1].copy()))
    with pytest.raises(DataLeakageError):
        FeatureFunnel(case.features).fit(bad_train, case.dataset)

    for name in ("val", "oos"):
        seg = getattr(split, name)
        idx = seg.index.copy()
        idx[0] = split.train.index[-1]
        bad = replace(split, **{name: replace(seg, index=idx)})
        with pytest.raises(DataLeakageError):
            FeatureFunnel(case.features).fit(bad, case.dataset)
