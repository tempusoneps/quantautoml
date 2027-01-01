"""FeatureFunnel v1.9: dual-branch F0 -> (num F1..F4 | cat F1..F4) -> F5 -> F6."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from quantautoml.common.config import DataConfig, FeaturesConfig, LabelsConfig, PipelineConfig, SplitConfig
from quantautoml.common.exceptions import DataLeakageError, FeatureSelectionError, InvalidDataError
from quantautoml.common.types import Dataset, IngestionReport, PreprocessorSpec, Segment, SplitResult, TaskType
from quantautoml.data.splitter import AdaptiveTimeSeriesSplitter
from quantautoml.features import FeatureFunnel
from quantautoml.features.base import BaseFeatureFilter, FitContext
from quantautoml.features.funnel import REPORT_ORDER
from quantautoml.stages.context import RunContext
from quantautoml.stages.data import run_data_stage
from quantautoml.stages.features import run_features_stage

EXPECTED_REPORT_ORDER = (
    "f0_router",
    "f1_num",
    "f2_num",
    "f3_num",
    "f4_num_spearman",
    "f4_num_dcor",
    "f4_num_cluster",
    "f1_cat",
    "f2_cat",
    "f3_cat",
    "f4_cat_dedup",
    "f5_cross_su",
    "f5_regime_synergy",
    "f6_jmi",
)
H = 10


def _cfg(**overrides: object) -> FeaturesConfig:
    params: dict[str, object] = dict(
        ic_horizons={1: "fwd_ret_1", 5: "fwd_ret_5", 10: "fwd_ret_10"},
        target_horizon=1,
        rolling_window=30,
        min_features=1,
        max_features=50,
    )
    params.update(overrides)
    return FeaturesConfig(**params)  # type: ignore[arg-type]


def _report(
    n: int, p: int, bools: list[str], strings: dict[str, dict[str, int]]
) -> IngestionReport:
    return IngestionReport(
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
        t_min="",
        t_max="",
        label_nan_counts={},
        max_trailing_nan=H,
        horizon_h=H,
        bool_columns_cast=bools,
        string_columns_encoded=strings,
    )


def _fwd(r: NDArray[np.float64], k: int) -> NDArray[np.float32]:
    c = np.concatenate(([0.0], np.cumsum(r)))
    out = np.full(r.size, np.nan)
    n = r.size
    out[: n - k] = c[1 + k : n + 1] - c[1 : n + 1 - k]
    return out.astype(np.float32)


def _dataset(
    n: int = 800,
    seed: int = 0,
    *,
    num_constant: bool = False,
    cat_constant: bool = False,
    include_num: bool = True,
    include_cat: bool = True,
) -> Dataset:
    rng = np.random.default_rng(seed)
    sig = rng.normal(size=n)
    sig2 = rng.normal(size=n)
    cat_sig = rng.integers(0, 3, n).astype(np.float64)
    r = np.empty(n)
    r[0] = 0.0
    r[1:] = 0.6 * sig[:-1] + 0.4 * sig2[:-1] + 0.5 * (cat_sig[:-1] - 1.0) + rng.normal(size=n - 1)
    labels = {f"fwd_ret_{k}": _fwd(r, k) for k in (1, 5, 10)}
    y = (np.nan_to_num(labels["fwd_ret_1"]) > 0).astype(np.int32)

    cols: dict[str, NDArray[np.float64]] = {}
    bools: list[str] = []
    strings: dict[str, dict[str, int]] = {}
    if include_num:
        if num_constant:
            cols["num_c0"] = np.ones(n)
            cols["num_c1"] = np.full(n, 2.5)
        else:
            cols["sig"] = sig
            cols["sig_dup"] = sig + 0.01 * rng.normal(size=n)
            cols["sig2"] = sig2
            cols["noise0"] = rng.normal(size=n)
            cols["num_nan"] = np.where(rng.random(n) < 0.8, np.nan, rng.normal(size=n))
    if include_cat:
        if cat_constant:
            cols["flag_const"] = np.ones(n)
            bools.append("flag_const")
        else:
            flag = (cat_sig >= 1.0).astype(float)
            flag[rng.random(n) < 0.05] = np.nan
            cat_col = cat_sig.copy()
            cols["flag_sig"] = flag
            cols["cat_sig"] = cat_col
            cols["cat_dup"] = cat_col.copy()
            bools.append("flag_sig")
            strings["cat_sig"] = {"low": 0, "mid": 1, "high": 2}
            strings["cat_dup"] = {"low": 0, "mid": 1, "high": 2}

    names = tuple(cols)
    X = np.column_stack([cols[c] for c in names]).astype(np.float32)
    ts = np.datetime64("2024-01-01T00:00:00", "ns") + np.arange(n) * np.timedelta64(1, "h")
    return Dataset(
        X=X,
        y=y,
        labels_aux=labels,
        timestamps=ts,
        feature_names=names,
        selected_label="y_dir",
        report=_report(n, len(names), bools, strings),
        task_type=TaskType.BINARY_CLASSIFICATION,
        classes_=np.array([0, 1]),
    )


def _split(ds: Dataset) -> SplitResult:
    return AdaptiveTimeSeriesSplitter().split(ds, H)


def _apply_spec(X: NDArray[np.float32], spec: PreprocessorSpec) -> NDArray[np.float32]:
    """Reference executor for PreprocessorSpec semantics."""
    Xc = np.where(np.isinf(X), np.float32(np.nan), X).astype(np.float32)
    out = Xc[:, list(spec.final_idx)].copy()
    for out_pos, lo, hi in spec.clip_bounds:
        col = out[:, out_pos]
        out[:, out_pos] = np.where(
            np.isnan(col), np.float32(np.nan), np.clip(col, np.float32(lo), np.float32(hi))
        )
    for out_pos, vals in spec.cat_remap:
        arr = np.asarray(vals, dtype=np.float32)
        col = out[:, out_pos]
        mapped = np.full(col.shape, np.nan, dtype=np.float32)
        for k, v in enumerate(arr):
            mapped[col == v] = np.float32(k)
        out[:, out_pos] = mapped
    return out


@pytest.fixture(scope="module")
def fitted() -> tuple[FeatureFunnel, SplitResult, Dataset]:
    ds = _dataset()
    split = _split(ds)
    return FeatureFunnel(_cfg(winsorize_quantiles=(0.05, 0.95))).fit(split, ds), split, ds


def test_reports_cover_fourteen_stages_in_exact_order(fitted) -> None:
    funnel, _, ds = fitted
    assert REPORT_ORDER == EXPECTED_REPORT_ORDER
    assert tuple(r.stage for r in funnel.reports_) == EXPECTED_REPORT_ORDER
    by_stage = {r.stage: r for r in funnel.reports_}
    assert by_stage["f0_router"].n_in == len(ds.feature_names)
    assert by_stage["f0_router"].n_out == len(ds.feature_names)
    assert by_stage["f2_cat"].notes == ("skipped: categorical branch",)
    assert by_stage["f3_cat"].notes == ("skipped: categorical branch",)
    assert by_stage["f2_cat"].n_in == by_stage["f2_cat"].n_out == by_stage["f1_cat"].n_out
    assert by_stage["f3_cat"].n_in == by_stage["f3_cat"].n_out == by_stage["f2_cat"].n_out


def test_report_counts_chain_across_dual_branches(fitted) -> None:
    funnel, _, _ = fitted
    by_stage = {r.stage: r for r in funnel.reports_}
    assert by_stage["f0_router"].n_out == by_stage["f1_num"].n_in + by_stage["f1_cat"].n_in
    for a, b in (
        ("f1_num", "f2_num"),
        ("f2_num", "f3_num"),
        ("f3_num", "f4_num_spearman"),
        ("f4_num_spearman", "f4_num_dcor"),
        ("f4_num_dcor", "f4_num_cluster"),
        ("f1_cat", "f2_cat"),
        ("f2_cat", "f3_cat"),
        ("f3_cat", "f4_cat_dedup"),
        ("f5_cross_su", "f5_regime_synergy"),
        ("f5_regime_synergy", "f6_jmi"),
    ):
        assert by_stage[a].n_out == by_stage[b].n_in
    assert by_stage["f5_cross_su"].n_in == (
        by_stage["f4_num_cluster"].n_out + by_stage["f4_cat_dedup"].n_out
    )
    assert by_stage["f6_jmi"].n_out == len(funnel.selected_features_)
    assert (
        set(funnel.numeric_features_) | set(funnel.categorical_features_)
        == set(funnel.selected_features_)
    )
    assert set(funnel.numeric_features_).isdisjoint(funnel.categorical_features_)


def test_signal_kept_duplicate_and_noise_dropped(fitted) -> None:
    funnel, _, _ = fitted
    sel = set(funnel.selected_features_)
    assert ("sig" in sel) != ("sig_dup" in sel)
    assert ("cat_sig" in sel) != ("cat_dup" in sel)
    assert "noise0" not in sel
    assert "num_nan" not in sel
    for r in funnel.reports_:
        assert set(r.dropped).isdisjoint(sel)


def test_preprocessor_spec_matches_transform_including_clip_and_unseen_cat(fitted) -> None:
    funnel, split, _ = fitted
    spec = funnel.preprocessor_spec()
    assert spec.n_in == split.train.X.shape[1]
    assert len(spec.final_idx) == len(spec.output_names) == len(funnel.selected_features_)
    assert spec.output_names == funnel.selected_features_
    assert spec.categorical_output_idx == tuple(
        i for i, name in enumerate(spec.output_names) if name in funnel.categorical_features_
    )
    assert spec.clip_bounds
    assert spec.cat_remap
    assert tuple(pos for pos, _ in spec.cat_remap) == spec.categorical_output_idx
    assert all(pos not in spec.categorical_output_idx for pos, _, _ in spec.clip_bounds)

    X_probe = split.val.X.copy()
    # Inject extreme values and unseen category code on probe rows.
    for pos, orig_j in enumerate(spec.final_idx):
        if pos in spec.categorical_output_idx:
            X_probe[0, orig_j] = np.float32(999.0)
            X_probe[1, orig_j] = np.float32(np.nan)
        else:
            X_probe[0, orig_j] = np.float32(1e6)
            X_probe[1, orig_j] = np.float32(-1e6)
            X_probe[2, orig_j] = np.float32(np.nan)
            X_probe[3, orig_j] = np.float32(np.inf)
            X_probe[4, orig_j] = np.float32(-np.inf)
    probe_seg = replace(split.val, X=X_probe)
    got = funnel.transform(probe_seg).X
    expected = _apply_spec(X_probe, spec)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, expected)
    for pos in spec.categorical_output_idx:
        assert np.isnan(got[0, pos])
        assert np.isnan(got[1, pos])
    for pos in range(len(spec.output_names)):
        if pos not in spec.categorical_output_idx:
            assert np.isnan(got[3, pos])
            assert np.isnan(got[4, pos])


def test_branch_emptiness_safety_numeric_empty_cat_survives() -> None:
    ds = _dataset(num_constant=True, include_cat=True)
    split = _split(ds)
    funnel = FeatureFunnel(_cfg()).fit(split, ds, enforce_min_features=False)
    by_stage = {r.stage: r for r in funnel.reports_}
    assert by_stage["f2_num"].n_out == 0
    for name in ("f3_num", "f4_num_spearman", "f4_num_dcor", "f4_num_cluster"):
        assert (by_stage[name].n_in, by_stage[name].n_out) == (0, 0)
        assert by_stage[name].notes == ("skipped: no features left",)
    assert by_stage["f1_cat"].n_out >= 1
    assert by_stage["f5_cross_su"].notes == ("single branch active",)
    assert funnel.numeric_features_ == ()
    assert len(funnel.categorical_features_) >= 1
    assert funnel.selected_features_ == funnel.categorical_features_
    spec = funnel.preprocessor_spec()
    np.testing.assert_array_equal(funnel.transform(split.val).X, _apply_spec(split.val.X, spec))


def test_branch_emptiness_safety_cat_empty_num_survives() -> None:
    ds = _dataset(cat_constant=True, include_num=True)
    split = _split(ds)
    funnel = FeatureFunnel(_cfg()).fit(split, ds, enforce_min_features=False)
    by_stage = {r.stage: r for r in funnel.reports_}
    assert by_stage["f1_cat"].n_out == 0
    for name in ("f2_cat", "f3_cat", "f4_cat_dedup"):
        assert (by_stage[name].n_in, by_stage[name].n_out) == (0, 0)
        assert by_stage[name].notes == ("skipped: no features left",)
    assert by_stage["f4_num_cluster"].n_out >= 1
    assert by_stage["f5_cross_su"].notes == ("single branch active",)
    assert funnel.categorical_features_ == ()
    assert len(funnel.numeric_features_) >= 1
    assert funnel.selected_features_ == funnel.numeric_features_


def test_both_branches_empty_skips_merged_stages() -> None:
    ds = _dataset(num_constant=True, cat_constant=True)
    split = _split(ds)
    funnel = FeatureFunnel(_cfg()).fit(split, ds, enforce_min_features=False)
    assert funnel.selected_features_ == ()
    assert funnel.numeric_features_ == ()
    assert funnel.categorical_features_ == ()
    assert len(funnel.reports_) == 14
    by_stage = {r.stage: r for r in funnel.reports_}
    for name in ("f5_cross_su", "f5_regime_synergy", "f6_jmi"):
        assert (by_stage[name].n_in, by_stage[name].n_out) == (0, 0)
        assert by_stage[name].notes == ("skipped: no features left",)
    out = funnel.transform(split.val)
    assert out.X.shape == (len(split.val.X), 0)
    assert out.X.dtype == np.float32
    spec = funnel.preprocessor_spec()
    assert spec.final_idx == () and spec.output_names == () and spec.categorical_output_idx == ()


def test_min_features_validation_checkpoints_and_selected_json(tmp_path) -> None:
    ds = _dataset()
    split = _split(ds)
    # Validate #1: initial features < min_features
    with pytest.raises(FeatureSelectionError, match="initial dataset has 8 features"):
        FeatureFunnel(_cfg(min_features=20)).fit(split, ds)

    # Validate #1 in 01_data stage
    tiny_p = tmp_path / "tiny_feat.parquet"
    tiny_l = tmp_path / "tiny_lab.parquet"
    pl.DataFrame(
        {
            "timestamp": [f"2024-01-01T00:{i:02d}:00" for i in range(60)],
            "Close": [100.0 + 0.1 * i for i in range(60)],
            "f0": [float(i) for i in range(60)],
        }
    ).with_columns(pl.col("timestamp").str.to_datetime()).write_parquet(tiny_p)
    pl.DataFrame(
        {
            "timestamp": [f"2024-01-01T00:{i:02d}:00" for i in range(60)],
            "target": [i % 2 for i in range(60)],
        }
    ).with_columns(pl.col("timestamp").str.to_datetime()).write_parquet(tiny_l)
    data_cfg = PipelineConfig(
        data=DataConfig(features_path=tiny_p, labels_path=tiny_l),
        labels=LabelsConfig(selected="target"),
        split=SplitConfig(horizon_h=H),
        features=_cfg(min_features=20),
    )
    with pytest.raises(
        FeatureSelectionError, match="01_data: dataset has 2 features < features.min_features=20"
    ):
        run_data_stage(RunContext(cfg=data_cfg, out=tmp_path / "data_fail"))

    # Validate #2: selected < min_features after reports are written
    pipe_cfg = PipelineConfig(
        data=DataConfig(features_path=tmp_path / "dummy.parquet"),
        split=SplitConfig(horizon_h=H),
        features=_cfg(min_features=8),
    )
    with pytest.raises(FeatureSelectionError, match="selected .* < min_features=8"):
        run_features_stage(RunContext(cfg=pipe_cfg, out=tmp_path / "feat_fail"), ds, split)
    report_path = tmp_path / "feat_fail" / "02_features" / "01_funnel_report.json"
    selected_path = tmp_path / "feat_fail" / "02_features" / "02_selected_features.json"
    assert report_path.is_file()
    assert selected_path.is_file()
    payload = json.loads(selected_path.read_text(encoding="utf-8"))
    assert set(payload) == {"selected_features", "numeric_features", "categorical_features"}
    assert len(json.loads(report_path.read_text(encoding="utf-8"))) == 14


def test_context_wiring_and_guards(monkeypatch: pytest.MonkeyPatch, fitted) -> None:
    seen: list[tuple[str, int, FitContext]] = []
    orig = BaseFeatureFilter.fit

    def spy(self: BaseFeatureFilter, X, y, ctx):  # type: ignore[no-untyped-def]
        seen.append((self.name, len(X), ctx))
        return orig(self, X, y, ctx)

    monkeypatch.setattr(BaseFeatureFilter, "fit", spy)
    ds = _dataset()
    split = _split(ds)
    FeatureFunnel(_cfg()).fit(split, ds)
    n_train = len(split.train.X)
    assert all(n == n_train for _, n, _ in seen)
    by_name = {name: ctx for name, _, ctx in seen}
    assert by_name["f4_num_spearman"].icir_scores
    assert by_name["f4_num_spearman"].rank_ic_scores
    assert any(by_name["f5_cross_su"].is_categorical)
    assert not all(by_name["f5_cross_su"].is_categorical)

    funnel, split_f, ds_f = fitted
    with pytest.raises(InvalidDataError):
        FeatureFunnel(_cfg()).fit(split_f, replace(ds_f, task_type=TaskType.UNSUPERVISED))
    with pytest.raises(InvalidDataError):
        FeatureFunnel(_cfg()).fit(replace(split_f, train=replace(split_f.train, y=None)), ds_f)
    bad_idx = split_f.train.index.copy()
    bad_idx[[0, 1]] = bad_idx[[1, 0]]
    with pytest.raises(DataLeakageError):
        FeatureFunnel(_cfg()).fit(
            replace(split_f, train=replace(split_f.train, index=bad_idx)), ds_f
        )
    val_idx = split_f.val.index.copy()
    val_idx[0] = split_f.train.index[-1]
    with pytest.raises(DataLeakageError):
        FeatureFunnel(_cfg()).fit(replace(split_f, val=replace(split_f.val, index=val_idx)), ds_f)
    with pytest.raises(FeatureSelectionError):
        FeatureFunnel(_cfg()).transform(split_f.val)
    with pytest.raises(FeatureSelectionError):
        FeatureFunnel(_cfg()).preprocessor_spec()
    with pytest.raises(FeatureSelectionError):
        FeatureFunnel(_cfg()).validate_min_features()
    with pytest.raises(FeatureSelectionError):
        funnel.transform(replace(split_f.val, X=split_f.val.X[:, :2]))


def test_refit_and_progress_logging(capsys: pytest.CaptureFixture[str]) -> None:
    ds = _dataset()
    split = _split(ds)
    funnel = FeatureFunnel(_cfg()).fit(split, ds)
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("[02_features] ")]
    assert len(lines) == 14
    for line, rep in zip(lines, funnel.reports_):
        assert rep.stage in line
        assert f"{rep.n_in} -> {rep.n_out}" in line

    empty = _dataset(num_constant=True, cat_constant=True)
    funnel.fit(_split(empty), empty, enforce_min_features=False)
    assert funnel.selected_features_ == ()
    assert funnel.numeric_features_ == ()
    assert funnel.categorical_features_ == ()
    assert len(funnel.reports_) == 14
