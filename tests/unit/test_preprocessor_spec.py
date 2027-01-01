"""FeatureFunnel.preprocessor_spec() reproduces funnel.transform exactly."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from test_funnel import _cfg, _dataset, _split

from quantautoml.common.types import PreprocessorSpec
from quantautoml.features import FeatureFunnel


def apply_spec_numpy(spec: PreprocessorSpec, X: np.ndarray) -> np.ndarray:
    """Reference implementation of the v1.9 preprocessing semantics (test-only)."""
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
    return out.astype(np.float32, copy=False)


def dirty(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Inject +/-inf and NaN into every column of a copy of X."""
    rng = np.random.default_rng(seed)
    out = X.copy()
    mask = rng.random(out.shape)
    out[mask < 0.02] = np.inf
    out[(mask >= 0.02) & (mask < 0.04)] = -np.inf
    out[(mask >= 0.04) & (mask < 0.07)] = np.nan
    return out


@pytest.fixture(scope="module")
def fitted():
    ds = _dataset()
    split = _split(ds)
    return FeatureFunnel(_cfg()).fit(split, ds), split


def test_spec_reproduces_funnel_transform_on_clean_data(fitted) -> None:
    funnel, split = fitted
    spec = funnel.preprocessor_spec()
    assert spec.n_in == split.val.X.shape[1]
    assert spec.output_names == funnel.selected_features_
    expected = funnel.transform(split.val).X
    assert np.array_equal(apply_spec_numpy(spec, split.val.X), expected, equal_nan=True)


def test_spec_reproduces_funnel_transform_with_inf_nan(fitted) -> None:
    funnel, split = fitted
    spec = funnel.preprocessor_spec()
    X = dirty(split.val.X)
    expected = funnel.transform(replace(split.val, X=X)).X
    assert np.array_equal(apply_spec_numpy(spec, X), expected, equal_nan=True)


def test_spec_before_fit_raises() -> None:
    from quantautoml.common.exceptions import FeatureSelectionError

    with pytest.raises(FeatureSelectionError):
        FeatureFunnel(_cfg()).preprocessor_spec()


def test_spec_reproduces_funnel_transform_with_clip_cat_remap_inf_and_unseen() -> None:
    ds = _dataset()
    split = _split(ds)
    funnel = FeatureFunnel(_cfg(winsorize_quantiles=(0.05, 0.95))).fit(split, ds)
    spec = funnel.preprocessor_spec()
    assert spec.clip_bounds and spec.cat_remap
    X = dirty(split.val.X, seed=5)
    for pos, orig_j in enumerate(spec.final_idx):
        if pos in spec.categorical_output_idx:
            X[0, orig_j] = np.float32(999.0)
        else:
            X[0, orig_j] = np.float32(1e6)
            X[1, orig_j] = np.float32(-1e6)
    expected = funnel.transform(replace(split.val, X=X)).X
    got = apply_spec_numpy(spec, X)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    finite = ~np.isnan(expected)
    np.testing.assert_allclose(got[finite], expected[finite], atol=0.0)


def test_empty_selection_spec_has_no_output() -> None:
    ds = _dataset(num_constant=True, cat_constant=True)
    funnel = FeatureFunnel(_cfg()).fit(_split(ds), ds, enforce_min_features=False)
    spec = funnel.preprocessor_spec()
    assert spec.final_idx == () and spec.output_names == ()
