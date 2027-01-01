"""preprocessor.onnx reproduces FeatureFunnel.transform bit-for-bit (incl. inf/NaN rows)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_funnel import _cfg, _dataset, _split
from test_preprocessor_spec import dirty

from quantautoml.common.types import PreprocessorSpec
from quantautoml.features import FeatureFunnel
from quantautoml.packaging.preprocessor import build_preprocessor_onnx, run_preprocessor_onnx


@pytest.fixture(scope="module")
def fitted():
    ds = _dataset()
    split = _split(ds)
    return FeatureFunnel(_cfg()).fit(split, ds), split


def test_onnx_matches_funnel_transform_clean(fitted, tmp_path: Path) -> None:
    funnel, split = fitted
    path = tmp_path / "preprocessor.onnx"
    build_preprocessor_onnx(funnel.preprocessor_spec(), path)
    out = run_preprocessor_onnx(path, split.val.X)
    expected = funnel.transform(split.val).X
    assert out.dtype == np.float32 and out.shape == expected.shape
    assert np.array_equal(out, expected, equal_nan=True)


def test_onnx_matches_funnel_transform_with_inf_nan(fitted, tmp_path: Path) -> None:
    funnel, split = fitted
    path = tmp_path / "preprocessor.onnx"
    build_preprocessor_onnx(funnel.preprocessor_spec(), path)
    X = dirty(split.val.X, seed=3)
    out = run_preprocessor_onnx(path, X)
    expected = funnel.transform(replace(split.val, X=X)).X
    assert np.array_equal(out, expected, equal_nan=True)


def test_empty_selection_gives_n_by_0(tmp_path: Path) -> None:
    ds = _dataset(num_constant=True, cat_constant=True)
    funnel = FeatureFunnel(_cfg()).fit(_split(ds), ds, enforce_min_features=False)
    path = tmp_path / "preprocessor.onnx"
    build_preprocessor_onnx(funnel.preprocessor_spec(), path)
    out = run_preprocessor_onnx(path, ds.X[:5])
    assert out.shape == (5, 0) and out.dtype == np.float32


def test_single_row_input(fitted, tmp_path: Path) -> None:
    funnel, split = fitted
    path = tmp_path / "preprocessor.onnx"
    build_preprocessor_onnx(funnel.preprocessor_spec(), path)
    out = run_preprocessor_onnx(path, split.val.X[:1])
    assert out.shape[0] == 1


def test_onnx_matches_funnel_transform_with_winsorize_clip_and_nans(tmp_path: Path) -> None:
    ds = _dataset()
    split = _split(ds)
    cfg = _cfg().model_copy(update={"winsorize_quantiles": (0.01, 0.99)})
    funnel = FeatureFunnel(cfg).fit(split, ds)
    spec = funnel.preprocessor_spec()
    assert len(spec.clip_bounds) > 0
    assert len(spec.cat_remap) > 0

    path = tmp_path / "preprocessor_clip.onnx"
    build_preprocessor_onnx(spec, path)
    X_val = dirty(split.val.X, seed=9)
    X_val[0, :] = np.float32(1e12)
    X_val[1, :] = np.float32(-1e12)
    for pos, orig_j in enumerate(spec.final_idx):
        if pos in spec.categorical_output_idx:
            X_val[2, orig_j] = np.float32(999.0)  # unseen category -> NaN
            X_val[3, orig_j] = np.float32(np.nan)
    X_val[4, :] = np.float32(np.inf)
    X_val[5, :] = np.float32(-np.inf)
    out = run_preprocessor_onnx(path, X_val)
    expected = funnel.transform(replace(split.val, X=X_val)).X
    assert out.dtype == np.float32 and out.shape == expected.shape
    np.testing.assert_array_equal(np.isnan(out), np.isnan(expected))
    finite = ~np.isnan(expected)
    np.testing.assert_allclose(out[finite], expected[finite], atol=0.0)


def test_preprocessor_onnx_parity_with_clip_cat_remap_inf_and_unseen(tmp_path: Path) -> None:
    spec = PreprocessorSpec(
        n_in=4,
        final_idx=(0, 2),
        output_names=("num_a", "cat_c"),
        clip_bounds=((0, -1.0, 2.0),),
        cat_remap=((1, (10.0, 20.0)),),
        categorical_output_idx=(1,),
    )
    path = tmp_path / "preprocessor.onnx"
    build_preprocessor_onnx(spec, path)
    X = np.array(
        [
            [-5.0, 9.0, 10.0, 0.0],
            [0.5, 9.0, 20.0, 0.0],
            [9.0, 9.0, 99.0, 0.0],       # unseen cat -> NaN
            [np.inf, 9.0, np.nan, 0.0],  # inf -> NaN, NaN -> NaN
        ],
        dtype=np.float32,
    )
    out = run_preprocessor_onnx(path, X)
    expected = np.array(
        [[-1.0, 0.0], [0.5, 1.0], [2.0, np.nan], [np.nan, np.nan]],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(np.isnan(out), np.isnan(expected))
    finite = ~np.isnan(expected)
    np.testing.assert_allclose(out[finite], expected[finite], atol=0.0)


def test_preprocessor_onnx_single_output_cat_remap_uses_no_invalid_concat(tmp_path: Path) -> None:
    spec = PreprocessorSpec(
        n_in=3,
        final_idx=(1,),
        output_names=("cat_only",),
        cat_remap=((0, (-2.0, 5.0)),),
        categorical_output_idx=(0,),
    )
    path = tmp_path / "single_cat.onnx"
    build_preprocessor_onnx(spec, path)
    X = np.array(
        [[0.0, -2.0, 0.0], [0.0, 5.0, 0.0], [0.0, 7.0, 0.0], [0.0, -np.inf, 0.0]],
        dtype=np.float32,
    )
    out = run_preprocessor_onnx(path, X)
    expected = np.array([[0.0], [1.0], [np.nan], [np.nan]], dtype=np.float32)
    assert out.shape == (4, 1) and out.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(out), np.isnan(expected))
    finite = ~np.isnan(expected)
    np.testing.assert_allclose(out[finite], expected[finite], atol=0.0)


def test_preprocessor_onnx_single_output_numeric_clip(tmp_path: Path) -> None:
    spec = PreprocessorSpec(
        n_in=2,
        final_idx=(1,),
        output_names=("num_only",),
        clip_bounds=((0, 0.0, 1.5),),
    )
    path = tmp_path / "single_num.onnx"
    build_preprocessor_onnx(spec, path)
    X = np.array([[0.0, -3.0], [0.0, 1.0], [0.0, 4.0], [0.0, np.nan]], dtype=np.float32)
    out = run_preprocessor_onnx(path, X)
    expected = np.array([[0.0], [1.0], [1.5], [np.nan]], dtype=np.float32)
    assert out.shape == (4, 1) and out.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(out), np.isnan(expected))
    finite = ~np.isnan(expected)
    np.testing.assert_allclose(out[finite], expected[finite], atol=0.0)
