"""Shared quantile binning and contingency-table MI used by F6 and F8."""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import numpy as np
import pytest
from sklearn.metrics import mutual_info_score

from quantautoml.features.base._binning import (
    categorical_bin_codes,
    contingency_mi,
    discrete_entropy,
    miller_madow_mi,
    quantile_bin_codes,
    quantile_bin_codes_with_missing,
    symmetric_uncertainty,
)


@pytest.fixture(autouse=True)
def _warnings_are_errors() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def test_contingency_mi_matches_sklearn() -> None:
    rng = np.random.default_rng(1)
    for na, nc in ((10, 2), (100, 3), (7, 5)):
        a = rng.integers(0, na - 2, 3000)  # leaves empty top codes on purpose
        yc = rng.integers(0, nc, 3000)
        yc[a < 2] = 0  # dependence
        got = contingency_mi(a.astype(np.intp), na, yc.astype(np.intp), nc)
        assert got == pytest.approx(float(mutual_info_score(a, yc)), abs=1e-12)
    one = np.zeros(50, dtype=np.intp)
    assert contingency_mi(one, 10, rng.integers(0, 2, 50).astype(np.intp), 2) == 0.0
    assert contingency_mi(np.empty(0, np.intp), 10, np.empty(0, np.intp), 2) == 0.0


def test_contingency_mi_single_class_is_zero() -> None:
    a = np.random.default_rng(2).integers(0, 5, 200).astype(np.intp)
    assert contingency_mi(a, 5, np.zeros(200, dtype=np.intp), 2) == 0.0


@pytest.mark.parametrize("n_bins", [5, 10])
def test_quantile_bin_codes_match_reference(n_bins: int) -> None:
    x = np.random.default_rng(3).normal(size=1000).astype(np.float32)
    codes, nb = quantile_bin_codes(x[:, None], n_bins)
    x64 = x.astype(np.float64)
    edges = np.unique(np.quantile(x64, np.linspace(0, 1, n_bins + 1)[1:-1]))
    np.testing.assert_array_equal(codes[:, 0], np.searchsorted(edges, x64, side="right"))
    assert codes.dtype == np.intp and nb.dtype == np.intp
    assert nb.tolist() == [n_bins] and set(codes[:, 0].tolist()) == set(range(n_bins))


def test_quantile_bin_codes_degenerate_columns() -> None:
    n = 100
    inf_col = np.arange(n, dtype=np.float32)
    inf_col[::4] = np.inf
    nan_col = np.arange(n, dtype=np.float32)
    nan_col[:10] = np.nan
    X = np.column_stack(
        [np.full(n, 2.0), np.full(n, np.nan), inf_col, nan_col, np.repeat([0.0, 1.0], n // 2)]
    ).astype(np.float32)
    codes, nb = quantile_bin_codes(X, 5)
    assert len(set(codes[:, 0].tolist())) == 1  # constant -> one non-empty bin
    np.testing.assert_array_equal(codes[:, 1], 0)  # all-NaN -> all code 0
    assert nb[1] == 1
    # +-inf -> NaN -> Train median of the finite values
    med = float(np.median(inf_col[np.isfinite(inf_col)]))
    filled = np.where(np.isfinite(inf_col), inf_col, med).astype(np.float64)
    edges = np.unique(np.quantile(filled, np.linspace(0, 1, 6)[1:-1]))
    np.testing.assert_array_equal(codes[:, 2], np.searchsorted(edges, filled, side="right"))
    assert len(set(codes[:10, 3].tolist())) == 1  # NaN rows share the median's bin
    assert nb[4] == 3 and len(set(codes[:, 4].tolist())) == 2  # duplicate edges collapse
    assert quantile_bin_codes(np.empty((0, 2), np.float32), 5)[0].shape == (0, 2)


def test_quantile_bin_codes_with_missing_keeps_missing_bin() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0], [np.nan], [np.nan]], dtype=np.float32)
    codes, n_bins = quantile_bin_codes_with_missing(X, n_bins=2)
    assert codes.dtype == np.intp and n_bins.dtype == np.intp
    assert codes[4, 0] == codes[5, 0]
    assert codes[4, 0] == n_bins[0] - 1
    assert codes[0, 0] != codes[4, 0]

    # All-NaN column gets code 0 and n_bins == 1
    all_nan = np.full((3, 1), np.nan, dtype=np.float32)
    c_nan, nb_nan = quantile_bin_codes_with_missing(all_nan, n_bins=4)
    np.testing.assert_array_equal(c_nan[:, 0], 0)
    assert nb_nan[0] == 1


def test_categorical_bin_codes_tail_cap_and_missing() -> None:
    X = np.array([[0.0], [0.0], [1.0], [1.0], [2.0], [3.0], [np.nan]], dtype=np.float32)
    codes, n_bins = categorical_bin_codes(X, max_bins=3)
    assert codes.dtype == np.intp and n_bins.dtype == np.intp
    assert codes[-1, 0] != codes[0, 0]
    assert n_bins[0] <= 4  # up to 3 finite states (incl. OTHER) + MISSING
    # Deterministic tie-break by value ascending: 0 and 1 kept, 2 and 3 folded into OTHER
    assert codes[0, 0] == codes[1, 0]
    assert codes[2, 0] == codes[3, 0]
    assert codes[0, 0] != codes[2, 0]
    assert codes[4, 0] == codes[5, 0] == 2
    assert codes[6, 0] == 3


def test_miller_madow_mi_and_symmetric_uncertainty() -> None:
    a = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.intp)
    b = np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=np.intp)
    assert discrete_entropy(a, 2) == pytest.approx(np.log(2.0), abs=1e-12)
    assert discrete_entropy(np.zeros(4, dtype=np.intp), 2) == 0.0
    assert discrete_entropy(np.empty(0, dtype=np.intp), 2) == 0.0
    assert symmetric_uncertainty(a, 2, b, 2) == pytest.approx(1.0, abs=1e-6)
    assert symmetric_uncertainty(np.zeros(4, dtype=np.intp), 2, np.zeros(4, dtype=np.intp), 2) == 0.0
    assert miller_madow_mi(a, 2, b, 2) < contingency_mi(a, 2, b, 2)
    assert miller_madow_mi(a, 2, b, 2) > 0.0
    assert miller_madow_mi(np.empty(0, dtype=np.intp), 2, np.empty(0, dtype=np.intp), 2) == 0.0
