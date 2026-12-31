"""Unit tests for Milestone 1: Barrier-Regime Debiased MI-IR & Dual-Gate Feature Funnel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import FeaturesConfig
from quantautoml.common.types import Dataset, IngestionReport, Segment, SplitMode, SplitReport, SplitResult, TaskType
from quantautoml.features.base import FitContext
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.features.funnel_8.barrier_regime import score_barrier_regime_features
from quantautoml.features.funnel_8.collinearity import FastNonlinearCollinearityFilter
from quantautoml.features.funnel_8.ic_stability import ICStabilityFilter
from quantautoml.features.funnel_8.jmi import JMIFeatureSelector
from quantautoml.packaging.preprocessor import build_preprocessor_onnx, run_preprocessor_onnx


def _make_symmetric_regime_dataset(
    n: int = 2400, n_noise: int = 50, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], tuple[str, ...]]:
    """Create 5-class data with:
    - x_dir: strong directional signal (correlates with fwd_ret_5 & signed y)
    - x_reg: symmetric volatility/session driver (IC(fwd_ret_5) ~ 0, drives P(|y|=2) and P(y=0))
    - x_reg_dup: noisy duplicate of x_reg (dCor > 0.90) with slightly lower regime MI
    - x_glitch: pure noise except 1 single window spike
    - n_noise white-noise columns
    """
    rng = np.random.default_rng(seed)
    x_dir = rng.normal(size=n).astype(np.float32)
    x_reg = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    x_reg_dup = (x_reg + rng.normal(0.0, 0.08, size=n)).astype(np.float32)
    x_glitch = rng.normal(size=n).astype(np.float32)
    noise = rng.normal(size=(n, n_noise)).astype(np.float32)

    # Signed return driven ONLY by x_dir + symmetric noise scaled by x_reg
    fwd5 = (0.35 * x_dir + (0.2 + 1.2 * x_reg) * rng.normal(size=n)).astype(np.float32)
    fwd1 = (0.40 * x_dir + 0.5 * rng.normal(size=n)).astype(np.float32)
    fwd10 = (0.25 * x_dir + 0.8 * rng.normal(size=n)).astype(np.float32)

    # 5-class label in 0..4 (representing -2, -1, 0, +1, +2):
    # High x_reg -> high P(y in {0, 2, 4}), low x_reg -> high P(y in {1, 3})
    y = np.empty(n, dtype=np.int32)
    u = rng.uniform(0.0, 1.0, size=n)
    p_dir_pos = 1.0 / (1.0 + np.exp(-1.2 * x_dir))
    is_pos = rng.uniform(0.0, 1.0, size=n) < p_dir_pos
    for i in range(n):
        v = float(x_reg[i])
        p_tail = 0.04 + 0.36 * v  # P(|y|=2) jumps from 4% to 40%
        p_sl = 0.12 + 0.30 * v  # P(y=0) jumps from 12% to 42%
        if u[i] < p_tail:
            y[i] = 4 if is_pos[i] else 0
        elif u[i] < p_tail + p_sl:
            y[i] = 2
        else:
            y[i] = 3 if is_pos[i] else 1

    # Single-window glitch: in window 0 (first 63 rows) correlate perfectly with |y-2|
    x_glitch[:63] = np.abs(y[:63] - 2).astype(np.float32) * 5.0

    X = np.column_stack([x_dir, x_reg, x_reg_dup, x_glitch, noise]).astype(np.float32)
    names = ("x_dir", "x_reg", "x_reg_dup", "x_glitch") + tuple(
        f"noise_{k}" for k in range(n_noise)
    )
    labels_aux = {"fwd_ret_1": fwd1, "fwd_ret_5": fwd5, "fwd_ret_10": fwd10}
    return X, y, labels_aux, names


def _base_cfg(**overrides: object) -> FeaturesConfig:
    defaults: dict[str, object] = {
        "ic_horizons": {1: "fwd_ret_1", 5: "fwd_ret_5", 10: "fwd_ret_10"},
        "target_horizon": 5,
        "min_features": 1,
        "icir_min": 0.30,
        "fdr_alpha": 0.05,
        "rolling_window": 63,
        "dcor_threshold": 0.85,
        "max_features_ratio": 0.75,
        "regime_max_ratio": 0.30,
        "regime_mi_ir_min": 0.5,
        "regime_f3_max_ratio": None,
        "gbdt_mix_models": ["lightgbm"],
        "gbdt_mix_top_ratio_per_model": 1.0,
        "gbdt_mix_n_estimators": 20,
    }
    defaults.update(overrides)
    return FeaturesConfig(**defaults)  # type: ignore[arg-type]


def test_features_config_regime_defaults_and_validation() -> None:
    cfg = FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5)
    assert cfg.regime_max_ratio == pytest.approx(0.05)
    assert cfg.regime_f3_max_ratio == pytest.approx(0.25)
    assert cfg.regime_mi_ir_min == pytest.approx(0.5)
    with pytest.raises(ValidationError):
        FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5, regime_max_ratio=-0.1)
    with pytest.raises(ValidationError):
        FeaturesConfig(
            ic_horizons={5: "fwd_ret_5"},
            target_horizon=5,
            max_features_ratio=0.15,
            regime_max_ratio=0.20,
        )
    with pytest.raises(ValidationError):
        FeaturesConfig(ic_horizons={5: "fwd_ret_5"}, target_horizon=5, regime_mi_ir_min=-0.1)


def test_barrier_regime_rescues_symmetric_driver_and_rejects_noise_and_glitch() -> None:
    X, y, _, names = _make_symmetric_regime_dataset(n=2400, n_noise=50, seed=11)
    res = score_barrier_regime_features(
        X,
        y,
        n_classes=5,
        rolling_window=63,
        fdr_alpha=0.05,
        mi_ir_min=0.5,
    )
    # x_reg (idx 1) and x_reg_dup (idx 2) must pass both BH-FDR and Debiased MI-IR
    assert res.passed_mask[1]
    assert res.passed_mask[2]
    assert res.mi_ir[1] > 1.0
    # Single-window glitch (idx 3) must be rejected by Debiased Rolling MI-IR
    assert not res.passed_mask[3]
    # White-noise columns (idx 4..53): debiased MI-IR centered near 0 (not inflated to ~3.0)
    noise_mi_ir = res.mi_ir[4:]
    assert float(np.mean(noise_mi_ir)) < 0.3
    assert int(res.passed_mask[4:].sum()) <= 1


def test_barrier_regime_handles_nans_unlabeled_and_3class() -> None:
    X, y, _, _ = _make_symmetric_regime_dataset(n=1500, n_noise=5, seed=19)
    X_nan = X.copy()
    X_nan[::4, 1] = np.nan
    X_nan[::15, 1] = np.inf
    y_unlab = y.copy()
    y_unlab[::20] = -1  # UNLABELED

    res = score_barrier_regime_features(
        X_nan, y_unlab, n_classes=5, rolling_window=63, fdr_alpha=0.05, mi_ir_min=0.5
    )
    assert res.passed_mask[1]

    # 3-class odd (C=3 -> z in {0, 1})
    y3 = np.where(y == 2, 1, np.where(y < 2, 0, 2)).astype(np.int32)
    res3 = score_barrier_regime_features(
        X, y3, n_classes=3, rolling_window=63, fdr_alpha=0.05, mi_ir_min=0.5
    )
    assert res3.passed_mask.shape == (X.shape[1],)

    # Degenerate constant y -> nothing passes
    y_const = np.full(len(y), 2, dtype=np.int32)
    res_deg = score_barrier_regime_features(
        X, y_const, n_classes=5, rolling_window=63, fdr_alpha=0.05, mi_ir_min=0.5
    )
    assert not res_deg.passed_mask.any()


def test_f3_dual_gate_rescues_regime_only_and_respects_disable() -> None:
    X, y, labels_aux, names = _make_symmetric_regime_dataset(n=2000, n_noise=10, seed=23)
    ctx = FitContext(
        feature_names=names,
        labels_aux=labels_aux,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        n_classes=5,
    )

    # Disabled (regime_max_ratio=0.0): x_reg is dropped by directional F3
    f3_off = ICStabilityFilter(_base_cfg(regime_max_ratio=0.0)).fit(X, y, ctx)
    assert "x_dir" in f3_off.output_names_
    assert "x_reg" not in f3_off.output_names_
    assert f3_off.regime_only_features_ == ()

    # Enabled: x_reg is rescued and tagged as regime_only_features_
    f3_on = ICStabilityFilter(_base_cfg(regime_max_ratio=0.30)).fit(X, y, ctx)
    assert "x_dir" in f3_on.output_names_
    assert "x_reg" in f3_on.output_names_
    assert "x_reg" in f3_on.regime_only_features_
    assert "x_dir" not in f3_on.regime_only_features_
    assert f3_on.regime_mi_["x_reg"] > f3_on.regime_mi_["x_reg_dup"]


def test_f3_regime_top_k_caps_rescued_features_by_mi_ir_and_mi() -> None:
    rng = np.random.default_rng(77)
    n = 2000
    y = rng.choice(np.array([0, 1, 2, 3, 4], dtype=np.int32), size=n)
    signed = (y - 2).astype(np.float64)
    abs_mag = np.abs(signed)

    x_dir = signed + rng.normal(0.0, 0.5, size=n)
    # 4 non-directional regime features with decreasing signal-to-noise (all symmetric -> ~0 directional IC)
    x_r1 = abs_mag + rng.normal(0.0, 0.15, size=n)
    x_r2 = abs_mag + rng.normal(0.0, 0.45, size=n)
    x_r3 = abs_mag + rng.normal(0.0, 0.85, size=n)
    x_r4 = abs_mag + rng.normal(0.0, 1.25, size=n)
    X = np.column_stack([x_dir, x_r4, x_r2, x_r1, x_r3]).astype(np.float32)
    names = ("x_dir", "x_r4", "x_r2", "x_r1", "x_r3")
    labels_aux = {
        "fwd_ret_1": (0.01 * signed + rng.normal(0.0, 0.005, size=n)).astype(np.float32),
        "fwd_ret_5": (0.008 * signed + rng.normal(0.0, 0.006, size=n)).astype(np.float32),
        "fwd_ret_10": (0.006 * signed + rng.normal(0.0, 0.007, size=n)).astype(np.float32),
    }
    ctx = FitContext(
        feature_names=names,
        labels_aux=labels_aux,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        n_classes=5,
    )

    # Unlimited (None): all 4 regime features rescued alongside x_dir
    f3_unlim = ICStabilityFilter(
        _base_cfg(regime_max_ratio=0.50, max_features_ratio=0.80, regime_f3_max_ratio=None)
    ).fit(X, y, ctx)
    assert "x_dir" in f3_unlim.output_names_
    assert len(f3_unlim.regime_only_features_) == 4

    # Capped at top-2 (0.40 * 5 = 2): keeps x_dir + top-2 strongest regime features (x_r1, x_r2)
    f3_top2 = ICStabilityFilter(
        _base_cfg(regime_max_ratio=0.50, max_features_ratio=0.80, regime_f3_max_ratio=0.40)
    ).fit(X, y, ctx)
    assert "x_dir" in f3_top2.output_names_
    assert f3_top2.regime_only_features_ == ("x_r2", "x_r1")
    assert set(f3_top2.output_names_) == {"x_dir", "x_r1", "x_r2"}
    assert "regime_f3_max_ratio" in f3_top2.report_.dropped["x_r3"]
    assert "regime_f3_max_ratio" in f3_top2.report_.dropped["x_r4"]
    assert any("capped at 2" in note for note in f3_top2.report_.notes)

    # Capped at 0.0: rescues 0 non-directional features while keeping directional track
    f3_zero = ICStabilityFilter(
        _base_cfg(regime_max_ratio=0.50, max_features_ratio=0.80, regime_f3_max_ratio=0.0)
    ).fit(X, y, ctx)
    assert f3_zero.output_names_ == ("x_dir",)
    assert f3_zero.regime_only_features_ == ()
    assert any("capped at 0" in note for note in f3_zero.report_.notes)


def test_f4_rank_pct_priority_keeps_stronger_regime_feature() -> None:
    X, y, labels_aux, names = _make_symmetric_regime_dataset(n=1500, n_noise=0, seed=31)
    # Put x_reg_dup BEFORE x_reg so tie-breaking favors dup unless MI_z priority works
    X_sub = np.column_stack([X[:, 0], X[:, 2], X[:, 1]]).astype(np.float32)
    sub_names = ("x_dir", "x_reg_dup", "x_reg")
    ctx = FitContext(
        feature_names=sub_names,
        labels_aux=labels_aux,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        n_classes=5,
        regime_only_features=("x_reg_dup", "x_reg"),
        regime_mi_scores={"x_dir": 0.001, "x_reg_dup": 0.05, "x_reg": 0.12},
    )
    f4 = FastNonlinearCollinearityFilter(_base_cfg(dcor_threshold=0.80)).fit(X_sub, y, ctx)
    assert "x_dir" in f4.output_names_
    assert "x_reg" in f4.output_names_
    assert "x_reg_dup" not in f4.output_names_


def test_f8_jmi_enforces_regime_quota_from_step0_and_handles_all_regime_pool() -> None:
    X, y, labels_aux, _ = _make_symmetric_regime_dataset(n=1200, n_noise=0, seed=41)
    # 3 regime_only features (high marginal MI with y) + 1 directional feature
    X_pool = np.column_stack([X[:, 1], X[:, 2], X[:, 1] * 2.0, X[:, 0]]).astype(np.float32)
    names = ("reg_a", "reg_b", "reg_c", "x_dir")

    # target_k=1 (0.25 * 4 = 1) -> B_reg = min(budget, max(0, 1 - 1)) = 0 -> must pick x_dir at order[0]
    ctx = FitContext(
        feature_names=names,
        labels_aux=labels_aux,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        n_classes=5,
        regime_only_features=("reg_a", "reg_b", "reg_c"),
        n_initial_features=4,
    )
    f8_one = JMIFeatureSelector(
        _base_cfg(min_features=1, max_features_ratio=0.25, regime_max_ratio=0.20)
    ).fit(X_pool, y, ctx)
    assert f8_one.output_names_ == ("x_dir",)

    # All-regime pool with budget=2 (0.50 * 4 = 2) and target_k=4 -> stops cleanly at 2 without ValueError
    ctx_all_reg = FitContext(
        feature_names=("reg_a", "reg_b", "reg_c"),
        labels_aux=labels_aux,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        n_classes=5,
        regime_only_features=("reg_a", "reg_b", "reg_c"),
        n_initial_features=4,
    )
    f8_cap = JMIFeatureSelector(
        _base_cfg(min_features=1, max_features_ratio=1.0, regime_max_ratio=0.50)
    ).fit(X_pool[:, :3], y, ctx_all_reg)
    assert len(f8_cap.output_names_) == 2
    assert any("regime_max_ratio" in reason for reason in f8_cap.report_.dropped.values())


def test_feature_funnel_end_to_end_preserves_8_stages_and_onnx_parity(tmp_path: Path) -> None:
    X, y, labels_aux, names = _make_symmetric_regime_dataset(n=2000, n_noise=8, seed=53)
    ts = np.datetime64("2024-01-01T09:00:00", "us") + np.arange(len(y)).astype("timedelta64[m]") * 5
    idx = np.arange(len(y), dtype=np.int64)
    train_seg = Segment(X=X[:1600], y=y[:1600], labels_aux={k: v[:1600] for k, v in labels_aux.items()}, timestamps=ts[:1600], index=idx[:1600])
    val_seg = Segment(X=X[1650:1800], y=y[1650:1800], labels_aux={k: v[1650:1800] for k, v in labels_aux.items()}, timestamps=ts[1650:1800], index=idx[1650:1800])
    oos_seg = Segment(X=X[1850:], y=y[1850:], labels_aux={k: v[1850:] for k, v in labels_aux.items()}, timestamps=ts[1850:], index=idx[1850:])

    report = IngestionReport(
        n_feature_rows=len(y), n_label_rows=len(y), n_joined_rows=len(y),
        n_unmatched_dropped=0, n_trailing_label_nan_dropped=0,
        source_timezone="UTC", naive_utc_assumed=False, n_features=X.shape[1],
        n_nan=0, n_inf=0, t_min=str(ts[0]), t_max=str(ts[-1]),
        label_nan_counts={}, max_trailing_nan=0, horizon_h=10,
        timestamp_precision_normalized=False, timestamp_original_time_unit="us",
    )
    ds = Dataset(
        X=X, y=y, labels_aux=labels_aux, timestamps=ts, feature_names=names,
        selected_label="tb5_label", report=report,
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        classes_=np.array([-2, -1, 0, 1, 2]),
    )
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
            n_rows=len(y),
            horizon_h=10,
            segments=(),
            oof_fold_sizes=None,
            warnings=(),
        ),
    )

    funnel = FeatureFunnel(
        _base_cfg(
            min_features=2,
            max_features_ratio=0.75,
            regime_max_ratio=0.30,
            gbdt_mix_n_estimators=20,
        )
    ).fit(split, ds)
    assert len(funnel.reports_) == 9
    for k in range(len(funnel.reports_) - 1):
        assert funnel.reports_[k].n_out == funnel.reports_[k + 1].n_in
    assert "x_dir" in funnel.selected_features_
    assert "x_reg" in funnel.selected_features_
    assert "x_reg_dup" not in funnel.selected_features_

    spec = funnel.preprocessor_spec()
    pre_path = tmp_path / "preprocessor.onnx"
    build_preprocessor_onnx(spec, pre_path)
    np.testing.assert_allclose(
        funnel.transform(val_seg).X,
        run_preprocessor_onnx(pre_path, val_seg.X),
        atol=1e-6,
    )
