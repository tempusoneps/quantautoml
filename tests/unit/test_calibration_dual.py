"""Unit tests for Task 4: ECE-guarded TemperatureCalibrator & prior-power class decoder."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import EnsembleConfig
from quantautoml.common.types import TaskType
from quantautoml.ensemble.calibration import (
    TemperatureCalibrator,
    tune_prior_power_multipliers,
)
from quantautoml.metrics.classification import calc_classification_metrics


def test_ensemble_config_class_multiplier_defaults_and_validation() -> None:
    cfg = EnsembleConfig()
    assert cfg.tune_class_multipliers is True
    assert cfg.max_accuracy_drop == pytest.approx(0.02)
    with pytest.raises(ValidationError):
        EnsembleConfig(max_accuracy_drop=-0.01)
    with pytest.raises(ValidationError):
        EnsembleConfig(max_accuracy_drop=0.25)


def test_temperature_calibrator_ece_guard_blocks_degrading_sharpening() -> None:
    rng = np.random.default_rng(7)
    n = 1500
    # Construct probabilities that are already well-calibrated on top-class confidence
    # (uncalibrated_ece < 0.04) but where NLL pushes T < 1.0 and would degrade ECE > 0.05.
    y = rng.choice(5, size=n, p=[0.06, 0.29, 0.30, 0.29, 0.06]).astype(np.int32)
    probs = np.zeros((n, 5), dtype=np.float32)
    for i in range(n):
        base = np.array([0.04, 0.24, 0.24, 0.24, 0.04], dtype=np.float32)
        base[y[i]] += 0.20
        base += rng.uniform(0.0, 0.02, size=5).astype(np.float32)
        probs[i] = base / base.sum()

    cal_unguarded = TemperatureCalibrator(
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        random_state=42,
        max_ece_threshold=None,
    ).fit(probs, y)
    cal_guarded = TemperatureCalibrator(
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        random_state=42,
        max_ece_threshold=0.05,
    ).fit(probs, y)

    res_u = cal_unguarded.get_result()
    res_g = cal_guarded.get_result()
    assert res_g.rank_ic_preserved is True
    # Guard ensures ECE never degrades beyond max(uncalibrated_ece, 0.05)
    assert res_g.calibrated_ece <= max(res_g.uncalibrated_ece, 0.05) + 1e-6
    assert res_g.calibrated_ece <= res_u.calibrated_ece + 1e-6


def test_temperature_calibrator_masks_unlabeled_rows() -> None:
    rng = np.random.default_rng(11)
    probs = rng.dirichlet([1.0, 2.0, 2.0, 2.0, 1.0], size=200).astype(np.float32)
    y = rng.integers(0, 5, size=200, dtype=np.int32)
    y[::10] = -1
    cal = TemperatureCalibrator(
        task_type=TaskType.MULTICLASS_CLASSIFICATION, max_ece_threshold=0.05
    ).fit(probs, y)
    assert cal.get_result().temperature > 0.0


def test_tune_prior_power_multipliers_recovers_tail_recall_without_distorting_probs() -> None:
    rng = np.random.default_rng(21)
    n = 2000
    priors = np.array([0.06, 0.29, 0.30, 0.29, 0.06])
    y_train = rng.choice(5, size=4000, p=priors).astype(np.int32)
    y_cal = rng.choice(5, size=n, p=priors).astype(np.int32)

    # Realistic model probabilities: tails peak at ~0.22 (3.5x prior) when true, still < 0.30
    probs = np.tile(priors.astype(np.float32), (n, 1))
    for i in range(n):
        c = int(y_cal[i])
        if c in (0, 4):
            probs[i, c] = 0.22
            probs[i, 2] = 0.28
        else:
            probs[i, c] += 0.12
        probs[i] += rng.uniform(0.0, 0.02, size=5).astype(np.float32)
        probs[i] /= probs[i].sum()

    # Raw argmax misses tails completely
    raw_m = calc_classification_metrics(y_cal, probs)
    assert raw_m.per_class[0].recall == 0.0 and raw_m.per_class[4].recall == 0.0

    mults, beta = tune_prior_power_multipliers(
        probs, y_cal, y_train, max_accuracy_drop=0.05
    )
    assert beta > 0.0
    assert len(mults) == 5
    assert max(mults) == pytest.approx(1.0)
    assert mults[0] > mults[2] and mults[4] > mults[2]

    # Decoded predictions recover tail recall & Macro-F1 / Balanced Accuracy
    dec_pred = np.argmax(probs * np.asarray(mults, dtype=np.float32)[np.newaxis, :], axis=1)
    tail0_recall = float(np.mean(dec_pred[y_cal == 0] == 0))
    tail4_recall = float(np.mean(dec_pred[y_cal == 4] == 4))
    assert tail0_recall > 0.3
    assert tail4_recall > 0.3


def test_ece_guard_blocks_sharpening_even_when_cal_ece_below_threshold() -> None:
    """Reproduces dec15_02 bug: raw_ece < 0.05 and T < 1 pushes cal_ece slightly higher (still < 0.05)."""
    n = 2000
    y = np.tile(np.arange(5, dtype=np.int32), n // 5)
    probs = np.zeros((n, 5), dtype=np.float32)
    # Exactly 40% top-1 accuracy with constant max_prob = 0.40 -> raw_ece == 0.00!
    # On wrong rows, true class has low prob (0.05) and wrong top class has 0.40, while on
    # correct rows true class has 0.40 and 4 others 0.15 -> NLL sharpens T < 1 slightly,
    # pushing top-1 confidence to ~0.43 (0.00 < cal_ece ~ 0.03 < 0.05).
    for i in range(n):
        c = int(y[i])
        if i % 5 < 2:  # 40% correct
            p = np.full(5, 0.15, dtype=np.float32)
            p[c] = 0.40
        else:  # 60% wrong, runner-up prob mild -> NLL gently sharpens T < 1 (0 < cal_ece < 0.05)
            p = np.full(5, (0.60 - 0.158) / 3.0, dtype=np.float32)
            p[(c + 1) % 5] = 0.40
            p[c] = 0.158
        probs[i] = p

    # Verify unguarded NLL really chooses T < 1 and degrades ECE while staying < 0.05
    cal_u = TemperatureCalibrator(
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        max_ece_threshold=None,
    ).fit(probs, y)
    res_u = cal_u.get_result()
    assert res_u.temperature < 1.0
    assert res_u.uncalibrated_ece < res_u.calibrated_ece < 0.05

    cal_g = TemperatureCalibrator(
        task_type=TaskType.MULTICLASS_CLASSIFICATION,
        max_ece_threshold=0.05,
    ).fit(probs, y)
    res_g = cal_g.get_result()
    assert res_g.calibrated_ece <= res_g.uncalibrated_ece + 1e-6
    assert res_g.temperature >= 1.0 - 1e-6


def test_min_temperature_enforces_lower_bound() -> None:
    cfg = EnsembleConfig(min_temperature=0.85)
    assert cfg.min_temperature == pytest.approx(0.85)
    with pytest.raises(ValidationError):
        EnsembleConfig(min_temperature=0.0)
    with pytest.raises(ValidationError):
        EnsembleConfig(min_temperature=1.5)

    rng = np.random.default_rng(5)
    n = 800
    y = rng.integers(0, 2, size=n, dtype=np.int32)
    # Underconfident predictions that would normally push T << 0.5
    p = np.where(y == 1, 0.55, 0.45).astype(np.float32)
    cal = TemperatureCalibrator(
        task_type=TaskType.BINARY_CLASSIFICATION,
        min_temperature=0.85,
    ).fit(p, y)
    assert cal.get_result().temperature >= 0.85 - 1e-6
