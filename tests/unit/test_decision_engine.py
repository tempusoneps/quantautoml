import numpy as np
import pytest

from quantautoml.common.config import ModelsConfig
from quantautoml.models.decision_engine import DecisionReport, DecisionType, ModelDecisionEngine
from quantautoml.models.tournament import TournamentResult, TrialScore


def create_mock_tournament_result(
    oof_preds: dict[str, list[float]],
    test_indices: list[int],
    fold_test_lens: list[int],
    best_sharpes: dict[str, float],
) -> TournamentResult:
    best_per_model = {}
    rankings = []
    for i, (name, preds) in enumerate(oof_preds.items()):
        score = TrialScore(
            trial_id=i,
            model_name=name,
            params={"n_estimators": 50},
            fold_ics=[0.05] * len(fold_test_lens),
            mean_ic=0.05,
            ic_sharpe=best_sharpes.get(name, 1.0),
        )
        best_per_model[name] = score
        rankings.append(score)

    rankings.sort(key=lambda s: s.ic_sharpe, reverse=True)

    return TournamentResult(
        rankings=rankings,
        best_per_model=best_per_model,
        oof_predictions=oof_preds,
        test_indices=test_indices,
        fold_test_lens=fold_test_lens,
    )


def test_decision_engine_single_candidate_fallback() -> None:
    cfg = ModelsConfig()
    engine = ModelDecisionEngine(cfg=cfg)
    n = 100
    y_true = np.ones(n, dtype=np.int32)
    t_res = create_mock_tournament_result(
        oof_preds={"lightgbm": [0.5] * n},
        test_indices=list(range(n)),
        fold_test_lens=[50, 50],
        best_sharpes={"lightgbm": 1.5},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.decision == DecisionType.SINGLE_MODEL
    assert report.selected_models == ["lightgbm"]


def test_decision_engine_fallback_when_high_correlation() -> None:
    cfg = ModelsConfig(diversity_threshold=0.88)
    engine = ModelDecisionEngine(cfg=cfg)
    n = 200
    y_true = np.random.randn(n).astype(np.float32)
    # Model 1 and Model 2 are nearly identical (rho ~ 0.99)
    base = np.random.randn(n)
    p1 = (base + np.random.randn(n) * 0.01).tolist()
    p2 = (base + np.random.randn(n) * 0.01).tolist()

    t_res = create_mock_tournament_result(
        oof_preds={"lightgbm": p1, "xgboost": p2},
        test_indices=list(range(n)),
        fold_test_lens=[100, 100],
        best_sharpes={"lightgbm": 1.5, "xgboost": 1.4},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.decision == DecisionType.SINGLE_MODEL
    assert report.selected_models == ["lightgbm"]
    assert "Diversity too low" in report.rationale


def test_decision_engine_fallback_when_low_marginal_gain() -> None:
    cfg = ModelsConfig(diversity_threshold=0.88, marginal_gain_threshold=0.05)
    engine = ModelDecisionEngine(cfg=cfg)
    n = 300
    np.random.seed(42)
    y_true = np.random.randn(n).astype(np.float32)
    # Two diverse models but ensemble doesn't beat single best by 0.05
    p1 = (y_true * 0.5 + np.random.randn(n) * 0.5).tolist()
    p2 = (np.random.randn(n)).tolist()  # pure noise

    t_res = create_mock_tournament_result(
        oof_preds={"lightgbm": p1, "xgboost": p2},
        test_indices=list(range(n)),
        fold_test_lens=[150, 150],
        best_sharpes={"lightgbm": 1.5, "xgboost": 0.2},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.decision == DecisionType.SINGLE_MODEL
    assert report.selected_models == ["lightgbm"]
    assert "Marginal gain" in report.rationale


def test_decision_engine_selects_ensemble_when_all_pass() -> None:
    cfg = ModelsConfig(
        diversity_threshold=0.88,
        marginal_gain_threshold=0.01,
        wf_consistency_threshold=0.60,
    )
    engine = ModelDecisionEngine(cfg=cfg)
    n = 500
    np.random.seed(42)
    # Synthetic target
    signal_a = np.random.randn(n)
    signal_b = np.random.randn(n)
    y_true = (signal_a + signal_b + np.random.randn(n) * 0.5).astype(np.float32)

    # Model 1 captures signal A, Model 2 captures signal B (diverse, low correlation)
    p1 = (signal_a + np.random.randn(n) * 0.5).tolist()
    p2 = (signal_b + np.random.randn(n) * 0.5).tolist()

    t_res = create_mock_tournament_result(
        oof_preds={"lightgbm": p1, "catboost": p2},
        test_indices=list(range(n)),
        fold_test_lens=[100, 100, 100, 100, 100],
        best_sharpes={"lightgbm": 1.2, "catboost": 1.1},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.decision == DecisionType.ENSEMBLE
    assert set(report.selected_models) == {"lightgbm", "catboost"}
    assert report.diversity_score > 0.12
    assert report.marginal_gain >= 0.01
    assert report.wf_consistency >= 0.60


def test_wf_consistency_requires_strict_outperformance() -> None:
    """Ties between ensemble and single best must NOT count as outperformance."""
    cfg = ModelsConfig()
    engine = ModelDecisionEngine(cfg=cfg)
    n = 200
    rng = np.random.default_rng(1)
    y_true = rng.normal(size=n).astype(np.float32)
    base = (y_true + rng.normal(size=n)).tolist()
    t_res = create_mock_tournament_result(
        oof_preds={"lightgbm": base, "xgboost": list(base)},  # identical -> ensemble == single
        test_indices=list(range(n)),
        fold_test_lens=[100, 100],
        best_sharpes={"lightgbm": 1.5, "xgboost": 1.4},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.wf_consistency == 0.0
    assert report.decision == DecisionType.SINGLE_MODEL


def test_ensemble_ranks_are_normalised_per_fold() -> None:
    """A per-fold offset in one model's scale must not change the report."""
    cfg = ModelsConfig()
    engine = ModelDecisionEngine(cfg=cfg)
    n = 300
    rng = np.random.default_rng(7)
    y_true = rng.normal(size=n).astype(np.float32)
    p1 = y_true * 0.6 + rng.normal(size=n)
    p2 = y_true * 0.6 + rng.normal(size=n)
    lens = [100, 100, 100]
    offset = np.repeat([0.0, 50.0, -80.0], 100)

    def run(second: np.ndarray):
        t_res = create_mock_tournament_result(
            oof_preds={"lightgbm": p1.tolist(), "xgboost": second.tolist()},
            test_indices=list(range(n)),
            fold_test_lens=lens,
            best_sharpes={"lightgbm": 1.5, "xgboost": 1.4},
        )
        return engine.evaluate(t_res, y_true)

    a = run(p2)
    b = run(p2 + offset)
    assert a.wf_consistency == b.wf_consistency
    assert a.marginal_gain == pytest.approx(b.marginal_gain, abs=1e-12)


def test_diversity_is_computed_per_fold() -> None:
    """Fold-level scale offsets must not fake low (or high) correlation between models."""
    cfg = ModelsConfig()
    engine = ModelDecisionEngine(cfg=cfg)
    n = 300
    rng = np.random.default_rng(11)
    y_true = rng.normal(size=n).astype(np.float32)
    base = rng.normal(size=n)
    p1 = base + rng.normal(size=n) * 0.01
    p2 = base + rng.normal(size=n) * 0.01  # near-identical to p1
    offset = np.repeat([0.0, 500.0, -500.0], 100)  # pooled correlation would be distorted
    t_res = create_mock_tournament_result(
        oof_preds={"lightgbm": p1.tolist(), "xgboost": (p2 + offset).tolist()},
        test_indices=list(range(n)),
        fold_test_lens=[100, 100, 100],
        best_sharpes={"lightgbm": 1.5, "xgboost": 1.4},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.pairwise_correlations["lightgbm_vs_xgboost"] > 0.95
    assert "Diversity too low" in report.rationale


def test_decision_engine_prunes_weaker_correlated_model_and_selects_2model_ensemble() -> None:
    """When 2 of 3 models are highly correlated (xgb vs lgb), prune the weaker one (lgb)
    and re-evaluate the remaining diverse pair (xgb + cat) before falling back."""
    cfg = ModelsConfig(
        diversity_threshold=0.88,
        marginal_gain_threshold=0.01,
        wf_consistency_threshold=0.60,
    )
    engine = ModelDecisionEngine(cfg=cfg)
    n = 500
    rng = np.random.default_rng(42)
    sig_a = rng.normal(size=n)
    sig_b = rng.normal(size=n)
    y_true = (sig_a + sig_b + rng.normal(size=n) * 0.5).astype(np.float32)

    # xgboost (#1) and lightgbm (#3) are nearly identical (corr > 0.95); catboost (#2) is diverse
    p_xgb = sig_a + rng.normal(size=n) * 0.5
    p_lgb = p_xgb + rng.normal(size=n) * 0.05
    p_cat = sig_b + rng.normal(size=n) * 0.5

    t_res = create_mock_tournament_result(
        oof_preds={"xgboost": p_xgb.tolist(), "catboost": p_cat.tolist(), "lightgbm": p_lgb.tolist()},
        test_indices=list(range(n)),
        fold_test_lens=[100, 100, 100, 100, 100],
        best_sharpes={"xgboost": 1.4, "catboost": 1.3, "lightgbm": 1.1},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.decision == DecisionType.ENSEMBLE
    assert report.selected_models == ["xgboost", "catboost"]
    assert report.pruned_models == ["lightgbm"]
    # Full initial pairwise correlations are preserved for auditability
    assert len(report.pairwise_correlations) == 3
    assert report.pairwise_correlations["xgboost_vs_lightgbm"] > 0.90
    assert report.diversity_score > 0.12
    assert report.marginal_gain >= 0.01
    assert report.wf_consistency >= 0.60


def test_decision_engine_prunes_but_still_falls_back_on_low_marginal_gain() -> None:
    """Pruning a redundant model does not bypass marginal gain / WF consistency gates."""
    cfg = ModelsConfig(
        diversity_threshold=0.88,
        marginal_gain_threshold=0.10,
        wf_consistency_threshold=0.60,
    )
    engine = ModelDecisionEngine(cfg=cfg)
    n = 300
    rng = np.random.default_rng(7)
    y_true = rng.normal(size=n).astype(np.float32)
    p_xgb = y_true * 0.6 + rng.normal(size=n) * 0.5
    p_lgb = p_xgb + rng.normal(size=n) * 0.03  # correlated with xgb
    p_cat = rng.normal(size=n)  # diverse but pure noise

    t_res = create_mock_tournament_result(
        oof_preds={"xgboost": p_xgb.tolist(), "catboost": p_cat.tolist(), "lightgbm": p_lgb.tolist()},
        test_indices=list(range(n)),
        fold_test_lens=[100, 100, 100],
        best_sharpes={"xgboost": 1.5, "catboost": 0.4, "lightgbm": 1.2},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.decision == DecisionType.SINGLE_MODEL
    assert report.selected_models == ["xgboost"]
    assert report.pruned_models == ["lightgbm"]
    assert "Marginal gain" in report.rationale


def test_decision_engine_all_three_correlated_falls_back_to_single() -> None:
    """When all 3 models are mutually correlated >= threshold, prune 2 weaker ones and fallback."""
    cfg = ModelsConfig(diversity_threshold=0.88)
    engine = ModelDecisionEngine(cfg=cfg)
    n = 200
    rng = np.random.default_rng(3)
    y_true = rng.normal(size=n).astype(np.float32)
    base = rng.normal(size=n)
    p_xgb = base + rng.normal(size=n) * 0.01
    p_cat = base + rng.normal(size=n) * 0.02
    p_lgb = base + rng.normal(size=n) * 0.03

    t_res = create_mock_tournament_result(
        oof_preds={"xgboost": p_xgb.tolist(), "catboost": p_cat.tolist(), "lightgbm": p_lgb.tolist()},
        test_indices=list(range(n)),
        fold_test_lens=[100, 100],
        best_sharpes={"xgboost": 1.6, "catboost": 1.4, "lightgbm": 1.2},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.decision == DecisionType.SINGLE_MODEL
    assert report.selected_models == ["xgboost"]
    assert set(report.pruned_models) == {"catboost", "lightgbm"}
    assert "Diversity too low" in report.rationale


def test_decision_engine_pruning_keeps_higher_ranked_model_when_first_and_second_correlate() -> None:
    """When #1 and #2 correlate >= threshold while #3 is diverse, prune #2 and keep (#1, #3)."""
    cfg = ModelsConfig(
        diversity_threshold=0.88,
        marginal_gain_threshold=0.01,
        wf_consistency_threshold=0.60,
    )
    engine = ModelDecisionEngine(cfg=cfg)
    n = 500
    rng = np.random.default_rng(99)
    sig_a = rng.normal(size=n)
    sig_b = rng.normal(size=n)
    y_true = (sig_a + sig_b + rng.normal(size=n) * 0.5).astype(np.float32)

    p_xgb = sig_a + rng.normal(size=n) * 0.5
    p_lgb = p_xgb + rng.normal(size=n) * 0.04  # #2 correlated with #1
    p_cat = sig_b + rng.normal(size=n) * 0.5   # #3 diverse

    t_res = create_mock_tournament_result(
        oof_preds={"xgboost": p_xgb.tolist(), "lightgbm": p_lgb.tolist(), "catboost": p_cat.tolist()},
        test_indices=list(range(n)),
        fold_test_lens=[100, 100, 100, 100, 100],
        best_sharpes={"xgboost": 1.5, "lightgbm": 1.4, "catboost": 1.2},
    )
    report = engine.evaluate(t_res, y_true)
    assert report.decision == DecisionType.ENSEMBLE
    assert report.selected_models == ["xgboost", "catboost"]
    assert report.pruned_models == ["lightgbm"]


def test_decision_engine_ic_sharpe_metric_unlocks_variance_reducing_ensemble() -> None:
    """When ensemble modestly lifts mean IC (+0.005 < 0.015) but cuts fold variance so
    relative IC Sharpe jumps >= 5%, marginal_gain_metric='ic_sharpe' unlocks ENSEMBLE."""
    n_folds = 5
    fold_len = 200
    n = n_folds * fold_len
    rng = np.random.default_rng(123)
    y_true = rng.normal(size=n).astype(np.float32)

    # Model 1 is strong on even folds, weak on odd folds; Model 2 is complementary.
    p1 = np.empty(n, dtype=np.float64)
    p2 = np.empty(n, dtype=np.float64)
    for k in range(n_folds):
        sl = slice(k * fold_len, (k + 1) * fold_len)
        s1 = 0.28 if k % 2 == 0 else 0.04
        s2 = 0.04 if k % 2 == 0 else 0.28
        p1[sl] = s1 * y_true[sl] + rng.normal(size=fold_len)
        p2[sl] = s2 * y_true[sl] + rng.normal(size=fold_len)

    t_res = create_mock_tournament_result(
        oof_preds={"catboost": p1.tolist(), "xgboost": p2.tolist()},
        test_indices=list(range(n)),
        fold_test_lens=[fold_len] * n_folds,
        best_sharpes={"catboost": 1.2, "xgboost": 1.15},
    )

    cfg_ic_sharpe = ModelsConfig(
        diversity_threshold=0.88,
        marginal_gain_metric="ic_sharpe",
        marginal_gain_threshold=0.05,
        wf_consistency_threshold=0.40,
    )
    rep = ModelDecisionEngine(cfg=cfg_ic_sharpe).evaluate(t_res, y_true)
    assert rep.ic_sharpe_gain >= 0.05
    assert rep.decision == DecisionType.ENSEMBLE
    assert set(rep.selected_models) == {"catboost", "xgboost"}


def test_decision_engine_ic_sharpe_metric_rejects_noisy_model() -> None:
    rng = np.random.default_rng(7)
    n = 600
    y_true = rng.normal(size=n).astype(np.float32)
    p1 = (0.4 * y_true + rng.normal(size=n)).tolist()
    p2 = rng.normal(size=n).tolist()  # pure noise
    t_res = create_mock_tournament_result(
        oof_preds={"catboost": p1, "xgboost": p2},
        test_indices=list(range(n)),
        fold_test_lens=[200, 200, 200],
        best_sharpes={"catboost": 1.5, "xgboost": 0.1},
    )
    cfg = ModelsConfig(
        diversity_threshold=0.88,
        marginal_gain_metric="ic_sharpe",
        marginal_gain_threshold=0.05,
    )
    rep = ModelDecisionEngine(cfg=cfg).evaluate(t_res, y_true)
    assert rep.decision == DecisionType.SINGLE_MODEL
    assert rep.selected_models == ["catboost"]
    assert "IC Sharpe" in rep.rationale
