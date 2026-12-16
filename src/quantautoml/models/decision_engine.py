"""Decision engine evaluating Single Model vs. Ensemble Pool under 3 hard conditions."""

from __future__ import annotations

from enum import StrEnum
from itertools import combinations
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import rankdata

from quantautoml.common.config import ModelsConfig
from quantautoml.common.exceptions import InvalidDataError
from quantautoml.metrics.ic import calc_ic_sharpe, calc_rank_ic
from quantautoml.models.tournament import TournamentResult, fold_subwindow_ics

_TIE_TOL = 1e-12


class DecisionType(StrEnum):
    SINGLE_MODEL = "single_model"
    ENSEMBLE = "ensemble"


class DecisionReport(BaseModel):
    """Evaluation report containing the decision and metrics for all 3 gates."""

    model_config = ConfigDict(frozen=True)

    decision: DecisionType
    selected_models: list[str]
    pruned_models: list[str] = Field(default_factory=list)
    pairwise_correlations: dict[str, float]
    diversity_score: float
    marginal_gain: float
    ic_sharpe_gain: float = 0.0
    wf_consistency: float
    rationale: str


def _pair_corr(pairwise_corrs: dict[str, float], m1: str, m2: str) -> float:
    key = f"{m1}_vs_{m2}"
    if key in pairwise_corrs:
        return pairwise_corrs[key]
    return pairwise_corrs[f"{m2}_vs_{m1}"]


def _prune_correlated_candidates(
    candidate_models: list[str],
    pairwise_corrs: dict[str, float],
    threshold: float,
) -> tuple[list[str], list[str]]:
    """Greedily prune the weaker model from any pair with correlation >= threshold.

    ``candidate_models`` must be sorted from strongest to weakest by ``(ic_sharpe, mean_ic)``.
    Among violating pairs, the pair with the highest correlation is resolved first (tie-broken
    deterministically by the weaker model's index) by dropping the lower-ranked model.
    """
    active = list(candidate_models)
    pruned: list[str] = []
    while len(active) >= 2:
        violating: list[tuple[float, int, str]] = []
        for i, m1 in enumerate(active):
            for j in range(i + 1, len(active)):
                m2 = active[j]
                rho = _pair_corr(pairwise_corrs, m1, m2)
                if rho >= threshold:
                    violating.append((rho, j, m2))
        if not violating:
            break
        # Highest correlation first; deterministic tie-break drops the lowest-ranked model.
        _, drop_idx, drop_name = max(violating, key=lambda item: (item[0], item[1]))
        active.pop(drop_idx)
        pruned.append(drop_name)
    return active, pruned


class ModelDecisionEngine:
    """Evaluates tournament candidates against 3 hurdle ensemble conditions."""

    def __init__(self, cfg: ModelsConfig) -> None:
        self.cfg = cfg

    def evaluate(
        self,
        tournament_result: TournamentResult,
        y_true: NDArray[np.float32 | np.int32],
    ) -> DecisionReport:
        """Evaluate whether to form an Ensemble Pool (K <= 3) or fallback to Single Best Model.

        Conditions:
        1. Diversity: Pairwise correlation of predictions < diversity_threshold (diversity > 0.12).
        2. Marginal Gain: Equal-weights ensemble has >= marginal_gain_threshold over single best.
        3. WF Consistency: In >= wf_consistency_threshold of walk-forward folds, ensemble beats single best.
        """
        best_models = sorted(
            tournament_result.best_per_model.values(),
            key=lambda s: (s.ic_sharpe, s.mean_ic),
            reverse=True,
        )

        if not best_models:
            return DecisionReport(
                decision=DecisionType.SINGLE_MODEL,
                selected_models=[],
                pairwise_correlations={},
                diversity_score=0.0,
                marginal_gain=0.0,
                wf_consistency=0.0,
                rationale="No candidate models available.",
            )

        best_single_name = best_models[0].model_name

        if len(best_models) < 2:
            return DecisionReport(
                decision=DecisionType.SINGLE_MODEL,
                selected_models=[best_single_name],
                pairwise_correlations={},
                diversity_score=1.0,
                marginal_gain=0.0,
                wf_consistency=1.0,
                rationale="Fewer than 2 distinct candidate models available for ensemble.",
            )

        # Select top candidates up to K <= 3
        candidate_models = [s.model_name for s in best_models[:3]]
        y_test = np.asarray(y_true, dtype=np.float64)[tournament_result.test_indices]
        n_test = len(y_test)

        preds: dict[str, NDArray[np.float64]] = {
            m: np.asarray(tournament_result.oof_predictions[m], dtype=np.float64)
            for m in candidate_models
        }

        # Equal-weights ensemble, rank-normalised WITHIN each walk-forward fold so that
        # folds with different prediction scales are not mixed into one global ranking.
        fold_lens = tournament_result.fold_test_lens or [n_test]
        if sum(fold_lens) != n_test:
            raise InvalidDataError(
                f"fold_test_lens sum ({sum(fold_lens)}) != number of OOF rows ({n_test})"
            )
        fold_slices: list[slice] = []
        offset = 0
        for flen in fold_lens:
            fold_slices.append(slice(offset, offset + flen))
            offset += flen

        # 1. Diversity Condition: pairwise per-fold Spearman correlation on full candidate pool
        pairwise_corrs: dict[str, float] = {}
        for m1, m2 in combinations(candidate_models, 2):
            # Mean of per-fold Spearman correlations: fold-level scale shifts cannot distort it.
            fold_rhos = [calc_rank_ic(preds[m1][sl], preds[m2][sl])[0] for sl in fold_slices]
            pairwise_corrs[f"{m1}_vs_{m2}"] = float(np.mean(fold_rhos))

        active_models, pruned_models = _prune_correlated_candidates(
            candidate_models, pairwise_corrs, self.cfg.diversity_threshold
        )

        # If pruning leaves fewer than 2 diverse models, fallback directly to single best.
        if len(active_models) < 2:
            max_corr = max(pairwise_corrs.values()) if pairwise_corrs else 0.0
            diversity_score = float(1.0 - max_corr)
            return DecisionReport(
                decision=DecisionType.SINGLE_MODEL,
                selected_models=[best_single_name],
                pruned_models=pruned_models,
                pairwise_correlations=pairwise_corrs,
                diversity_score=diversity_score,
                marginal_gain=0.0,
                wf_consistency=0.0,
                rationale=(
                    f"Fallback to single best model: Diversity too low "
                    f"(max correlation {max_corr:.3f} >= {self.cfg.diversity_threshold})"
                ),
            )

        active_corrs = [
            _pair_corr(pairwise_corrs, m1, m2) for m1, m2 in combinations(active_models, 2)
        ]
        max_corr = max(active_corrs) if active_corrs else 0.0
        diversity_score = float(1.0 - max_corr)

        ens_pred = np.empty(n_test, dtype=np.float64)
        for sl in fold_slices:
            fold_len = sl.stop - sl.start
            ens_pred[sl] = np.mean(
                [rankdata(preds[m][sl]) / fold_len for m in active_models], axis=0
            )
        single_best_pred = preds[best_single_name]

        # 2. Marginal Gain Condition: Rank IC and relative sub-window IC Sharpe vs Single Best
        ic_single = calc_rank_ic(single_best_pred, y_test)[0]
        ic_ens = calc_rank_ic(ens_pred, y_test)[0]
        marginal_gain = float(ic_ens - ic_single)

        single_sub_ics: list[float] = []
        ens_sub_ics: list[float] = []
        for sl in fold_slices:
            single_sub_ics.extend(
                fold_subwindow_ics(single_best_pred[sl], y_test[sl], ic_window=self.cfg.ic_window)
            )
            ens_sub_ics.extend(
                fold_subwindow_ics(ens_pred[sl], y_test[sl], ic_window=self.cfg.ic_window)
            )
        ic_sharpe_single = float(calc_ic_sharpe(np.asarray(single_sub_ics, dtype=np.float64)))
        ic_sharpe_ens = float(calc_ic_sharpe(np.asarray(ens_sub_ics, dtype=np.float64)))
        if ic_sharpe_single > 1e-6:
            ic_sharpe_gain = float((ic_sharpe_ens - ic_sharpe_single) / ic_sharpe_single)
        else:
            ic_sharpe_gain = float(ic_sharpe_ens - ic_sharpe_single)

        if self.cfg.marginal_gain_metric == "ic_sharpe":
            cond_gain = ic_sharpe_gain >= self.cfg.marginal_gain_threshold
        else:
            cond_gain = marginal_gain >= self.cfg.marginal_gain_threshold

        # 3. Walk-Forward Consistency Condition: Across folds
        n_outperform = 0
        for sl in fold_slices:
            fold_ic_ens = calc_rank_ic(ens_pred[sl], y_test[sl])[0]
            fold_ic_single = calc_rank_ic(single_best_pred[sl], y_test[sl])[0]
            # Strict outperformance: ties (e.g. identical models) do not count.
            if fold_ic_ens > fold_ic_single + _TIE_TOL:
                n_outperform += 1
        wf_consistency = float(n_outperform / len(fold_slices))

        cond_consistency = wf_consistency >= self.cfg.wf_consistency_threshold

        reasons: list[str] = []
        if not cond_gain:
            if self.cfg.marginal_gain_metric == "ic_sharpe":
                reasons.append(
                    f"Marginal IC Sharpe gain insufficient ({ic_sharpe_gain:+.2%} < {self.cfg.marginal_gain_threshold:+.2%})"
                )
            else:
                reasons.append(
                    f"Marginal gain insufficient ({marginal_gain:+.4f} < {self.cfg.marginal_gain_threshold:+.4f})"
                )
        if not cond_consistency:
            reasons.append(
                f"Walk-Forward consistency too low ({wf_consistency:.1%} < {self.cfg.wf_consistency_threshold:.1%})"
            )

        pruned_note = (
            f" after pruning redundant model(s) {pruned_models}" if pruned_models else ""
        )
        if not reasons:
            decision = DecisionType.ENSEMBLE
            selected_models = active_models
            rationale = (
                f"All 3 hurdle conditions passed{pruned_note}: "
                "Diversity, Marginal Gain, and WF Consistency verified."
            )
        else:
            decision = DecisionType.SINGLE_MODEL
            selected_models = [best_single_name]
            rationale = f"Fallback to single best model{pruned_note}: " + "; ".join(reasons)

        return DecisionReport(
            decision=decision,
            selected_models=selected_models,
            pruned_models=pruned_models,
            pairwise_correlations=pairwise_corrs,
            diversity_score=diversity_score,
            marginal_gain=marginal_gain,
            ic_sharpe_gain=ic_sharpe_gain,
            wf_consistency=wf_consistency,
            rationale=rationale,
        )
