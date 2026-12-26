"""Module 3: Pure-NumPy Multi-Objective NSGA-II Policy Optimizer (Zero-OOS-Leakage)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quantautoml.common.config import ExecutionConfig
from quantautoml.execution.contracts import ExecutionContext, ExecutionMetricsSummary
from quantautoml.execution.policies import (
    BaseOrderPolicy,
    ContinuousConvictionPolicy,
    CostAwareDeadzonePolicy,
    NeutralCrossHysteresisPolicy,
    RiskAdjustedEVPolicy,
)


def fast_non_dominated_sort(objectives: NDArray[np.float64]) -> list[list[int]]:
    """Deb et al. (2002) fast non-dominated sorting for maximization of all objectives."""
    n = objectives.shape[0]
    if n == 0:
        return []
    domination_count = np.zeros(n, dtype=np.int64)
    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    fronts: list[list[int]] = [[]]

    for p in range(n):
        obj_p = objectives[p]
        for q in range(p + 1, n):
            obj_q = objectives[q]
            p_ge_q = bool(np.all(obj_p >= obj_q))
            q_ge_p = bool(np.all(obj_q >= obj_p))
            if p_ge_q and not q_ge_p:
                dominated_sets[p].append(q)
                domination_count[q] += 1
            elif q_ge_p and not p_ge_q:
                dominated_sets[q].append(p)
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dominated_sets[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        i += 1
    return fronts


def crowding_distance(objectives: NDArray[np.float64], front: Sequence[int]) -> NDArray[np.float64]:
    """Compute NSGA-II crowding distance for indices in a single Pareto front."""
    m = len(front)
    dist = np.zeros(m, dtype=np.float64)
    if m <= 2:
        dist[:] = np.inf
        return dist
    n_obj = objectives.shape[1]
    sub = objectives[list(front)]
    for obj_i in range(n_obj):
        order = np.argsort(sub[:, obj_i], kind="mergesort")
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = float(sub[order[-1], obj_i] - sub[order[0], obj_i])
        if span <= 1e-12 or not np.isfinite(span):
            continue
        for k in range(1, m - 1):
            dist[order[k]] += float(sub[order[k + 1], obj_i] - sub[order[k - 1], obj_i]) / span
    return dist


def _sbx_crossover(
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    rng: np.random.Generator,
    eta: float = 15.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    u = rng.random(p1.shape)
    beta = np.where(
        u <= 0.5,
        (2.0 * u) ** (1.0 / (eta + 1.0)),
        (1.0 / (2.0 * np.maximum(1.0 - u, 1e-12))) ** (1.0 / (eta + 1.0)),
    )
    c1 = np.clip(0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2), lo, hi)
    c2 = np.clip(0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2), lo, hi)
    return c1, c2


def _poly_mutate(
    x: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    rng: np.random.Generator,
    prob: float,
    eta: float = 20.0,
) -> NDArray[np.float64]:
    out = x.copy()
    span = np.maximum(hi - lo, 1e-12)
    for j in range(out.size):
        if rng.random() >= prob:
            continue
        u = float(rng.random())
        if u < 0.5:
            delta = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0
        else:
            delta = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))
        out[j] = float(np.clip(out[j] + delta * span[j], lo[j], hi[j]))
    return out


@dataclass(frozen=True)
class EvolvedGenome:
    """Decoded policy + debias specification produced by NSGA-II."""

    policy_name: str
    policy: BaseOrderPolicy
    rebalance_delta: float
    edge_bias_bps: float
    edge_center_window: int
    objectives: tuple[float, float, float, float]  # (sharpe, win_rate, net_ret, -risk_cost)
    cal_score: float
    cal_net_sharpe: float
    cal_metrics: dict[str, ExecutionMetricsSummary]


class NSGA2PolicyOptimizer:
    """Multi-objective NSGA-II optimizer on Cal segments (Sharpe, WinRate, Return, -Risk/Cost)."""

    def __init__(self, cfg: ExecutionConfig) -> None:
        self.cfg = cfg

    def _family_bounds(
        self,
        policy_name: str,
        *,
        cal_abs_edges: NDArray[np.float64] | None,
        cost_bps: float,
        n_debias: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        cfg = self.cfg
        c_unit = max(float(cost_bps), 0.5)
        c_rt = 2.0 * c_unit
        d_lo = float(min(cfg.rebalance_delta_grid))
        d_hi = float(max(cfg.rebalance_delta_grid))
        if d_hi <= d_lo:
            d_lo, d_hi = max(0.0, d_lo - 0.1), min(1.0, d_hi + 0.1)
        deb_hi = float(max(n_debias - 1, 0))

        if policy_name == "cost_aware_deadzone":
            if cfg.auto_scale_grid and cal_abs_edges is not None and cal_abs_edges.size >= 10:
                q60, q98 = np.quantile(cal_abs_edges, [0.60, 0.98])
                m_lo = max(2.0, float(max(1.25 * c_rt, float(q60))) / c_unit)
                m_hi = max(m_lo + 1.0, float(max(2.0 * c_rt, float(q98))) / c_unit)
            else:
                m_lo = float(min(cfg.cost_multiplier_grid))
                m_hi = max(m_lo + 0.5, float(max(cfg.cost_multiplier_grid)))
            # genome: [cost_multiplier, exit_ratio in [-1.0, 0.9], debias_idx]
            lo = np.array([m_lo, -1.0, 0.0], dtype=np.float64)
            hi = np.array([m_hi, 0.9, deb_hi], dtype=np.float64)
            return lo, hi

        if policy_name == "continuous_vol_target":
            if cfg.auto_scale_grid and cal_abs_edges is not None and cal_abs_edges.size >= 10:
                q70, q97 = np.quantile(cal_abs_edges, [0.70, 0.97])
                s_lo = max(5.0, float(q70))
                s_hi = max(s_lo + 5.0, float(q97) * 1.5)
            else:
                s_lo = max(5.0, float(min(cfg.cost_multiplier_grid)) * 6.0)
                s_hi = max(s_lo + 5.0, float(max(cfg.cost_multiplier_grid)) * 6.0)
            dz_lo = float(min(cfg.deadzone_bps_grid))
            dz_hi = max(dz_lo + 2.0, float(max(cfg.deadzone_bps_grid)), c_rt)
            # genome: [edge_scale_bps, deadzone_bps, rebalance_delta, debias_idx]
            lo = np.array([s_lo, dz_lo, d_lo, 0.0], dtype=np.float64)
            hi = np.array([s_hi, dz_hi, d_hi, deb_hi], dtype=np.float64)
            return lo, hi

        if policy_name == "risk_adjusted_ev":
            z_lo = float(min(cfg.ev_z_enter_grid))
            z_hi = max(z_lo + 0.05, float(max(cfg.ev_z_enter_grid)))
            # genome: [z_enter, z_exit_ratio in [0.0, 0.85], rebalance_delta, debias_idx]
            lo = np.array([z_lo, 0.0, d_lo, 0.0], dtype=np.float64)
            hi = np.array([z_hi, 0.85, d_hi, deb_hi], dtype=np.float64)
            return lo, hi

        # neutral_cross
        en_lo = float(min(cfg.enter_pct_grid))
        en_hi = min(0.49, max(en_lo + 0.05, float(max(cfg.enter_pct_grid))))
        ex_hi = min(0.85, max(en_hi + 0.05, float(max(cfg.exit_pct_grid))))
        # genome: [enter_pct, exit_pct_raw, debias_idx]
        lo = np.array([en_lo, en_lo, 0.0], dtype=np.float64)
        hi = np.array([en_hi, ex_hi, deb_hi], dtype=np.float64)
        return lo, hi

    def _decode(
        self,
        policy_name: str,
        x: NDArray[np.float64],
        debias_options: Sequence[tuple[float, int]],
    ) -> tuple[BaseOrderPolicy, float, float, int, tuple[object, ...]]:
        deb_idx = int(np.clip(round(float(x[-1])), 0, len(debias_options) - 1))
        edge_bias_bps, center_window = debias_options[deb_idx]

        if policy_name == "cost_aware_deadzone":
            cm = round(float(x[0]), 3)
            ex = round(float(np.clip(float(x[1]) * cm, -cm, cm)), 3)
            pol: BaseOrderPolicy = CostAwareDeadzonePolicy(cost_multiplier=cm, exit_multiplier=ex)
            delta = 0.0
            key: tuple[object, ...] = (policy_name, cm, ex, deb_idx)
            return pol, delta, edge_bias_bps, center_window, key

        if policy_name == "continuous_vol_target":
            scale = round(float(x[0]), 2)
            dz = round(max(0.0, float(x[1])), 2)
            delta = round(float(np.clip(float(x[2]), 0.0, 2.0)), 3)
            pol = ContinuousConvictionPolicy(edge_scale_bps=scale, deadzone_bps=dz)
            key = (policy_name, scale, dz, delta, deb_idx)
            return pol, delta, edge_bias_bps, center_window, key

        if policy_name == "risk_adjusted_ev":
            z_en = round(max(1e-4, float(x[0])), 4)
            z_ex = round(float(np.clip(float(x[1]) * z_en, 0.0, z_en - 1e-4)), 4)
            delta = round(float(np.clip(float(x[2]), 0.0, 2.0)), 3)
            pol = RiskAdjustedEVPolicy(z_enter=z_en, z_exit=z_ex)
            key = (policy_name, z_en, z_ex, delta, deb_idx)
            return pol, delta, edge_bias_bps, center_window, key

        # neutral_cross
        en_p = round(float(np.clip(float(x[0]), 0.01, 0.49)), 4)
        ex_p = round(float(np.clip(max(float(x[1]), en_p), en_p, 0.85)), 4)
        pol = NeutralCrossHysteresisPolicy(
            enter_pct=en_p,
            exit_pct=ex_p,
            rank_window=self.cfg.rank_window,
        )
        delta = 0.0
        key = (policy_name, en_p, ex_p, deb_idx)
        return pol, delta, edge_bias_bps, center_window, key

    def optimize_family(
        self,
        *,
        policy_name: str,
        debias_options: Sequence[tuple[float, int]],
        cal_abs_edges: NDArray[np.float64] | None,
        cost_bps: float,
        evaluate_fn: Callable[
            [BaseOrderPolicy, float, float, int],
            tuple[tuple[float, float, float, float], float, float, dict[str, ExecutionMetricsSummary]],
        ],
        seed_offset: int = 0,
    ) -> list[EvolvedGenome]:
        """Run NSGA-II for a single policy family strictly on Cal segments."""
        rng = np.random.default_rng(self.cfg.evo_seed + seed_offset)
        lo, hi = self._family_bounds(
            policy_name,
            cal_abs_edges=cal_abs_edges,
            cost_bps=cost_bps,
            n_debias=len(debias_options),
        )
        pop_size = int(self.cfg.evo_population_size)
        n_gen = int(self.cfg.evo_generations)
        dim = lo.size

        cache: dict[tuple[object, ...], EvolvedGenome] = {}

        def _eval_vec(vec: NDArray[np.float64]) -> EvolvedGenome:
            pol, delta, bias, win, key = self._decode(policy_name, vec, debias_options)
            cached = cache.get(key)
            if cached is not None:
                return cached
            objs, cal_score, cal_net_sharpe, cal_metrics = evaluate_fn(pol, delta, bias, win)
            genome = EvolvedGenome(
                policy_name=policy_name,
                policy=pol,
                rebalance_delta=delta,
                edge_bias_bps=bias,
                edge_center_window=win,
                objectives=objs,
                cal_score=cal_score,
                cal_net_sharpe=cal_net_sharpe,
                cal_metrics=cal_metrics,
            )
            cache[key] = genome
            return genome

        # Stratified initial population across bounds
        pop_vecs = rng.uniform(lo, hi, size=(pop_size, dim))
        pop_genomes = [_eval_vec(pop_vecs[i]) for i in range(pop_size)]

        for _ in range(n_gen):
            objs = np.asarray([g.objectives for g in pop_genomes], dtype=np.float64)
            fronts = fast_non_dominated_sort(objs)
            ranks = np.empty(pop_size, dtype=np.int64)
            crowds = np.zeros(pop_size, dtype=np.float64)
            for f_rank, front in enumerate(fronts):
                cd = crowding_distance(objs, front)
                for idx_in_front, pop_idx in enumerate(front):
                    ranks[pop_idx] = f_rank
                    crowds[pop_idx] = cd[idx_in_front]

            def _tournament() -> NDArray[np.float64]:
                a, b = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
                if ranks[a] < ranks[b]:
                    return pop_vecs[a]
                if ranks[b] < ranks[a]:
                    return pop_vecs[b]
                return pop_vecs[a] if crowds[a] >= crowds[b] else pop_vecs[b]

            offspring_vecs: list[NDArray[np.float64]] = []
            while len(offspring_vecs) < pop_size:
                p1, p2 = _tournament(), _tournament()
                if rng.random() < self.cfg.evo_crossover_prob:
                    c1, c2 = _sbx_crossover(p1, p2, lo, hi, rng)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                c1 = _poly_mutate(c1, lo, hi, rng, self.cfg.evo_mutation_prob)
                c2 = _poly_mutate(c2, lo, hi, rng, self.cfg.evo_mutation_prob)
                offspring_vecs.append(c1)
                if len(offspring_vecs) < pop_size:
                    offspring_vecs.append(c2)

            off_genomes = [_eval_vec(v) for v in offspring_vecs]
            comb_vecs = np.vstack([pop_vecs, np.asarray(offspring_vecs, dtype=np.float64)])
            comb_genomes = pop_genomes + off_genomes
            comb_objs = np.asarray([g.objectives for g in comb_genomes], dtype=np.float64)
            comb_fronts = fast_non_dominated_sort(comb_objs)

            next_indices: list[int] = []
            for front in comb_fronts:
                if len(next_indices) + len(front) <= pop_size:
                    next_indices.extend(front)
                else:
                    need = pop_size - len(next_indices)
                    cd = crowding_distance(comb_objs, front)
                    order = np.argsort(-cd, kind="mergesort")
                    next_indices.extend(front[int(k)] for k in order[:need])
                    break
            pop_vecs = comb_vecs[next_indices]
            pop_genomes = [comb_genomes[i] for i in next_indices]

        # Return deduplicated Pareto-ranked solutions from final population
        unique: dict[tuple[object, ...], EvolvedGenome] = {}
        for i, g in enumerate(pop_genomes):
            _, _, _, _, key = self._decode(policy_name, pop_vecs[i], debias_options)
            unique.setdefault(key, g)
        final_list = list(unique.values())
        final_objs = np.asarray([g.objectives for g in final_list], dtype=np.float64)
        final_fronts = fast_non_dominated_sort(final_objs)
        ordered: list[EvolvedGenome] = []
        for front in final_fronts:
            cd = crowding_distance(final_objs, front)
            order = np.argsort(
                [-cd[k] if np.isfinite(cd[k]) else -1e9 - final_list[front[k]].cal_score for k in range(len(front))],
                kind="mergesort",
            )
            ordered.extend(final_list[front[int(k)]] for k in order)
        return ordered
