"""Post-OOS Monte Carlo robustness & statistical significance suite (Phase 07).

Pure NumPy vectorized resampling operating read-only on blind OOS arrays:
1. Circular Block Bootstrap on daily compounded net returns (path/tail-risk distribution).
2. Volatility-Adaptive Execution Perturbation (stochastic slippage, dropped trades, 1-bar fill delay).
3. Circular Block-Shift Permutation Null Test (non-parametric p-value for timing alignment).

All components are scale-invariant (AutoML-first, RULE-8), zero look-ahead (RULE-1),
and decoupled from live inference bundles (RULE-2).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from quantautoml.backtest.evaluator import _daily_compounded_returns, _max_drawdown, _sharpe
from quantautoml.backtest.friction import FrictionCostModel
from quantautoml.common.config import BacktestConfig

_TRADING_DAYS_PER_YEAR = 252.0
_MIN_DAILY_OBS = 10
_BOOT_CHUNK = 512
_MAX_PERTURB_SIMS = 500
_MAX_PERM_SIMS = 1000


class BlockBootstrapResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    frequency: str
    n_observations: int
    block_size: int
    n_simulations: int
    observed_sharpe: float
    observed_mdd: float
    observed_return_pct: float
    sharpe_mean: float
    sharpe_p05: float
    sharpe_p50: float
    sharpe_p95: float
    mdd_p50: float
    mdd_p95: float
    mdd_p99: float
    return_p05_pct: float
    return_p50_pct: float
    return_p95_pct: float
    prob_loss: float
    prob_positive_sharpe: float
    prob_mdd_exceeds_gate: float


class ExecutionPerturbationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_simulations: int
    n_trade_episodes: int
    slippage_jitter_cv: float
    drop_trade_prob: float
    delay_bar_prob: float
    observed_net_sharpe: float
    net_sharpe_p05: float
    net_sharpe_p50: float
    net_sharpe_p95: float
    mdd_p50: float
    mdd_p95: float
    survival_rate_sharpe_gate: float
    survival_rate_positive: float


class PermutationTestResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_permutations: int
    guard_bars: int
    observed_net_sharpe: float
    null_sharpe_mean: float
    null_sharpe_std: float
    null_sharpe_p95: float
    p_value: float
    z_score: float


class MonteCarloReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_bars: int
    periods_per_year: float
    random_state: int
    block_bootstrap: BlockBootstrapResult
    execution_perturbation: ExecutionPerturbationResult
    permutation_test: PermutationTestResult


def _auto_block_size(n_obs: int) -> int:
    """Scale-invariant Politis-White cube-root block length."""
    if n_obs <= 4:
        return 1
    return max(2, min(max(2, n_obs // 5), int(round(n_obs ** (1.0 / 3.0)))))


def _batch_sharpe_mdd_ret(
    paths: NDArray[np.float64], ann_factor: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute (sharpe, mdd, cum_return_pct) row-wise on shape (B, T) return paths."""
    b, t = paths.shape
    if t < 2:
        z = np.zeros(b, dtype=np.float64)
        return z, z, z
    means = np.mean(paths, axis=1)
    stds = np.std(paths, axis=1, ddof=1)
    sharpes = np.where(stds > 1e-15, means / np.where(stds > 1e-15, stds, 1.0) * np.sqrt(ann_factor), 0.0)

    # Guard against extreme negative returns breaking equity positivity
    safe = np.clip(1.0 + paths, 1e-9, None)
    equity = np.empty((b, t + 1), dtype=np.float64)
    equity[:, 0] = 1.0
    np.cumprod(safe, axis=1, out=equity[:, 1:])
    peaks = np.maximum.accumulate(equity, axis=1)
    mdds = np.clip(np.max(1.0 - equity / peaks, axis=1), 0.0, 1.0)
    rets_pct = (equity[:, -1] - 1.0) * 100.0
    return sharpes, mdds, rets_pct


def _extract_episodes(positions: NDArray[np.float64], eps: float = 1e-12) -> list[tuple[int, int]]:
    """Return half-open [start, end) slices of contiguous non-zero position episodes."""
    active = np.abs(positions) > eps
    if not np.any(active):
        return []
    padded = np.concatenate(([False], active, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def run_block_bootstrap(
    *,
    net_returns: NDArray[np.float64],
    periods_per_year: float,
    cfg: BacktestConfig,
    timestamps: NDArray[np.datetime64] | None = None,
    rng: np.random.Generator | None = None,
) -> BlockBootstrapResult:
    """Circular block bootstrap on OOS daily (or bar) net returns."""
    gen = rng if rng is not None else np.random.default_rng(cfg.mc_random_state)
    daily = (
        _daily_compounded_returns(net_returns, timestamps)
        if timestamps is not None and len(timestamps) == len(net_returns)
        else np.empty(0, dtype=np.float64)
    )
    if len(daily) >= _MIN_DAILY_OBS:
        series = daily
        ann_factor = _TRADING_DAYS_PER_YEAR
        freq = "daily"
    else:
        series = np.asarray(net_returns, dtype=np.float64)
        ann_factor = float(periods_per_year)
        freq = "bar"

    n_obs = len(series)
    n_sim = int(cfg.mc_n_simulations)
    block = int(cfg.mc_block_size) if cfg.mc_block_size is not None else _auto_block_size(n_obs)
    block = max(1, min(block, max(1, n_obs)))

    obs_sharpe = _sharpe(series, ann_factor)
    obs_mdd = _max_drawdown(series)
    obs_ret_pct = float((np.prod(np.clip(1.0 + series, 1e-9, None)) - 1.0) * 100.0) if n_obs else 0.0

    if n_obs < 3:
        return BlockBootstrapResult(
            frequency=freq,
            n_observations=n_obs,
            block_size=block,
            n_simulations=n_sim,
            observed_sharpe=obs_sharpe,
            observed_mdd=obs_mdd,
            observed_return_pct=obs_ret_pct,
            sharpe_mean=obs_sharpe,
            sharpe_p05=obs_sharpe,
            sharpe_p50=obs_sharpe,
            sharpe_p95=obs_sharpe,
            mdd_p50=obs_mdd,
            mdd_p95=obs_mdd,
            mdd_p99=obs_mdd,
            return_p05_pct=obs_ret_pct,
            return_p50_pct=obs_ret_pct,
            return_p95_pct=obs_ret_pct,
            prob_loss=1.0 if obs_ret_pct < 0.0 else 0.0,
            prob_positive_sharpe=1.0 if obs_sharpe > 0.0 else 0.0,
            prob_mdd_exceeds_gate=1.0 if obs_mdd >= cfg.max_mdd else 0.0,
        )

    n_blocks = int(np.ceil(n_obs / block))
    offsets = np.arange(block, dtype=np.int64)
    all_sharpes = np.empty(n_sim, dtype=np.float64)
    all_mdds = np.empty(n_sim, dtype=np.float64)
    all_rets = np.empty(n_sim, dtype=np.float64)

    for start in range(0, n_sim, _BOOT_CHUNK):
        end = min(start + _BOOT_CHUNK, n_sim)
        chunk = end - start
        starts = gen.integers(0, n_obs, size=(chunk, n_blocks))
        idx = (starts[:, :, None] + offsets[None, None, :]) % n_obs
        idx = idx.reshape(chunk, n_blocks * block)[:, :n_obs]
        paths = series[idx]
        sh, md, rt = _batch_sharpe_mdd_ret(paths, ann_factor)
        all_sharpes[start:end] = sh
        all_mdds[start:end] = md
        all_rets[start:end] = rt

    sh_p05, sh_p50, sh_p95 = np.quantile(all_sharpes, [0.05, 0.50, 0.95])
    md_p50, md_p95, md_p99 = np.quantile(all_mdds, [0.50, 0.95, 0.99])
    rt_p05, rt_p50, rt_p95 = np.quantile(all_rets, [0.05, 0.50, 0.95])
    return BlockBootstrapResult(
        frequency=freq,
        n_observations=n_obs,
        block_size=block,
        n_simulations=n_sim,
        observed_sharpe=obs_sharpe,
        observed_mdd=obs_mdd,
        observed_return_pct=obs_ret_pct,
        sharpe_mean=float(np.mean(all_sharpes)),
        sharpe_p05=float(sh_p05),
        sharpe_p50=float(sh_p50),
        sharpe_p95=float(sh_p95),
        mdd_p50=float(md_p50),
        mdd_p95=float(md_p95),
        mdd_p99=float(md_p99),
        return_p05_pct=float(rt_p05),
        return_p50_pct=float(rt_p50),
        return_p95_pct=float(rt_p95),
        prob_loss=float(np.mean(all_rets < 0.0)),
        prob_positive_sharpe=float(np.mean(all_sharpes > 0.0)),
        prob_mdd_exceeds_gate=float(np.mean(all_mdds >= cfg.max_mdd)),
    )


def run_execution_perturbation(
    *,
    positions: NDArray[np.float64],
    market_returns: NDArray[np.float64],
    periods_per_year: float,
    cfg: BacktestConfig,
    rng: np.random.Generator | None = None,
) -> ExecutionPerturbationResult:
    """Volatility-adaptive execution perturbation Monte Carlo.

    Perturbs OOS execution with:
    - Scale-invariant slippage jitter proportional to realized |market_return| / median(|r|).
    - Random dropped trade episodes (missed fills / outlier concentration test).
    - Random 1-bar delayed entry/exit episodes (fill latency sensitivity test).
    """
    gen = rng if rng is not None else np.random.default_rng(cfg.mc_random_state + 1)
    pos = np.asarray(positions, dtype=np.float64)
    mkt = np.asarray(market_returns, dtype=np.float64)
    n = len(pos)
    n_sim = min(int(cfg.mc_n_simulations), _MAX_PERTURB_SIMS)

    friction = FrictionCostModel(cfg.fee_bps, cfg.slippage_bps)
    obs_net = friction.net_returns(pos * mkt, pos)
    obs_sharpe = _sharpe(obs_net, periods_per_year)
    obs_mdd = _max_drawdown(obs_net)
    episodes = _extract_episodes(pos)
    n_ep = len(episodes)

    if n < 3 or n_ep == 0:
        return ExecutionPerturbationResult(
            n_simulations=n_sim,
            n_trade_episodes=n_ep,
            slippage_jitter_cv=float(cfg.mc_slippage_jitter_cv),
            drop_trade_prob=float(cfg.mc_drop_trade_prob),
            delay_bar_prob=float(cfg.mc_delay_bar_prob),
            observed_net_sharpe=obs_sharpe,
            net_sharpe_p05=obs_sharpe,
            net_sharpe_p50=obs_sharpe,
            net_sharpe_p95=obs_sharpe,
            mdd_p50=obs_mdd,
            mdd_p95=obs_mdd,
            survival_rate_sharpe_gate=1.0 if obs_sharpe > cfg.min_net_sharpe else 0.0,
            survival_rate_positive=1.0 if obs_sharpe > 0.0 else 0.0,
        )

    abs_mkt = np.abs(mkt)
    nz = abs_mkt[abs_mkt > 0.0]
    med_vol = float(np.median(nz)) if nz.size > 0 else 1.0
    rel_vol = np.clip(abs_mkt / max(med_vol, 1e-12), 0.25, 4.0)

    fee_rate = float(cfg.fee_bps) * 1e-4
    slip_rate = float(cfg.slippage_bps) * 1e-4
    cv = float(cfg.mc_slippage_jitter_cv)
    sigma_ln = float(np.sqrt(np.log1p(cv * cv))) if cv > 0.0 else 0.0
    mu_ln = -0.5 * sigma_ln * sigma_ln

    # Pre-encode episode ids (-1 = flat) for fast vectorized perturbation
    ep_starts = np.array([s for s, _ in episodes], dtype=np.int64)
    ep_ends = np.array([e for _, e in episodes], dtype=np.int64)

    sim_sharpes = np.empty(n_sim, dtype=np.float64)
    sim_mdds = np.empty(n_sim, dtype=np.float64)

    p_drop = float(cfg.mc_drop_trade_prob)
    p_delay = float(cfg.mc_delay_bar_prob)

    for i in range(n_sim):
        drops = gen.random(n_ep) < p_drop if p_drop > 0.0 else np.zeros(n_ep, dtype=bool)
        delays = gen.random(n_ep) < p_delay if p_delay > 0.0 else np.zeros(n_ep, dtype=bool)
        if not np.any(drops) and not np.any(delays):
            p_sim = pos
        else:
            p_sim = np.zeros(n, dtype=np.float64)
            for k in range(n_ep):
                if drops[k]:
                    continue
                s, e = int(ep_starts[k]), int(ep_ends[k])
                if delays[k]:
                    s_d = min(s + 1, n)
                    e_d = min(e + 1, n)
                    length = e_d - s_d
                    if length > 0:
                        p_sim[s_d:e_d] = pos[s : s + length]
                else:
                    p_sim[s:e] = pos[s:e]

        delta_w = np.abs(np.diff(p_sim, prepend=0.0))
        if slip_rate > 0.0:
            if sigma_ln > 0.0:
                jitter = np.ones(n, dtype=np.float64)
                nz_idx = np.flatnonzero(delta_w > 0.0)
                if nz_idx.size > 0:
                    jitter[nz_idx] = gen.lognormal(mean=mu_ln, sigma=sigma_ln, size=nz_idx.size)
            else:
                jitter = 1.0
            cost = delta_w * (fee_rate + slip_rate * rel_vol * jitter)
        else:
            cost = delta_w * fee_rate

        net = p_sim * mkt - cost
        sim_sharpes[i] = _sharpe(net, periods_per_year)
        sim_mdds[i] = _max_drawdown(net)

    sh_p05, sh_p50, sh_p95 = np.quantile(sim_sharpes, [0.05, 0.50, 0.95])
    md_p50, md_p95 = np.quantile(sim_mdds, [0.50, 0.95])
    return ExecutionPerturbationResult(
        n_simulations=n_sim,
        n_trade_episodes=n_ep,
        slippage_jitter_cv=cv,
        drop_trade_prob=p_drop,
        delay_bar_prob=p_delay,
        observed_net_sharpe=obs_sharpe,
        net_sharpe_p05=float(sh_p05),
        net_sharpe_p50=float(sh_p50),
        net_sharpe_p95=float(sh_p95),
        mdd_p50=float(md_p50),
        mdd_p95=float(md_p95),
        survival_rate_sharpe_gate=float(np.mean(sim_sharpes > cfg.min_net_sharpe)),
        survival_rate_positive=float(np.mean(sim_sharpes > 0.0)),
    )


def run_permutation_test(
    *,
    positions: NDArray[np.float64],
    market_returns: NDArray[np.float64],
    periods_per_year: float,
    cfg: BacktestConfig,
    rng: np.random.Generator | None = None,
) -> PermutationTestResult:
    """Circular block-shift permutation null test preserving autocorrelation and turnover."""
    gen = rng if rng is not None else np.random.default_rng(cfg.mc_random_state + 2)
    pos = np.asarray(positions, dtype=np.float64)
    mkt = np.asarray(market_returns, dtype=np.float64)
    n = len(pos)
    n_perm = min(int(cfg.mc_n_simulations), _MAX_PERM_SIMS)

    friction = FrictionCostModel(cfg.fee_bps, cfg.slippage_bps)
    obs_net = friction.net_returns(pos * mkt, pos)
    obs_sharpe = _sharpe(obs_net, periods_per_year)

    guard = max(20, int(0.05 * n))
    if n <= 2 * guard + 1:
        guard = max(1, n // 4)
    if n < 6 or n - guard <= guard:
        return PermutationTestResult(
            n_permutations=0,
            guard_bars=guard,
            observed_net_sharpe=obs_sharpe,
            null_sharpe_mean=0.0,
            null_sharpe_std=0.0,
            null_sharpe_p95=0.0,
            p_value=1.0,
            z_score=0.0,
        )

    shifts = gen.integers(guard, n - guard, size=n_perm)
    one_way_cost = float(cfg.fee_bps + cfg.slippage_bps) * 1e-4
    # Precompute circularly padded position and trade-delta arrays for O(1) slice per shift
    pos_2x = np.concatenate((pos, pos))
    delta_base = np.abs(np.diff(pos, prepend=pos[-1]))
    delta_2x = np.concatenate((delta_base, delta_base))

    null_sharpes = np.empty(n_perm, dtype=np.float64)
    sqrt_ppy = float(np.sqrt(periods_per_year))
    for i, s in enumerate(shifts):
        start = n - int(s)
        p_rot = pos_2x[start : start + n]
        # Exact bar-0 opening cost from flat (matching FrictionCostModel prepend=0.0)
        c_rot = delta_2x[start : start + n].copy()
        c_rot[0] = abs(p_rot[0])
        net = p_rot * mkt - c_rot * one_way_cost
        std = float(np.std(net, ddof=1))
        null_sharpes[i] = float(np.mean(net) / std * sqrt_ppy) if std > 1e-15 else 0.0

    null_mean = float(np.mean(null_sharpes))
    null_std = float(np.std(null_sharpes, ddof=1)) if n_perm >= 2 else 0.0
    null_p95 = float(np.quantile(null_sharpes, 0.95))
    # Phipson-Smyth unbiased empirical p-value
    p_val = float((1 + int(np.sum(null_sharpes >= obs_sharpe))) / (n_perm + 1))
    z_score = float((obs_sharpe - null_mean) / null_std) if null_std > 1e-12 else 0.0

    return PermutationTestResult(
        n_permutations=n_perm,
        guard_bars=guard,
        observed_net_sharpe=obs_sharpe,
        null_sharpe_mean=null_mean,
        null_sharpe_std=null_std,
        null_sharpe_p95=null_p95,
        p_value=p_val,
        z_score=z_score,
    )


def run_oos_monte_carlo(
    *,
    positions: NDArray[np.float64],
    market_returns: NDArray[np.float64],
    net_returns: NDArray[np.float64],
    periods_per_year: float,
    cfg: BacktestConfig,
    timestamps: NDArray[np.datetime64] | None = None,
) -> MonteCarloReport:
    """Run all three Phase 07 Monte Carlo robustness checks on aligned OOS series."""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be > 0")
    n = len(positions)
    if len(market_returns) != n or len(net_returns) != n:
        raise ValueError("length mismatch between Monte Carlo inputs")

    seed_seq = np.random.SeedSequence(cfg.mc_random_state)
    rng_boot, rng_pert, rng_perm = (np.random.default_rng(s) for s in seed_seq.spawn(3))

    boot = run_block_bootstrap(
        net_returns=net_returns,
        periods_per_year=periods_per_year,
        cfg=cfg,
        timestamps=timestamps,
        rng=rng_boot,
    )
    pert = run_execution_perturbation(
        positions=positions,
        market_returns=market_returns,
        periods_per_year=periods_per_year,
        cfg=cfg,
        rng=rng_pert,
    )
    perm = run_permutation_test(
        positions=positions,
        market_returns=market_returns,
        periods_per_year=periods_per_year,
        cfg=cfg,
        rng=rng_perm,
    )
    return MonteCarloReport(
        n_bars=n,
        periods_per_year=float(periods_per_year),
        random_state=int(cfg.mc_random_state),
        block_bootstrap=boot,
        execution_perturbation=pert,
        permutation_test=perm,
    )
