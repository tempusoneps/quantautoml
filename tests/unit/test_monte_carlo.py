"""Fast schema, import, and interface contract tests for Phase 07 Monte Carlo."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.backtest import (
    BlockBootstrapResult,
    ExecutionPerturbationResult,
    MonteCarloReport,
    OOSBacktestRunner,
    PermutationTestResult,
    run_block_bootstrap,
    run_execution_perturbation,
    run_oos_monte_carlo,
    run_permutation_test,
)
from quantautoml.common.config import BacktestConfig
from quantautoml.pipeline import PipelineResult
from quantautoml.stages.backtest import BacktestOutcome


def test_backtest_config_monte_carlo_defaults_and_bounds() -> None:
    cfg = BacktestConfig()
    assert cfg.mc_enabled is True
    assert cfg.mc_n_simulations == 2000
    assert cfg.mc_block_size is None
    assert cfg.mc_slippage_jitter_cv == 0.5
    assert cfg.mc_drop_trade_prob == 0.05
    assert cfg.mc_delay_bar_prob == 0.05
    assert cfg.mc_random_state == 42

    with pytest.raises(ValidationError):
        BacktestConfig(mc_n_simulations=10)
    with pytest.raises(ValidationError):
        BacktestConfig(mc_drop_trade_prob=0.5)
    with pytest.raises(ValidationError):
        BacktestConfig(mc_delay_bar_prob=0.5)
    with pytest.raises(ValidationError):
        BacktestConfig(mc_block_size=0)


def test_run_oos_monte_carlo_contract_and_determinism() -> None:
    n = 60
    cfg = BacktestConfig(mc_n_simulations=50, mc_random_state=7)
    pos = np.zeros(n, dtype=np.float64)
    pos[5:20] = 1.0
    pos[30:45] = -1.0
    mkt = np.linspace(-0.002, 0.003, n, dtype=np.float64)
    net = pos * mkt
    ts = np.arange("2025-01-01", "2025-03-02", dtype="datetime64[D]")[:n].astype("datetime64[s]")

    r1 = run_oos_monte_carlo(
        positions=pos,
        market_returns=mkt,
        net_returns=net,
        periods_per_year=252.0,
        cfg=cfg,
        timestamps=ts,
    )
    r2 = run_oos_monte_carlo(
        positions=pos,
        market_returns=mkt,
        net_returns=net,
        periods_per_year=252.0,
        cfg=cfg,
        timestamps=ts,
    )
    assert isinstance(r1, MonteCarloReport)
    assert isinstance(r1.block_bootstrap, BlockBootstrapResult)
    assert isinstance(r1.execution_perturbation, ExecutionPerturbationResult)
    assert isinstance(r1.permutation_test, PermutationTestResult)
    assert r1.model_dump() == r2.model_dump()
    assert 0.0 <= r1.block_bootstrap.prob_loss <= 1.0
    assert 0.0 <= r1.execution_perturbation.survival_rate_positive <= 1.0
    assert 0.0 < r1.permutation_test.p_value <= 1.0


def test_monte_carlo_edge_cases_and_stage_contracts() -> None:
    cfg = BacktestConfig(mc_n_simulations=50, mc_random_state=42)
    zeros = np.zeros(5, dtype=np.float64)
    boot = run_block_bootstrap(net_returns=zeros, periods_per_year=252.0, cfg=cfg)
    pert = run_execution_perturbation(
        positions=zeros, market_returns=zeros, periods_per_year=252.0, cfg=cfg
    )
    perm = run_permutation_test(
        positions=zeros, market_returns=zeros, periods_per_year=252.0, cfg=cfg
    )
    assert boot.n_observations == 5
    assert pert.n_trade_episodes == 0
    assert perm.p_value == 1.0

    with pytest.raises(ValueError):
        run_oos_monte_carlo(
            positions=zeros,
            market_returns=zeros[:-1],
            net_returns=zeros,
            periods_per_year=252.0,
            cfg=cfg,
        )

    runner = OOSBacktestRunner(cfg)
    assert runner.last_monte_carlo is None
    assert "monte_carlo" in BacktestOutcome.__dataclass_fields__
    assert "monte_carlo_report" in PipelineResult.__dataclass_fields__
