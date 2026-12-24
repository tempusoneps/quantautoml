"""Friction-aware blind OOS backtesting."""

from quantautoml.backtest.buffer import HysteresisBuffer
from quantautoml.backtest.diagnostics import (
    ExecutionDiagnostic,
    SegmentDiagnostic,
    diagnose_run_dir,
    evaluate_bundle_segments,
)
from quantautoml.backtest.evaluator import OOSMetrics, evaluate_oos_performance
from quantautoml.backtest.friction import FrictionCostModel
from quantautoml.backtest.monte_carlo import (
    BlockBootstrapResult,
    ExecutionPerturbationResult,
    MonteCarloReport,
    PermutationTestResult,
    run_block_bootstrap,
    run_execution_perturbation,
    run_oos_monte_carlo,
    run_permutation_test,
)
from quantautoml.backtest.realworld_runner import RealWorldBacktestRunner, RealWorldMetrics
from quantautoml.backtest.runner import OOSBacktestRunner
from quantautoml.backtest.walkforward import (
    WalkForwardOOSReport,
    WalkForwardOOSRunner,
    WalkForwardWindowResult,
    WalkForwardWindowSpec,
    generate_walkforward_windows,
)

__all__ = [
    "BlockBootstrapResult",
    "ExecutionDiagnostic",
    "ExecutionPerturbationResult",
    "FrictionCostModel",
    "HysteresisBuffer",
    "MonteCarloReport",
    "OOSBacktestRunner",
    "OOSMetrics",
    "PermutationTestResult",
    "RealWorldBacktestRunner",
    "RealWorldMetrics",
    "SegmentDiagnostic",
    "WalkForwardOOSReport",
    "WalkForwardOOSRunner",
    "WalkForwardWindowResult",
    "WalkForwardWindowSpec",
    "diagnose_run_dir",
    "evaluate_bundle_segments",
    "evaluate_oos_performance",
    "generate_walkforward_windows",
    "run_block_bootstrap",
    "run_execution_perturbation",
    "run_oos_monte_carlo",
    "run_permutation_test",
]
