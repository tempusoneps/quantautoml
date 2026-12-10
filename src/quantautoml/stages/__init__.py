"""Pipeline stages: one public ``run_<phase>_stage`` function per phase."""

from quantautoml.stages.backtest import BacktestOutcome, run_backtest_stage
from quantautoml.stages.context import RunContext
from quantautoml.stages.data import DataOutcome, run_data_stage
from quantautoml.stages.ensemble import (
    CalibrationInputs,
    EnsembleOutcome,
    prepare_calibration_inputs,
    run_ensemble_stage,
)
from quantautoml.stages.execution import ExecutionOutcome, run_execution_stage
from quantautoml.stages.features import FeaturesOutcome, run_features_stage
from quantautoml.stages.models import ModelsOutcome, run_models_stage
from quantautoml.stages.packaging import PackagingOutcome, run_packaging_stage

__all__ = [
    "BacktestOutcome",
    "CalibrationInputs",
    "DataOutcome",
    "EnsembleOutcome",
    "ExecutionOutcome",
    "FeaturesOutcome",
    "ModelsOutcome",
    "PackagingOutcome",
    "RunContext",
    "prepare_calibration_inputs",
    "run_backtest_stage",
    "run_data_stage",
    "run_ensemble_stage",
    "run_execution_stage",
    "run_features_stage",
    "run_models_stage",
    "run_packaging_stage",
]
