# Mở rộng pipeline (v1.2)

`run_pipeline()` chỉ điều phối: mỗi pha là một hàm công khai trong `quantautoml.stages`, nhận `RunContext(cfg, out)` cùng kết quả các stage trước và trả về một `*Outcome` (dataclass bất biến, có trường `phase` là bản ghi manifest).

| Stage | Hàm | Outcome |
|---|---|---|
| 01 data | `run_data_stage(ctx)` | `DataOutcome(dataset, split, phase)` |
| 02 features | `run_features_stage(ctx, dataset, split)` | `FeaturesOutcome(funnel, phase)` |
| 03 models | `run_models_stage(ctx, dataset, split, funnel)` | `ModelsOutcome(tournament_result, decision_report, tuning_result, phase)` |
| 04 ensemble | `run_ensemble_stage(ctx, dataset, split, funnel, tuning_result)` | `EnsembleOutcome(ensemble_result, calibration_result, phase)` |
| 05 packaging | `run_packaging_stage(...)` | `PackagingOutcome(bundle_manifest, bundle_dir, phase)` |
| 06 execution | `run_execution_stage(ctx, bundle_manifest)` | `ExecutionOutcome(positions, phase)` (`phase=None` khi tắt) |
| 07 backtest | `run_backtest_stage(...)` | `BacktestOutcome(metrics, realworld, phase)` |

## Thay hoặc ghép lại một pha

Tự gọi các stage theo thứ tự mong muốn (không cần `run_pipeline`), thay một stage bằng hàm cùng chữ ký/Outcome của bạn, rồi ghi manifest:

```python
from quantautoml.artifacts import dump_json, rel
from quantautoml.stages import RunContext, run_data_stage, run_features_stage

ctx = RunContext(cfg=cfg, out=out)
data = run_data_stage(ctx)
features = run_features_stage(ctx, data.dataset, data.split)
dump_json(out / "00_run_manifest.json", {"config": "config.toml", "phases": [data.phase, features.phase]})
```

Helper ghi artifact nằm ở `quantautoml.artifacts` (`dump_json`, `rel`, `save_segment`, `phase_record`, `skipped_phase`...).

## Thay solver trọng số ensemble

```python
from quantautoml.ensemble import BootstrapShrinkageEngine

engine = BootstrapShrinkageEngine(cfg.ensemble, optimizer_factory=lambda c: MyOptimizer(c))
```

`MyOptimizer.optimize(predictions, y_true)` trả về mảng trọng số `float32` độ dài K. Mặc định là `SmoothSLSQPOptimizer`.

## Điểm mở rộng có sẵn

`BaseFeatureFilter` (features), `BaseGBDCandidate` (models), `BaseOrderPolicy`, `BaseRiskOverlay` (execution).

## Giới hạn đã biết

- Bundle ONNX ghi nhiệt độ `T`, nên calibrator thay thế phải trả `CalibrationResult` tương thích.
- Ba runner backtest (`OOSBacktestRunner`, `RealWorldBacktestRunner`, `WalkForwardOOSRunner`) chưa có giao diện chung.
- Package tầng không được import `quantautoml.stages` hay `quantautoml.pipeline`.
