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

## Tùy biến chọn tổ hợp (Phase 04)

Mặc định Phase 04 dùng `SimpleEnsembleSelector` (`Equal Weights 1/K` vs `Best Single` kèm cổng Hurdle trên `Cal-A`). Nếu cần cơ chế trọng số riêng, bạn có thể thay bước gọi `SimpleEnsembleSelector` trong custom stage hoặc trả về một `EnsembleWeightsResult` với vector `weights` đã chuẩn hóa tổng bằng `1.0`.

## Thêm Execution Stage tùy biến (`BaseExecutionStage`)

Tầng Execution (`src/quantautoml/execution/`) sử dụng kiến trúc `ExecutionPipeline` gồm chuỗi các `BaseExecutionStage` nhân quả (tương tự `FeatureFunnel`). Mọi tín hiệu trung gian (như `regime_cluster`, `p_win` từ Meta-Labeling, hoặc hành động từ Offline RL) được trao đổi qua `state.signals: dict[str, float]` mà không cần sửa `stages/base.py`:

```python
from typing import ClassVar, Self

from quantautoml.execution import (
    BaseExecutionStage,
    ExecutionPipeline,
    ExecutionState,
    StageFitContext,
    StageSpec,
    register_execution_stage,
)
from quantautoml.execution.stages import StageKind


class MetaLabelGateStage(BaseExecutionStage):
    """Ví dụ stage Meta-Labeling (hoặc Regime Clustering / Offline RL) dùng state.signals."""

    name: ClassVar[str] = "meta_label_gate"
    kind: ClassVar[StageKind] = "regime"

    def __init__(self, min_p_win: float = 0.55) -> None:
        self.min_p_win = float(min_p_win)

    def fit(self, ctx: StageFitContext) -> Self:
        # RULE-1: ExecutionPipeline.fit() đã chặn val/validation/oos/test bằng DataLeakageError.
        # Chỉ học ngưỡng/mô hình phụ trợ từ ctx.cal_segments (cal_a, cal_b).
        return self

    def reset(self) -> None:
        return None

    def step(self, state: ExecutionState) -> None:
        p_win = float(state.bar.proba.max()) if state.bar.proba is not None else 0.0
        state.signals["meta_p_win"] = p_win
        if state.prev_weight == 0.0 and p_win < self.min_p_win:
            state.weight = 0.0

    def to_spec(self) -> StageSpec:
        return StageSpec(kind=self.kind, name=self.name, params={"min_p_win": self.min_p_win})


register_execution_stage(MetaLabelGateStage)

# Lắp ghép vào ExecutionPipeline (bảo toàn Batch == Streaming parity < 1e-12):
# pipeline = ExecutionPipeline([edge_stage, policy_stage, MetaLabelGateStage(0.55), turnover_stage])
# pipeline.fit(StageFitContext(cal_segments=(("cal_a", cal_a_ctx, y_cal_a),), periods_per_year=12000.0))
```

- Gọi `build_stage_from_spec(spec)` (từ `quantautoml.execution.stages`) để tái dựng bất kỳ stage nào đã đăng ký trong `EXECUTION_STAGE_REGISTRY`.
- Khi cần thay đổi/tắt `VolatilityTargetStage` ở cấp config mà không viết stage mới, dùng `execution.pipeline_preset = "pure_proba"` (hoặc `"standard"`).

## Điểm mở rộng có sẵn

`BaseFeatureFilter` (features), `BaseGBDCandidate` (models), `BaseExecutionStage` / `EXECUTION_STAGE_REGISTRY` / `ExecutionPipeline`, `BaseOrderPolicy`, `BaseRiskOverlay` (execution).

## Giới hạn đã biết

- Bundle ONNX ghi nhiệt độ `T`, nên calibrator thay thế phải trả `CalibrationResult` tương thích.
- Ba runner backtest (`OOSBacktestRunner`, `RealWorldBacktestRunner`, `WalkForwardOOSRunner`) chưa có giao diện chung.
- Package tầng không được import `quantautoml.stages` hay `quantautoml.pipeline`.
