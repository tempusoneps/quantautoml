"""Phase 01: data ingestion, task inference and adaptive temporal split."""

from __future__ import annotations

from dataclasses import dataclass

from quantautoml.artifacts import dump_json, phase_record, rel, save_segment
from quantautoml.common.types import Dataset, SplitResult
from quantautoml.data.ingestion import DataIngestion
from quantautoml.data.splitter import AdaptiveTimeSeriesSplitter
from quantautoml.stages.context import RunContext


@dataclass(frozen=True)
class DataOutcome:
    dataset: Dataset
    split: SplitResult
    phase: dict[str, object]


def run_data_stage(ctx: RunContext) -> DataOutcome:
    cfg, out = ctx.cfg, ctx.out
    data_dir = out / "01_data"
    segments_dir = data_dir / "segments"
    dataset = DataIngestion(cfg).load()
    split = AdaptiveTimeSeriesSplitter(
        static_ratios=cfg.split.static_ratios
    ).split(dataset, cfg.split.horizon_h)

    ingestion_path = data_dir / "01_ingestion_report.json"
    task_path = data_dir / "02_task.json"
    split_path = data_dir / "03_split_report.json"
    dump_json(ingestion_path, dataset.report.to_dict())
    dump_json(
        task_path,
        {
            "task_type": dataset.task_type.value,
            "classes": None if dataset.classes_ is None else dataset.classes_.tolist(),
            "feature_names": list(dataset.feature_names),
        },
    )
    dump_json(split_path, split.report.to_dict())
    segments = {"train": split.train, "val": split.val, "oos": split.oos}
    if split.cal_a is not None and split.cal_b is not None:
        segments |= {"cal_a": split.cal_a, "cal_b": split.cal_b}
    for name, seg in segments.items():
        save_segment(segments_dir / f"{name}.npz", seg)
    phase = phase_record(
        "01_data",
        {
            "ingestion_report": rel(ingestion_path, out),
            "task": rel(task_path, out),
            "split_report": rel(split_path, out),
            "segments_dir": rel(segments_dir, out),
        },
    )
    return DataOutcome(dataset=dataset, split=split, phase=phase)
