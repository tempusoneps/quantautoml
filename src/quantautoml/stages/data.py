"""Phase 01: data ingestion, task inference and adaptive temporal split."""

from __future__ import annotations

from dataclasses import dataclass
import time

from quantautoml.artifacts import dump_json, phase_record, rel, save_segment
from quantautoml.common.exceptions import FeatureSelectionError
from quantautoml.common.types import Dataset, SplitResult
from quantautoml.data.ingestion import DataIngestion
from quantautoml.data.splitter import AdaptiveTimeSeriesSplitter
from quantautoml.stages.context import RunContext, log_step


@dataclass(frozen=True)
class DataOutcome:
    dataset: Dataset
    split: SplitResult
    phase: dict[str, object]


def run_data_stage(ctx: RunContext) -> DataOutcome:
    cfg, out = ctx.cfg, ctx.out
    data_dir = out / "01_data"
    segments_dir = data_dir / "segments"
    t0 = time.perf_counter()
    dataset = DataIngestion(cfg).load()
    log_step(
        "01_data",
        "ingestion",
        t0,
        f"{dataset.X.shape[0]} rows, {dataset.X.shape[1]} features",
    )
    if cfg.features is not None and dataset.X.shape[1] < cfg.features.min_features:
        raise FeatureSelectionError(
            f"01_data: dataset has {dataset.X.shape[1]} features < "
            f"features.min_features={cfg.features.min_features}. Stopping pipeline."
        )

    t0 = time.perf_counter()
    split = AdaptiveTimeSeriesSplitter(
        static_ratios=cfg.split.static_ratios
    ).split(dataset, cfg.split.horizon_h)
    log_step("01_data", "split", t0, split.report.mode.value)

    t0 = time.perf_counter()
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
    log_step("01_data", "save_segments", t0, f"{len(segments)} segments")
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
