"""Artifact writers extracted from pipeline.py keep their behaviour and old private aliases."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np

import quantautoml.pipeline as pipeline
from quantautoml import artifacts
from quantautoml.common.config import PipelineConfig
from quantautoml.common.types import Segment


def _segment(n: int = 6) -> Segment:
    ts = np.datetime64("2024-01-01T00:00:00", "us") + np.arange(n).astype("timedelta64[s]")
    return Segment(
        X=np.arange(n * 2, dtype=np.float32).reshape(n, 2),
        y=np.arange(n, dtype=np.int32) % 2,
        labels_aux={},
        timestamps=ts,
        index=np.arange(n, dtype=np.int64),
    )


def test_rel_returns_posix_relative(tmp_path: Path) -> None:
    assert artifacts.rel(tmp_path / "a" / "b.json", tmp_path) == "a/b.json"


def test_dump_json_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "x" / "y" / "r.json"
    artifacts.dump_json(path, {"k": 1})
    assert json.loads(path.read_text()) == {"k": 1}


def test_save_segment_roundtrip_keeps_X_y_timestamps_index(tmp_path: Path) -> None:
    seg = _segment()
    path = tmp_path / "s" / "train.npz"
    artifacts.save_segment(path, seg)
    with np.load(path) as z:
        np.testing.assert_array_equal(z["X"], seg.X)
        np.testing.assert_array_equal(z["y"], seg.y)
        np.testing.assert_array_equal(z["timestamps"], seg.timestamps)
        np.testing.assert_array_equal(z["index"], seg.index)


def test_dict_to_toml_roundtrips_through_tomllib() -> None:
    cfg = PipelineConfig.model_validate(
        {"data": {"features_path": "f.parquet"}, "split": {"horizon_h": 5}}
    )
    dumped = cfg.model_dump(mode="json")
    parsed = tomllib.loads(artifacts.dict_to_toml(dumped))

    def drop_none(d: dict) -> dict:
        return {k: drop_none(v) if isinstance(v, dict) else v for k, v in d.items() if v is not None}

    assert parsed == drop_none(dumped)


def test_phase_record_and_skipped_phase_shapes() -> None:
    assert artifacts.phase_record("01_data", {"a": "b"}) == {
        "phase": "01_data", "status": "completed", "artifacts": {"a": "b"},
    }
    assert artifacts.skipped_phase("02_features") == {
        "phase": "02_features", "status": "skipped", "artifacts": {},
    }


def test_pipeline_module_still_exports_private_aliases() -> None:
    assert pipeline._dump_json is artifacts.dump_json
    assert pipeline._rel is artifacts.rel
    assert pipeline._save_segment is artifacts.save_segment
    assert pipeline._save_config_snapshot is artifacts.save_config_snapshot
