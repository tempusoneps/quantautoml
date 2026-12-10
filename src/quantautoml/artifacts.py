"""Artifact writers shared by pipeline stages (JSON, segments, config snapshot, manifest records)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quantautoml.common.config import PipelineConfig
from quantautoml.common.types import Segment


def rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def dump_json(path: Path, payload: dict[str, object] | list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_segment(path: Path, seg: Segment) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "X": seg.X,
        "timestamps": seg.timestamps,
        "index": seg.index,
    }
    if seg.y is not None:
        arrays["y"] = seg.y
    np.savez(path, **arrays)


def save_config_snapshot(dest: Path, cfg: PipelineConfig, src_path: Path | None) -> None:
    """Persist the run's config.toml inside ``out_dir`` for reproducibility and comparison."""
    if src_path is not None and src_path.is_file():
        if src_path.resolve() != dest.resolve():
            dest.write_text(src_path.read_text(encoding="utf-8"), encoding="utf-8")
        return
    dest.write_text(dict_to_toml(cfg.model_dump(mode="json")), encoding="utf-8")


def _toml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_scalar(v) for v in value) + "]"
    return json.dumps(str(value))


def dict_to_toml(data: dict[str, object], prefix: str = "") -> str:
    lines: list[str] = []
    tables: list[tuple[str, dict[str, object]]] = []
    for k, v in data.items():
        if v is None:
            continue
        key = str(k) if str(k).isidentifier() or str(k).isdigit() else json.dumps(str(k))
        if isinstance(v, dict):
            tables.append((f"{prefix}.{key}" if prefix else key, v))
        else:
            lines.append(f"{key} = {_toml_scalar(v)}")
    for tbl_name, tbl_val in tables:
        if lines:
            lines.append("")
        lines.append(f"[{tbl_name}]")
        body = dict_to_toml(tbl_val, prefix=tbl_name).rstrip("\n")
        if body:
            lines.append(body)
    return "\n".join(lines) + "\n"


def phase_record(phase: str, artifacts: dict[str, str]) -> dict[str, object]:
    return {"phase": phase, "status": "completed", "artifacts": artifacts}


def skipped_phase(phase: str) -> dict[str, object]:
    return {"phase": phase, "status": "skipped", "artifacts": {}}
