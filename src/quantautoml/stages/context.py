"""Shared run context handed to every stage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from quantautoml.common.config import PipelineConfig


@dataclass(frozen=True)
class RunContext:
    cfg: PipelineConfig
    out: Path
