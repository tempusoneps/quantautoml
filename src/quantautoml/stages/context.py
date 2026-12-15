"""Shared run context and progress logging helper handed to every stage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

from quantautoml.common.config import PipelineConfig


@dataclass(frozen=True)
class RunContext:
    cfg: PipelineConfig
    out: Path


def log_step(phase: str, step: str, t0: float, detail: str = "") -> None:
    """Print a single-line progress and duration log: ``[XX_phase] step: detail (0.00s)``."""
    elapsed = time.perf_counter() - t0
    suffix = f": {detail}" if detail else ""
    print(f"[{phase}] {step}{suffix} ({elapsed:.2f}s)", flush=True)
