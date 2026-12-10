"""Reduce one pipeline run directory to a small, comparable dict (refactor safety net)."""

from __future__ import annotations

import json
from pathlib import Path


def _round(value: float) -> float:
    return round(float(value), 6)


def _load(path: Path) -> object | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def digest_run(out: Path) -> dict[str, object]:
    """Files, manifest phases and the key numbers of a finished run under ``out``."""
    files = sorted(
        p.relative_to(out).as_posix()
        for p in out.rglob("*")
        if p.is_file() and p.name != "config.toml"
    )
    manifest = _load(out / "00_run_manifest.json")
    assert isinstance(manifest, dict)
    digest: dict[str, object] = {"files": files, "phases": manifest["phases"]}

    ensemble = _load(out / "04_ensemble" / "01_ensemble_report.json")
    if isinstance(ensemble, dict):
        digest["weights"] = [_round(w) for w in ensemble["weights"]]
    calibration = _load(out / "04_ensemble" / "02_calibration_report.json")
    if isinstance(calibration, dict):
        digest["temperature"] = _round(calibration["temperature"])
    tuning = _load(out / "03_models" / "03_tuning_report.json")
    if isinstance(tuning, dict):
        digest["tuned"] = [
            {"model_name": c["model_name"], "best_ic_sharpe": _round(c["best_ic_sharpe"])}
            for c in tuning["tuned_candidates"]
        ]
    bundle = _load(out / "05_packaging" / "bundle" / "bundle_manifest.json")
    if isinstance(bundle, dict):
        digest["max_abs_diff"] = _round(bundle["max_abs_diff"])
    return digest
