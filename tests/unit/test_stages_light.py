"""Stage-level contracts that need no model training (fast)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import quantautoml.pipeline as pipeline
from quantautoml.pipeline import run_pipeline
from quantautoml.stages import (
    RunContext,
    run_backtest_stage,
    run_data_stage,
    run_ensemble_stage,
    run_execution_stage,
    run_features_stage,
    run_models_stage,
    run_packaging_stage,
)
from quantautoml.stages import candidates as cand_mod


def test_data_stage_writes_reports_and_segments(tmp_path: Path, make_frames, build_config) -> None:
    feats, labels = make_frames(n=3000)
    ctx = RunContext(cfg=build_config(feats, labels, horizon_h=21), out=tmp_path)
    outcome = run_data_stage(ctx)
    for name in ("01_ingestion_report.json", "02_task.json", "03_split_report.json"):
        assert (tmp_path / "01_data" / name).is_file()
    assert (tmp_path / "01_data" / "segments" / "train.npz").is_file()
    assert outcome.phase["phase"] == "01_data" and outcome.phase["status"] == "completed"


def test_skipped_stages_compose_without_run_pipeline(tmp_path: Path, make_frames, build_config) -> None:
    feats, labels = make_frames(n=3000)
    ctx = RunContext(cfg=build_config(feats, labels, horizon_h=21), out=tmp_path)
    data = run_data_stage(ctx)
    assert data.split.train.X.shape[0] > 0
    f = run_features_stage(ctx, data.dataset, data.split)
    m = run_models_stage(ctx, data.dataset, data.split, f.funnel)
    e = run_ensemble_stage(ctx, data.dataset, data.split, f.funnel, m.tuning_result)
    p = run_packaging_stage(ctx, data.dataset, data.split, f.funnel, m.tuning_result, None, None)
    x = run_execution_stage(ctx, p.bundle_manifest)
    b = run_backtest_stage(ctx, data.dataset, data.split, p.bundle_dir, p.bundle_manifest, x.positions)
    assert f.funnel is None
    assert [s.phase["status"] for s in (f, m, e, p, b)] == ["skipped"] * 5
    assert x.phase is None and x.positions is None
    assert b.phase == {"phase": "07_backtest", "status": "skipped", "artifacts": {}}


def test_manifest_lists_phases_in_order_and_skips_dirs(tmp_path: Path, make_frames, build_config) -> None:
    feats, labels = make_frames(n=3000)
    out = tmp_path / "out"
    run_pipeline(build_config(feats, labels, horizon_h=21), out)
    phases = json.loads((out / "00_run_manifest.json").read_text())["phases"]
    assert [p["phase"] for p in phases] == [
        "01_data", "02_features", "03_models", "04_ensemble", "05_packaging", "07_backtest",
    ]
    assert [p["status"] for p in phases[1:]] == ["skipped"] * 5
    for d in ("02_features", "03_models", "04_ensemble", "05_packaging", "06_execution", "07_backtest"):
        assert not (out / d).exists()


def test_failing_stage_leaves_no_manifest(
    tmp_path: Path, make_frames, build_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "run_ensemble_stage", boom)
    feats, labels = make_frames(n=3000)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="boom"):
        run_pipeline(build_config(feats, labels, horizon_h=21), out)
    assert not (out / "00_run_manifest.json").exists()


def test_old_private_aliases_point_at_stage_helpers() -> None:
    assert pipeline._get_candidate_scores is cand_mod.candidate_scores
    assert pipeline._get_candidate_probs is cand_mod.candidate_probs
    assert pipeline._fit_oof_candidates is cand_mod.fit_oof_candidates
    assert pipeline._model_classes is cand_mod.model_classes
