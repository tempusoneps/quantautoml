"""Unit tests verifying sub-step progress and duration logs across all pipeline stages."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from quantautoml.common.config import (
    BacktestConfig,
    EnsembleConfig,
    ModelsConfig,
    PackagingConfig,
)
from quantautoml.common.types import Dataset, Segment, SplitMode, SplitResult, TaskType
from quantautoml.models.decision_engine import DecisionType
from quantautoml.stages import (
    CalibrationInputs,
    RunContext,
    run_backtest_stage,
    run_data_stage,
    run_ensemble_stage,
    run_models_stage,
    run_packaging_stage,
)
from quantautoml.stages import backtest as backtest_stage
from quantautoml.stages import ensemble as ensemble_stage
from quantautoml.stages import models as models_stage
from quantautoml.stages import packaging as packaging_stage

_DURATION_RE = re.compile(r"\(\d+\.\d{2}s\)$")


def _dummy_segment(n: int = 20, d: int = 3, start: int = 0) -> Segment:
    rng = np.random.default_rng(start)
    return Segment(
        X=rng.normal(size=(n, d)).astype(np.float32),
        y=rng.integers(0, 2, size=n).astype(np.float32),
        labels_aux={},
        timestamps=np.arange(start, start + n, dtype="datetime64[m]"),
        index=np.arange(start, start + n, dtype=np.int64),
    )


def _dummy_dataset_and_split() -> tuple[Dataset, SplitResult]:
    train = _dummy_segment(20, 3, 0)
    cal_a = _dummy_segment(10, 3, 25)
    cal_b = _dummy_segment(10, 3, 40)
    val = _dummy_segment(10, 3, 55)
    oos = _dummy_segment(10, 3, 70)
    ds = SimpleNamespace(
        X=train.X,
        y=train.y,
        feature_names=("f0", "f1", "f2"),
        task_type=TaskType.BINARY_CLASSIFICATION,
        classes_=np.array([0.0, 1.0], dtype=np.float32),
    )
    rep = SimpleNamespace(mode=SplitMode.STATIC_5WAY)
    split = SplitResult(
        mode=SplitMode.STATIC_5WAY,
        train=train,
        cal_a=cal_a,
        cal_b=cal_b,
        val=val,
        oos=oos,
        oof_folds=None,
        report=rep,  # type: ignore[arg-type]
    )
    return ds, split  # type: ignore[return-value]


def test_data_stage_logs_substeps(
    tmp_path: Path, make_frames, build_config, capsys: pytest.CaptureFixture[str]
) -> None:
    feats, labels = make_frames(n=3000)
    ctx = RunContext(cfg=build_config(feats, labels, horizon_h=21), out=tmp_path)
    run_data_stage(ctx)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[01_data] ")]
    assert [ln.split()[1].rstrip(":") for ln in lines] == ["ingestion", "split", "save_segments"]
    assert all(_DURATION_RE.search(ln) for ln in lines)


def test_models_stage_logs_substeps(
    tmp_path: Path, make_frames, build_config, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    feats, labels = make_frames(n=100)
    cfg = build_config(feats, labels, horizon_h=5).model_copy(update={"models": ModelsConfig()})
    ds, split = _dummy_dataset_and_split()

    class _FakeTournament:
        def __init__(self, *a: object, **k: object) -> None: ...
        def run(self, *a: object, **k: object) -> object:
            return SimpleNamespace(best_per_model={"lightgbm": object()}, model_dump=lambda: {})

    class _FakeDecision:
        def __init__(self, *a: object, **k: object) -> None: ...
        def evaluate(self, *a: object, **k: object) -> object:
            return SimpleNamespace(
                decision=DecisionType.SINGLE_MODEL,
                selected_models=["lightgbm"],
                model_dump=lambda: {},
            )

    class _FakeTuner:
        def __init__(self, *a: object, **k: object) -> None: ...
        def tune(self, *a: object, **k: object) -> object:
            cand = SimpleNamespace(
                model_name="lightgbm",
                best_params={},
                best_score=0.1,
                best_ic_sharpe=0.5,
                complexity_score=1.0,
            )
            return SimpleNamespace(tuned_candidates=[cand], study_summaries={})

    monkeypatch.setattr(models_stage, "ModelTournament", _FakeTournament)
    monkeypatch.setattr(models_stage, "ModelDecisionEngine", _FakeDecision)
    monkeypatch.setattr(models_stage, "DeepOptunaTuner", _FakeTuner)

    run_models_stage(RunContext(cfg=cfg, out=tmp_path), ds, split, None)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[03_models] ")]
    assert [ln.split()[1].rstrip(":") for ln in lines] == ["tournament", "decision", "tuning"]
    assert all(_DURATION_RE.search(ln) for ln in lines)


@pytest.mark.parametrize("enabled", [["catboost"], ["catboost", "catboost"]])
def test_models_stage_skips_tournament_for_single_enabled_model(
    enabled: list[str],
    tmp_path: Path,
    make_frames,
    build_config,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    feats, labels = make_frames(n=100)
    cfg = build_config(feats, labels, horizon_h=5).model_copy(
        update={"models": ModelsConfig(enabled_models=enabled)}
    )
    ds, split = _dummy_dataset_and_split()

    class _ForbiddenTournament:
        def __init__(self, *a: object, **k: object) -> None:
            raise AssertionError("ModelTournament must not run when only one model is enabled")

    class _ForbiddenDecision:
        def __init__(self, *a: object, **k: object) -> None:
            raise AssertionError("ModelDecisionEngine must not run when only one model is enabled")

    seen_selected: list[list[str]] = []

    class _FakeTuner:
        def __init__(self, *a: object, **k: object) -> None: ...
        def tune(self, selected: list[str], *a: object, **k: object) -> object:
            seen_selected.append(list(selected))
            cand = SimpleNamespace(
                model_name=selected[0],
                best_params={},
                best_score=0.1,
                best_ic_sharpe=0.5,
                complexity_score=1.0,
            )
            return SimpleNamespace(tuned_candidates=[cand], study_summaries={})

    monkeypatch.setattr(models_stage, "ModelTournament", _ForbiddenTournament)
    monkeypatch.setattr(models_stage, "ModelDecisionEngine", _ForbiddenDecision)
    monkeypatch.setattr(models_stage, "DeepOptunaTuner", _FakeTuner)

    outcome = run_models_stage(RunContext(cfg=cfg, out=tmp_path), ds, split, None)
    assert outcome.tournament_result is None
    assert outcome.decision_report is not None
    assert outcome.decision_report.decision == DecisionType.SINGLE_MODEL
    assert outcome.decision_report.selected_models == ["catboost"]
    assert seen_selected == [["catboost"]]

    models_dir = tmp_path / "03_models"
    assert not (models_dir / "01_tournament_report.json").exists()
    assert (models_dir / "02_decision_report.json").is_file()
    assert (models_dir / "03_tuning_report.json").is_file()
    assert set(outcome.phase["artifacts"]) == {"decision_report", "tuning_report"}  # type: ignore[arg-type]

    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[03_models] ")]
    assert [ln.split()[1].rstrip(":") for ln in lines] == ["decision", "tuning"]
    assert "tournament skipped" in lines[0]
    assert all(_DURATION_RE.search(ln) for ln in lines)


def test_ensemble_stage_logs_substeps(
    tmp_path: Path, make_frames, build_config, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    feats, labels = make_frames(n=100)
    cfg = build_config(feats, labels, horizon_h=5).model_copy(update={"ensemble": EnsembleConfig()})
    ds, split = _dummy_dataset_and_split()
    fake_cand = SimpleNamespace(model_name="lightgbm")
    tuning_result = SimpleNamespace(tuned_candidates=[fake_cand])

    assert split.cal_a is not None and split.cal_b is not None
    monkeypatch.setattr(
        ensemble_stage,
        "prepare_calibration_inputs",
        lambda *a, **k: CalibrationInputs(split.cal_a, split.cal_b, [fake_cand], [fake_cand]),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        ensemble_stage,
        "candidate_scores",
        lambda cand, X, tt: np.full(len(X), 0.5, dtype=np.float32),
    )
    monkeypatch.setattr(ensemble_stage, "model_classes", lambda cand: [0.0, 1.0])

    class _FakeBootstrap:
        def __init__(self, *a: object, **k: object) -> None: ...
        def fit(self, *a: object, **k: object) -> object:
            return SimpleNamespace(weights=[1.0], model_dump=lambda: {})

    class _FakeCalibrator:
        def __init__(self, *a: object, **k: object) -> None: ...
        def fit(self, *a: object, **k: object) -> None: ...
        def get_result(self) -> object:
            return SimpleNamespace(temperature=1.0, model_dump=lambda: {})
        def calibrate(self, arr: np.ndarray) -> np.ndarray:
            return np.asarray(arr, dtype=np.float32)

    monkeypatch.setattr(ensemble_stage, "BootstrapShrinkageEngine", _FakeBootstrap)
    monkeypatch.setattr(ensemble_stage, "TemperatureCalibrator", _FakeCalibrator)

    run_ensemble_stage(RunContext(cfg=cfg, out=tmp_path), ds, split, None, tuning_result)  # type: ignore[arg-type]
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[04_ensemble] ")]
    assert [ln.split()[1].rstrip(":") for ln in lines] == [
        "prepare_calibration", "weights", "calibration",
    ]
    assert all(_DURATION_RE.search(ln) for ln in lines)


def test_packaging_stage_logs_substeps(
    tmp_path: Path, make_frames, build_config, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    feats, labels = make_frames(n=100)
    cfg = build_config(feats, labels, horizon_h=5).model_copy(
        update={
            "models": ModelsConfig(refit_on_train_cal=True),
            "packaging": PackagingConfig(),
        }
    )
    ds, split = _dummy_dataset_and_split()
    fake_cand = SimpleNamespace(model_name="lightgbm")
    tuning_result = SimpleNamespace(tuned_candidates=[fake_cand])

    monkeypatch.setattr(packaging_stage, "fit_oof_candidates", lambda *a, **k: [fake_cand])
    monkeypatch.setattr(packaging_stage, "model_classes", lambda cand: [0.0, 1.0])

    class _FakeExporter:
        def __init__(self, *a: object, **k: object) -> None: ...
        def export(self, *a: object, **k: object) -> object:
            return SimpleNamespace(bundle_version="1.0")

    monkeypatch.setattr(packaging_stage, "ONNXBundleExporter", _FakeExporter)

    run_packaging_stage(
        RunContext(cfg=cfg, out=tmp_path),
        ds,
        split,
        None,
        tuning_result,  # type: ignore[arg-type]
        SimpleNamespace(),  # type: ignore[arg-type]
        SimpleNamespace(),  # type: ignore[arg-type]
    )
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[05_packaging] ")]
    assert [ln.split()[1].rstrip(":") for ln in lines] == ["refit_train_cal", "onnx_export"]
    assert all(_DURATION_RE.search(ln) for ln in lines)


def test_backtest_stage_logs_substeps(
    tmp_path: Path, make_frames, build_config, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    feats, labels = make_frames(n=100)
    cfg = build_config(feats, labels, horizon_h=5).model_copy(
        update={"packaging": PackagingConfig(), "backtest": BacktestConfig()}
    )
    ds, split = _dummy_dataset_and_split()

    class _FakeBacktestRunner:
        def __init__(self, *a: object, **k: object) -> None: ...
        def run(self, *a: object, **k: object) -> tuple[object, object]:
            return SimpleNamespace(), None

    monkeypatch.setattr(backtest_stage, "OOSBacktestRunner", _FakeBacktestRunner)

    run_backtest_stage(
        RunContext(cfg=cfg, out=tmp_path),
        ds,
        split,
        tmp_path / "05_packaging" / "bundle",
        SimpleNamespace(),  # type: ignore[arg-type]
        None,
    )
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[07_backtest] ")]
    assert [ln.split()[1].rstrip(":") for ln in lines] == ["oos_backtest"]
    assert all(_DURATION_RE.search(ln) for ln in lines)


def test_execution_runner_logs_substeps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from quantautoml.execution import runner as exec_runner

    bundle_dir = tmp_path / "05_packaging" / "bundle"
    seg_dir = tmp_path / "01_data" / "segments"
    bundle_dir.mkdir(parents=True)
    seg_dir.mkdir(parents=True)
    (bundle_dir / "predictor.py").write_text("# stub\n", encoding="utf-8")
    (bundle_dir / "features_schema.json").write_text(
        json.dumps({"input_features": ["Close"]}), encoding="utf-8"
    )
    (bundle_dir / "ensemble_meta.json").write_text(
        json.dumps({"classes": [0.0, 1.0]}), encoding="utf-8"
    )
    for name in ("train", "cal_a", "val", "oos"):
        np.savez(
            seg_dir / f"{name}.npz",
            X=np.linspace(100.0, 110.0, 10, dtype=np.float32).reshape(10, 1),
            y=np.array([0, 1] * 5, dtype=np.float32),
            timestamps=np.arange(0, 10, dtype="datetime64[m]"),
            index=np.arange(10, dtype=np.int64),
        )

    class _FakePredictor:
        def __init__(self, *a: object, **k: object) -> None: ...
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.full((len(X), 2), 0.5, dtype=np.float32)
        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.full(len(X), 0.5, dtype=np.float32)

    monkeypatch.setattr(
        exec_runner, "load_predictor", lambda *a, **k: SimpleNamespace(Predictor=_FakePredictor)
    )

    fake_metrics = SimpleNamespace(model_dump=lambda: {"net_sharpe": 0.1})
    fake_cand = SimpleNamespace(val_metrics=fake_metrics, model_dump=lambda: {"policy_name": "deadzone"})
    fake_artifact = SimpleNamespace(policy_name="deadzone", execution_price="close")
    fake_selection = SimpleNamespace(
        artifact=fake_artifact,
        selected_candidate=fake_cand,
        baseline_val_net_sharpe=0.0,
        hurdle_applied=False,
        candidates=[fake_cand],
    )

    class _FakeSelector:
        def __init__(self, *a: object, **k: object) -> None: ...
        def select(self, *a: object, **k: object) -> object:
            return fake_selection

    class _FakeEngine:
        def generate_batch(self, ctx: object) -> object:
            n = len(ctx.close_px)  # type: ignore[attr-defined]
            return SimpleNamespace(
                target_weights=np.zeros(n, dtype=np.float32),
                edge_bps=np.zeros(n, dtype=np.float32),
                confidence=np.zeros(n, dtype=np.float32),
            )

    monkeypatch.setattr(exec_runner, "PolicySelector", _FakeSelector)
    monkeypatch.setattr(
        exec_runner,
        "export_order_engine",
        lambda artifact, dest: (dest / "02_policy_artifact.json", dest / "order_engine.py"),
    )
    monkeypatch.setattr(exec_runner, "build_engine_from_artifact", lambda artifact: _FakeEngine())
    monkeypatch.setattr(exec_runner, "evaluate_weights_summary", lambda **k: fake_metrics)

    exec_runner.run_execution_on_run_dir(tmp_path)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[06_execution] ")]
    assert [ln.split()[1].rstrip(":") for ln in lines] == [
        "build_contexts", "policy_selection", "export_oos_plan",
    ]
    assert all(_DURATION_RE.search(ln) for ln in lines)

