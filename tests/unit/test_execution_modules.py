"""Fast syntax, schema, and contract tests for pluggable execution modules (RULE-5)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from quantautoml.common.config import ExecutionConfig
from quantautoml.execution.contracts import ExecutionContext
from quantautoml.execution.evolutionary import (
    NSGA2PolicyOptimizer,
    crowding_distance,
    fast_non_dominated_sort,
)
from quantautoml.execution.exporter import build_engine_from_artifact, export_order_engine
from quantautoml.execution.selector import PolicySelector
from quantautoml.execution.stages import (
    EXECUTION_STAGE_REGISTRY,
    BoostedTreeKellyStage,
    build_stage_from_spec,
)


def _tiny_ctx(n: int = 80, seed: int = 7) -> ExecutionContext:
    rng = np.random.default_rng(seed)
    raw = rng.dirichlet([1.0, 2.0, 2.0, 2.0, 1.0], size=n).astype(np.float32)
    scores = (raw[:, 4] + 0.5 * raw[:, 3] - 0.5 * raw[:, 1] - raw[:, 0]).astype(np.float32)
    rets = rng.normal(0.0, 0.002, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_px = close * (1.0 + rng.normal(0.0, 0.0005, size=n))
    high_px = np.maximum(open_px, close) * 1.001
    low_px = np.minimum(open_px, close) * 0.999
    start = np.datetime64("2025-01-02T09:00", "m")
    ts = start + np.arange(n, dtype=np.int64) * np.timedelta64(5, "m")
    return ExecutionContext(
        proba=raw,
        scores=scores,
        classes=(-2.0, -1.0, 0.0, 1.0, 2.0),
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        close_px=close,
        timestamps=ts,
        cost_bps=2.5,
    )


def test_execution_config_module_selector_schema() -> None:
    cfg_default = ExecutionConfig()
    assert cfg_default.module == "meta_label"
    cfg_tk = ExecutionConfig(module="boosted_tree_kelly", tree_kelly_n_trees=8, tree_kelly_max_depth=2)
    assert cfg_tk.module == "boosted_tree_kelly"
    cfg_evo = ExecutionConfig(module="nsga2", evo_population_size=10, evo_generations=2)
    assert cfg_evo.module == "nsga2"
    with pytest.raises(ValidationError):
        ExecutionConfig(module="invalid_module")  # type: ignore[arg-type]


def test_boosted_tree_kelly_stage_registry_and_roundtrip() -> None:
    assert BoostedTreeKellyStage.name in EXECUTION_STAGE_REGISTRY
    stage = BoostedTreeKellyStage(
        threshold=0.45,
        n_trees=4,
        max_depth=2,
        kelly_fraction=0.5,
        min_size=0.25,
    )
    spec = stage.to_spec()
    rebuilt = build_stage_from_spec(spec)
    assert isinstance(rebuilt, BoostedTreeKellyStage)
    assert rebuilt.threshold == pytest.approx(0.45)
    assert rebuilt.kelly_fraction == pytest.approx(0.5)


def test_nsga2_helpers_contract() -> None:
    objs = np.array(
        [
            [2.0, 0.6, 10.0, -0.1],
            [1.0, 0.4, 5.0, -0.2],
            [1.5, 0.7, 8.0, -0.15],
        ],
        dtype=np.float64,
    )
    fronts = fast_non_dominated_sort(objs)
    assert set(fronts[0]) == {0, 2}
    assert fronts[1] == [1]
    cd = crowding_distance(objs, fronts[0])
    assert cd.shape == (2,)
    assert np.all(np.isinf(cd))
    assert NSGA2PolicyOptimizer(ExecutionConfig(module="nsga2")).cfg.module == "nsga2"


@pytest.mark.parametrize("module_name", ["meta_label", "boosted_tree_kelly", "nsga2"])
def test_policy_selector_three_modules_and_standalone_parity(
    tmp_path: Path, module_name: str
) -> None:
    fit_ctx = _tiny_ctx(90, seed=1)
    cal_a = _tiny_ctx(80, seed=2)
    cal_b = _tiny_ctx(80, seed=3)
    val_ctx = _tiny_ctx(80, seed=4)
    fit_y = np.argmax(fit_ctx.proba, axis=1).astype(np.int32) - 2

    cfg = ExecutionConfig(
        module=module_name,  # type: ignore[arg-type]
        candidates=["cost_aware_deadzone"],
        cost_multiplier_grid=[1.5, 2.5],
        exit_multiplier_grid=[0.0],
        min_trades_per_segment=1,
        meta_label_enabled=(module_name == "meta_label"),
        meta_label_threshold_grid=[0.0, 0.45],
        tree_kelly_n_trees=4,
        tree_kelly_max_depth=2,
        tree_kelly_min_child_samples=3,
        evo_population_size=8,
        evo_generations=2,
        evo_pareto_val_limit=4,
    )
    selector = PolicySelector(cfg, session_flat_time="14:25")
    res = selector.select(
        fit_y=fit_y,
        fit_close=fit_ctx.close_px,
        cal_contexts=[
            ("cal_a", cal_a, np.arange(0, 80, dtype=np.int64)),
            ("cal_b", cal_b, np.arange(80, 160, dtype=np.int64)),
        ],
        val_context=("val", val_ctx, np.arange(160, 240, dtype=np.int64)),
    )
    assert 0.0 <= res.selected_candidate.val_metrics.win_rate <= 1.0

    artifact_path, engine_path = export_order_engine(res.artifact, tmp_path / module_name)
    rebuilt = build_engine_from_artifact(res.artifact)
    batch_w = rebuilt.generate_batch(val_ctx).target_weights

    # Load decoupled standalone order_engine.py (RULE-2) and verify exact parity
    spec = importlib.util.spec_from_file_location(f"order_engine_{module_name}", engine_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    standalone = mod.OrderEngine(artifact_path)
    standalone_w = standalone.generate_batch(
        val_ctx.proba,
        val_ctx.scores,
        val_ctx.close_px,
        val_ctx.cost_bps,
        val_ctx.timestamps,
    )
    assert np.max(np.abs(batch_w - standalone_w)) < 1e-12
