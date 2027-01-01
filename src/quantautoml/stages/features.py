"""Phase 02: leakage-free feature funnel."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from quantautoml.artifacts import dump_json, phase_record, rel, skipped_phase
from quantautoml.common.types import Dataset, SplitResult
from quantautoml.features.funnel import FeatureFunnel
from quantautoml.stages.context import RunContext


@dataclass(frozen=True)
class FeaturesOutcome:
    funnel: FeatureFunnel | None
    phase: dict[str, object]


def run_features_stage(ctx: RunContext, dataset: Dataset, split: SplitResult) -> FeaturesOutcome:
    cfg, out = ctx.cfg, ctx.out
    if cfg.features is None:
        return FeaturesOutcome(funnel=None, phase=skipped_phase("02_features"))
    feat_dir = out / "02_features"
    funnel = FeatureFunnel(cfg.features).fit(split, dataset, enforce_min_features=False)
    funnel_path = feat_dir / "01_funnel_report.json"
    selected_path = feat_dir / "02_selected_features.json"
    dump_json(funnel_path, [asdict(r) for r in funnel.reports_])
    selected_payload: dict[str, object] = {
        "selected_features": list(funnel.selected_features_),
        "numeric_features": list(funnel.numeric_features_),
        "categorical_features": list(funnel.categorical_features_),
    }
    dump_json(selected_path, selected_payload)
    funnel.validate_min_features()
    phase = phase_record(
        "02_features",
        {
            "funnel_report": rel(funnel_path, out),
            "selected_features": rel(selected_path, out),
        },
    )
    return FeaturesOutcome(funnel=funnel, phase=phase)
