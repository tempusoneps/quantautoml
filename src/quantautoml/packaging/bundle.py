"""ONNXBundleExporter: write the model bundle and gate it on the numerical precision contract."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from quantautoml.common.config import PackagingConfig
from quantautoml.common.exceptions import PackagingError
from quantautoml.common.types import PreprocessorSpec, TaskType
from quantautoml.ensemble import CalibrationResult, EnsembleWeightsResult, TemperatureCalibrator
from quantautoml.models.tuner import TunedCandidate
from quantautoml.packaging.converters import export_candidate_onnx
from quantautoml.packaging.predictor_loader import load_predictor
from quantautoml.packaging.preprocessor import build_preprocessor_onnx, run_preprocessor_onnx
from quantautoml.packaging.schema import FeatureSchemaContract
from quantautoml.packaging.validator import validate_numerical_precision

_TEMPLATE = Path(__file__).parent / "templates" / "predictor_template.py"


class BundleManifest(BaseModel):
    """Written to ``bundle_manifest.json``."""

    model_config = ConfigDict(frozen=True)

    files: list[str]
    max_abs_diff: float
    n_models: int
    task_type: str


class ONNXBundleExporter:
    """Export only: never fits anything. Train statistics come from the Train matrix passed in."""

    def __init__(self, cfg: PackagingConfig) -> None:
        self.cfg = cfg

    def export(
        self,
        *,
        out_dir: Path,
        preprocessor_spec: PreprocessorSpec,
        candidates: Sequence[TunedCandidate],
        ensemble: EnsembleWeightsResult,
        calibration: CalibrationResult,
        task_type: TaskType,
        input_features: Sequence[str],
        classes: Sequence[int] | None,
        X_train_raw: NDArray[np.float32],
        X_val_raw: NDArray[np.float32],
        X_val_model: NDArray[np.float32],
    ) -> BundleManifest:
        if len(candidates) != len(ensemble.weights):
            raise PackagingError(
                f"{len(candidates)} candidates but {len(ensemble.weights)} ensemble weights"
            )
        # Build in a private sibling directory and move files in only on success, so a failed
        # export never touches (or half-overwrites) an existing bundle in ``out_dir``.
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        build = Path(tempfile.mkdtemp(prefix=".bundle-build-", dir=out_dir.parent))
        try:
            manifest = self._export(
                build, preprocessor_spec, candidates, ensemble, calibration,
                task_type, input_features, classes, X_train_raw, X_val_raw, X_val_model,
            )
            out_dir.mkdir(exist_ok=True)
            for built in sorted(build.iterdir()):
                os.replace(built, out_dir / built.name)
            return manifest
        finally:
            shutil.rmtree(build, ignore_errors=True)

    def _export(
        self,
        out_dir: Path,
        spec: PreprocessorSpec,
        candidates: Sequence[TunedCandidate],
        ensemble: EnsembleWeightsResult,
        calibration: CalibrationResult,
        task_type: TaskType,
        input_features: Sequence[str],
        classes: Sequence[int] | None,
        X_train_raw: NDArray[np.float32],
        X_val_raw: NDArray[np.float32],
        X_val_model: NDArray[np.float32],
    ) -> BundleManifest:
        def put(name: str) -> Path:
            return out_dir / name

        pre_path = put("preprocessor.onnx")
        build_preprocessor_onnx(spec, pre_path)
        x_train_model = run_preprocessor_onnx(pre_path, X_train_raw)
        schema = FeatureSchemaContract.from_train(
            input_features, spec.output_names, x_train_model, task_type, classes,
            self.cfg.std_floor,
        )
        schema.check_input(X_val_raw)
        put("features_schema.json").write_text(schema.to_json(), encoding="utf-8")

        model_files: list[str] = []
        factorized_descriptors: list[dict[str, object]] = []
        is_factorized = bool(candidates) and all(
            bool(getattr(c.fitted_model, "is_factorized_", False)) for c in candidates
        )
        n_model_feats = len(spec.output_names)
        if is_factorized:
            for k, cand in enumerate(candidates):
                fm = cand.fitted_model
                reg_head = getattr(fm, "regime_head_", None)
                dir_head = getattr(fm, "direction_head_", None)
                if reg_head is None or dir_head is None:
                    raise PackagingError(
                        f"Factorized candidate {k} ('{cand.model_name}') is missing fitted heads"
                    )
                reg_idx = getattr(fm, "regime_feature_idx_", None)
                dir_idx = getattr(fm, "direction_feature_idx_", None)
                n_reg = len(reg_idx) if reg_idx is not None else n_model_feats
                n_dir = len(dir_idx) if dir_idx is not None else n_model_feats
                reg_name = f"model_{k}_regime.onnx"
                dir_name = f"model_{k}_dir.onnx"
                export_candidate_onnx(reg_head, n_reg, put(reg_name))
                export_candidate_onnx(dir_head, n_dir, put(dir_name))
                factorized_descriptors.append(
                    {
                        "regime": reg_name,
                        "direction": dir_name,
                        "inv_regime_weights": [
                            float(x) for x in getattr(fm, "inv_regime_weights_", [])
                        ],
                        "regime_states": [int(s) for s in getattr(fm, "regime_states_", [])],
                        "regime_feature_indices": (
                            None if reg_idx is None else [int(i) for i in reg_idx]
                        ),
                        "direction_feature_indices": (
                            None if dir_idx is None else [int(i) for i in dir_idx]
                        ),
                    }
                )
        else:
            for k, cand in enumerate(candidates):
                fm = cand.fitted_model
                base_model = getattr(fm, "flat_head_", None) or fm
                name = f"model_{k}.onnx"
                export_candidate_onnx(base_model, n_model_feats, put(name))
                model_files.append(name)

        n_cls = len(classes) if classes is not None else 0
        mults = (
            [float(x) for x in calibration.class_multipliers]
            if calibration.class_multipliers
            else ([1.0] * n_cls if n_cls > 0 else [])
        )
        meta: dict[str, object] = {
            "task_type": task_type.value,
            "classes": None if classes is None else [int(c) for c in classes],
            "architecture": "factorized" if is_factorized else "flat",
            "models": model_files,
            "weights": [float(w) for w in ensemble.weights],
            "temperature": float(calibration.temperature),
            "drift_z_threshold": self.cfg.drift_z_threshold,
            "class_multipliers": mults,
        }
        if is_factorized:
            meta["factorized_models"] = factorized_descriptors
        put("ensemble_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        shutil.copyfile(_TEMPLATE, put("predictor.py"))

        reference = _python_reference(candidates, ensemble, calibration, task_type, X_val_model)
        predictor = load_predictor(out_dir / "predictor.py").Predictor(out_dir)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # drift on Val is irrelevant to the precision check
            got = predictor.predict_proba(X_val_raw)
        max_diff = validate_numerical_precision(reference, got, tol=self.cfg.precision_tol)

        manifest = BundleManifest(
            files=sorted(p.name for p in out_dir.iterdir()), max_abs_diff=max_diff,
            n_models=len(candidates), task_type=task_type.value,
        )
        put("bundle_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest


def _python_reference(
    candidates: Sequence[TunedCandidate],
    ensemble: EnsembleWeightsResult,
    calibration: CalibrationResult,
    task_type: TaskType,
    X_model: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Training-side pipeline (models -> weights -> temperature), as ``run_pipeline`` does."""
    weights = np.asarray(ensemble.weights, dtype=np.float32)
    calibrator = TemperatureCalibrator(task_type=task_type)
    calibrator.temperature_ = calibration.temperature
    probs = [c.fitted_model.predict_proba(X_model) for c in candidates]
    if task_type == TaskType.BINARY_CLASSIFICATION:
        score = sum(w * p[:, 1] for w, p in zip(weights, probs))
        p1 = calibrator.calibrate(np.asarray(score, dtype=np.float32))
        return np.column_stack([1.0 - p1, p1]).astype(np.float32)
    combined = sum(w * p for w, p in zip(weights, probs))
    return calibrator.calibrate(np.asarray(combined, dtype=np.float32))
