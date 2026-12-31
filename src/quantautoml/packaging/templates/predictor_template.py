"""Standalone inference engine for a quantautoml model bundle (numpy + onnxruntime only)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort


class DistributionShiftWarning(UserWarning):
    """An input feature lies more than ``drift_z_threshold`` Train std-devs from its Train mean."""


def _session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class Predictor:
    def __init__(self, bundle_dir: str | Path, *, warn_on_drift: bool = True) -> None:
        d = Path(bundle_dir)
        meta = json.loads((d / "ensemble_meta.json").read_text())
        schema = json.loads((d / "features_schema.json").read_text())
        self._names = list(schema["input_features"])
        self._n_in = len(self._names)
        self._mean = np.asarray(schema["train_mean"], dtype=np.float32)
        self._std = np.asarray(schema["train_std"], dtype=np.float32)
        self._drift_cols = ~np.asarray(schema["is_binary"], dtype=bool)
        model_names = list(schema.get("model_features") or [f"f{i}" for i in range(len(self._mean))])
        self._drift_names = [nm for nm, keep in zip(model_names, self._drift_cols) if keep]
        self._z = float(meta["drift_z_threshold"])
        self._warn_on_drift = bool(warn_on_drift)
        self.last_drift_report: dict[str, object] | None = None
        self._temp = max(float(meta["temperature"]), 1e-4)
        self._binary = meta["task_type"] == "binary_classification"
        raw_classes = meta["classes"]
        self._classes = np.asarray(raw_classes, dtype=np.float32)
        self._classes_int = np.asarray(raw_classes, dtype=np.int32)
        self._weights = np.asarray(meta["weights"], dtype=np.float32)
        raw_mults = meta.get("class_multipliers")
        if raw_mults and len(raw_mults) == len(self._classes_int):
            self._class_multipliers = np.asarray(raw_mults, dtype=np.float32)
        else:
            self._class_multipliers = np.ones(len(self._classes_int), dtype=np.float32)
        self._pre = _session(d / "preprocessor.onnx")
        self._arch = str(meta.get("architecture", "flat"))
        if self._arch == "factorized":
            self._models = []
            self._factorized = [
                (
                    _session(d / entry["regime"]),
                    _session(d / entry["direction"]),
                    np.asarray(entry["inv_regime_weights"], dtype=np.float32),
                    [int(s) for s in entry["regime_states"]],
                    (
                        None
                        if entry.get("regime_feature_indices") is None
                        else np.asarray(entry["regime_feature_indices"], dtype=np.intp)
                    ),
                    (
                        None
                        if entry.get("direction_feature_indices") is None
                        else np.asarray(entry["direction_feature_indices"], dtype=np.intp)
                    ),
                )
                for entry in meta["factorized_models"]
            ]
        else:
            self._models = [_session(d / name) for name in meta["models"]]
            self._factorized = []

    def _run_factorized_model(
        self,
        xp: np.ndarray,
        reg_sess: ort.InferenceSession,
        dir_sess: ort.InferenceSession,
        inv_w: np.ndarray,
        states: list[int],
        reg_idx: np.ndarray | None = None,
        dir_idx: np.ndarray | None = None,
    ) -> np.ndarray:
        xp_reg = np.ascontiguousarray(xp[:, reg_idx]) if reg_idx is not None else xp
        xp_dir = np.ascontiguousarray(xp[:, dir_idx]) if dir_idx is not None else xp
        q_tilde = reg_sess.run(["probabilities"], {"X": xp_reg})[0].astype(np.float32)
        q_adj = np.maximum(q_tilde, np.float32(1e-7)) * inv_w[np.newaxis, :]
        q_sum = np.sum(q_adj, axis=1, keepdims=True)
        q_obs = (q_adj / np.maximum(q_sum, np.float32(1e-12))).astype(np.float32)

        d_pos = dir_sess.run(["probabilities"], {"X": xp_dir})[0][:, 1].astype(np.float32)
        d_neg = (np.float32(1.0) - d_pos).astype(np.float32)

        n_samples = xp.shape[0]
        n_classes = int(len(self._classes_int))
        mid = (n_classes - 1) // 2
        out = np.zeros((n_samples, n_classes), dtype=np.float32)
        for u, state in enumerate(states):
            q_s = q_obs[:, u]
            if state == 0:
                out[:, mid] = q_s
            else:
                out[:, mid - state] = (q_s * d_neg).astype(np.float32)
                out[:, mid + state] = (q_s * d_pos).astype(np.float32)
        return out

    def predict_proba(self, X: np.ndarray, names: list[str] | None = None) -> np.ndarray:
        """Calibrated probabilities ``[N, C]`` (binary: ``[1 - p, p]``), float32.

        Pass ``names`` (the caller's column names) to verify order against the schema.
        """
        if names is not None and list(names) != self._names:
            raise ValueError("input column names/order differ from features_schema.json")
        if X.ndim != 2 or X.shape[1] != self._n_in:
            raise ValueError(f"expected 2-D input with {self._n_in} columns, got shape {X.shape}")
        if X.dtype != np.float32:
            raise ValueError(f"expected float32 input, got {X.dtype}")
        xp = self._pre.run(None, {"X": np.ascontiguousarray(X)})[0]
        self._check_drift(xp)
        if self._arch == "factorized":
            probs = [
                self._run_factorized_model(xp, r, d, iw, st, r_idx, d_idx)
                for r, d, iw, st, r_idx, d_idx in self._factorized
            ]
        else:
            probs = [m.run(["probabilities"], {"X": xp})[0] for m in self._models]
        if self._binary:
            p = sum(w * q[:, 1] for w, q in zip(self._weights, probs))
            p = np.clip(p, 1e-7, 1.0 - 1e-7)
            p1 = 1.0 / (1.0 + np.exp(-np.log(p / (1.0 - p)) / self._temp))
            return np.column_stack([1.0 - p1, p1]).astype(np.float32)
        p = np.clip(sum(w * q for w, q in zip(self._weights, probs)), 1e-7, 1.0)
        z = np.log(p) / self._temp
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    def predict(self, X: np.ndarray, names: list[str] | None = None) -> np.ndarray:
        """Ranking score ``[N]``: P(y=1) for binary, expected class value for multiclass."""
        proba = self.predict_proba(X, names)
        return proba[:, 1] if self._binary else (proba @ self._classes).astype(np.float32)

    def predict_class(self, X: np.ndarray, names: list[str] | None = None) -> np.ndarray:
        """Decoded integer class label ``[N]`` (int32) using prior-power class_multipliers."""
        proba = self.predict_proba(X, names)
        idx = np.argmax(proba * self._class_multipliers[np.newaxis, :], axis=1)
        return self._classes_int[idx].astype(np.int32)

    def _check_drift(self, xp: np.ndarray) -> None:
        cols = self._drift_cols
        n_rows = int(xp.shape[0])
        n_checked = int(np.count_nonzero(cols))
        if n_rows == 0 or n_checked == 0:
            self.last_drift_report = {
                "drift_z_threshold": self._z,
                "n_rows": n_rows,
                "n_features_checked": n_checked,
                "n_features_exceeded": 0,
                "n_features_mean_shifted": 0,
                "top_shifted_features": [],
            }
            return

        signed_z = ((xp - self._mean) / self._std)[:, cols]
        finite = np.isfinite(signed_z)
        abs_z = np.where(finite, np.abs(signed_z), np.float32(0.0))
        exceed_mask = abs_z > self._z
        exceed_cols = np.any(exceed_mask, axis=0)
        n_exceeded = int(np.count_nonzero(exceed_cols))

        valid_cnt = np.sum(finite, axis=0)
        sum_z = np.sum(np.where(finite, signed_z, np.float32(0.0)), axis=0, dtype=np.float64)
        mean_z = np.where(valid_cnt > 0, sum_z / np.maximum(valid_cnt, 1), 0.0)
        abs_mean_z = np.abs(mean_z)
        mean_shifted_cols = abs_mean_z > 1.0
        n_mean_shifted = int(np.count_nonzero(mean_shifted_cols))

        top_shifted: list[dict[str, object]] = []
        flagged = np.flatnonzero(exceed_cols | mean_shifted_cols)
        if flagged.size > 0:
            exceed_ratio = np.where(
                valid_cnt > 0,
                np.sum(exceed_mask, axis=0) / np.maximum(valid_cnt, 1),
                0.0,
            )
            max_abs_z = np.max(abs_z, axis=0)
            col_names = self._drift_names
            ranked = sorted(
                (int(i) for i in flagged),
                key=lambda i: (
                    -float(abs_mean_z[i]),
                    -float(exceed_ratio[i]),
                    -float(max_abs_z[i]),
                    i,
                ),
            )[:10]
            top_shifted = [
                {
                    "feature": col_names[i],
                    "mean_z_shift": round(float(mean_z[i]), 4),
                    "exceed_ratio": round(float(exceed_ratio[i]), 4),
                    "max_abs_z": round(float(max_abs_z[i]), 4),
                }
                for i in ranked
            ]

        self.last_drift_report = {
            "drift_z_threshold": self._z,
            "n_rows": n_rows,
            "n_features_checked": n_checked,
            "n_features_exceeded": n_exceeded,
            "n_features_mean_shifted": n_mean_shifted,
            "top_shifted_features": top_shifted,
        }
        if self._warn_on_drift and n_exceeded > 0:
            warnings.warn(
                f"{n_exceeded} feature(s) exceed |z| > {self._z}",
                DistributionShiftWarning,
                stacklevel=3,
            )
