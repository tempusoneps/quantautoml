"""Build ``preprocessor.onnx`` from a :class:`PreprocessorSpec` (export side only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper

from quantautoml.common.types import PreprocessorSpec

_OPSET = 17
_IR_VERSION = 9


def build_preprocessor_onnx(spec: PreprocessorSpec, path: Path) -> None:
    """Write an ONNX graph ``X[N, n_in] float32 -> Xp[N, len(final_idx)] float32``."""
    n_out = len(spec.final_idx)
    has_clip = bool(spec.clip_bounds)
    has_cat = bool(spec.cat_remap)

    inits = [
        numpy_helper.from_array(np.array(np.nan, dtype=np.float32), "nan"),
        numpy_helper.from_array(np.asarray(spec.final_idx, dtype=np.int64), "final_idx"),
    ]
    gather_out = "Xs" if (has_clip or has_cat) else "Xp"
    nodes = [
        helper.make_node("IsInf", ["X"], ["is_inf"]),
        helper.make_node("Where", ["is_inf", "nan", "X"], ["Xc"]),
        helper.make_node("Gather", ["Xc", "final_idx"], [gather_out], axis=1),
    ]

    src = gather_out
    if has_clip:
        clip_lo = np.full((1, n_out), -np.inf, dtype=np.float32)
        clip_hi = np.full((1, n_out), np.inf, dtype=np.float32)
        for out_pos, lo, hi in spec.clip_bounds:
            clip_lo[0, out_pos] = np.float32(lo)
            clip_hi[0, out_pos] = np.float32(hi)
        inits.extend([
            numpy_helper.from_array(clip_lo, "clip_lo"),
            numpy_helper.from_array(clip_hi, "clip_hi"),
        ])
        clip_out = "Xw" if has_cat else "Xp"
        nodes.extend([
            helper.make_node("IsNaN", [src], ["xs_nan"]),
            helper.make_node("Min", [src, "clip_hi"], ["X_hi"]),
            helper.make_node("Max", ["X_hi", "clip_lo"], ["X_clip"]),
            helper.make_node("Where", ["xs_nan", "nan", "X_clip"], [clip_out]),
        ])
        src = clip_out

    if has_cat:
        cat_remap_map = dict(spec.cat_remap)
        inits.extend([
            numpy_helper.from_array(np.array([1], dtype=np.int64), "axes_1"),
            numpy_helper.from_array(np.array(0, dtype=np.int64), "zero_i64"),
        ])
        out_cols: list[str] = []
        for pos in range(n_out):
            pos_idx_name = f"pos_idx_{pos}"
            col_name = f"col_{pos}"
            inits.append(
                numpy_helper.from_array(np.array([pos], dtype=np.int64), pos_idx_name)
            )
            nodes.append(helper.make_node("Gather", [src, pos_idx_name], [col_name], axis=1))
            if pos in cat_remap_map:
                vals_name = f"train_vals_{pos}"
                eq_name = f"eq_{pos}"
                eq_i64_name = f"eq_i64_{pos}"
                cnt_name = f"cnt_{pos}"
                matched_name = f"matched_{pos}"
                argmax_name = f"argmax_{pos}"
                code_name = f"code_{pos}"
                out_name = f"out_{pos}"
                vals_arr = np.asarray(cat_remap_map[pos], dtype=np.float32).reshape(1, -1)
                inits.append(numpy_helper.from_array(vals_arr, vals_name))
                nodes.extend([
                    helper.make_node("Equal", [col_name, vals_name], [eq_name]),
                    helper.make_node("Cast", [eq_name], [eq_i64_name], to=TensorProto.INT64),
                    helper.make_node(
                        "ReduceSum", [eq_i64_name, "axes_1"], [cnt_name], keepdims=1
                    ),
                    helper.make_node("Greater", [cnt_name, "zero_i64"], [matched_name]),
                    helper.make_node(
                        "ArgMax", [eq_i64_name], [argmax_name], axis=1, keepdims=1
                    ),
                    helper.make_node("Cast", [argmax_name], [code_name], to=TensorProto.FLOAT),
                    helper.make_node(
                        "Where", [matched_name, code_name, "nan"], [out_name]
                    ),
                ])
                out_cols.append(out_name)
            else:
                out_cols.append(col_name)
        if n_out == 1:
            nodes.append(helper.make_node("Identity", [out_cols[0]], ["Xp"]))
        else:
            nodes.append(helper.make_node("Concat", out_cols, ["Xp"], axis=1))

    graph = helper.make_graph(
        nodes,
        "preprocessor",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, ["N", spec.n_in])],
        [helper.make_tensor_value_info("Xp", TensorProto.FLOAT, ["N", n_out])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", _OPSET)])
    model.ir_version = _IR_VERSION
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def run_preprocessor_onnx(path: Path, X: NDArray[np.float32]) -> NDArray[np.float32]:
    """Run ``preprocessor.onnx`` (helper for tests and the precision validator)."""
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (out,) = sess.run(None, {"X": np.ascontiguousarray(X, dtype=np.float32)})
    return np.asarray(out, dtype=np.float32)
