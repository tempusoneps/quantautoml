"""Pure-NumPy Shallow Boosted Trees + Fractional Kelly Sizing execution stage (Module 2)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Self

import numpy as np
from numpy.typing import NDArray

from quantautoml.execution.contracts import ExecutionContext
from quantautoml.execution.edge import entropy_confidence
from quantautoml.execution.stages.base import (
    BaseExecutionStage,
    ExecutionState,
    StageFitContext,
    StageKind,
    StageSpec,
)
from quantautoml.execution.stages.meta_label import (
    META_BASE_FEATURE_NAMES,
    META_EXHAUSTION_FEATURE_NAMES,
    META_VOL_FEATURE_NAME,
    _segment_forward_return_bps,
    calc_binary_roc_auc,
    extract_meta_features,
    extract_trade_events,
)

TREE_KELLY_PHASE_FEATURE: str = "session_phase"


def _sigmoid_scalar(z: float) -> float:
    z_clip = max(-30.0, min(30.0, float(z)))
    return 1.0 / (1.0 + math.exp(-z_clip))


def _sigmoid_array(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _session_phase(minute_of_day: int | None) -> float:
    if minute_of_day is None:
        return 0.5
    return float(min(max(float(minute_of_day) / 1440.0, 0.0), 1.0))


def _minute_of_day(ts: np.datetime64 | None) -> int | None:
    if ts is None or np.isnat(ts):
        return None
    return int(ts.astype("datetime64[m]").astype(np.int64) % 1440)


def extract_tree_kelly_features(
    *,
    proba: NDArray[np.float64] | NDArray[np.float32],
    edge_bps: float,
    std_bps: float,
    confidence: float,
    cost_bps: float,
    side_sign: float,
    realized_vol: float = 0.0,
    use_realized_vol: bool = True,
    past_ret_z: float = 0.0,
    minute_of_day: int | None = None,
) -> NDArray[np.float64]:
    """Scale-invariant, side-symmetric feature vector with exhaustion + session_phase."""
    base = extract_meta_features(
        proba=proba,
        edge_bps=edge_bps,
        std_bps=std_bps,
        confidence=confidence,
        cost_bps=cost_bps,
        side_sign=side_sign,
        realized_vol=realized_vol,
        use_realized_vol=use_realized_vol,
        past_ret_z=past_ret_z,
        use_exhaustion_features=True,
    )
    phase = _session_phase(minute_of_day)
    out = np.empty(base.size + 1, dtype=np.float64)
    out[:-1] = base
    out[-1] = phase
    return out


@dataclass(frozen=True)
class _ShallowTree:
    """Compact flat-array regression tree (max_depth <= 3) for pure-NumPy inference."""

    feature: tuple[int, ...]  # -1 for leaf nodes
    threshold: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    value: tuple[float, ...]

    def predict_one(self, x: NDArray[np.float64]) -> float:
        idx = 0
        while True:
            feat = self.feature[idx]
            if feat < 0 or feat >= x.size:
                return self.value[idx]
            idx = self.left[idx] if float(x[feat]) <= self.threshold[idx] else self.right[idx]

    def predict_batch(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        n = X.shape[0]
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            out[i] = self.predict_one(X[i])
        return out

    def to_dict(self) -> dict[str, list[int] | list[float]]:
        return {
            "feature": list(self.feature),
            "threshold": list(self.threshold),
            "left": list(self.left),
            "right": list(self.right),
            "value": list(self.value),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> _ShallowTree:
        return cls(
            feature=tuple(int(v) for v in raw["feature"]),
            threshold=tuple(float(v) for v in raw["threshold"]),
            left=tuple(int(v) for v in raw["left"]),
            right=tuple(int(v) for v in raw["right"]),
            value=tuple(float(v) for v in raw["value"]),
        )


def _fit_shallow_newton_tree(
    X: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    *,
    max_depth: int,
    l2_lambda: float,
    min_child_samples: int,
    n_bins: int = 12,
) -> _ShallowTree:
    """Fit one regularized Newton-Raphson regression tree on gradients ``g`` and hessians ``h``."""
    features: list[int] = []
    thresholds: list[float] = []
    lefts: list[int] = []
    rights: list[int] = []
    values: list[float] = []

    n_features = X.shape[1]
    quantiles = np.linspace(1.0 / (n_bins + 1), float(n_bins) / (n_bins + 1), n_bins)

    def _build(indices: NDArray[np.int64], depth: int) -> int:
        node_id = len(features)
        g_sum = float(np.sum(g[indices]))
        h_sum = float(np.sum(h[indices]))
        leaf_val = -g_sum / (h_sum + l2_lambda)
        features.append(-1)
        thresholds.append(0.0)
        lefts.append(-1)
        rights.append(-1)
        values.append(float(np.clip(leaf_val, -5.0, 5.0)))

        if depth >= max_depth or indices.size < 2 * min_child_samples:
            return node_id

        parent_score = (g_sum * g_sum) / (h_sum + l2_lambda)
        best_gain = 1e-7
        best_feat = -1
        best_thr = 0.0
        best_left: NDArray[np.int64] | None = None
        best_right: NDArray[np.int64] | None = None

        sub_X = X[indices]
        sub_g = g[indices]
        sub_h = h[indices]

        for f in range(n_features):
            col = sub_X[:, f]
            cands = np.unique(np.quantile(col, quantiles))
            for thr in cands:
                mask_l = col <= thr
                n_l = int(np.sum(mask_l))
                n_r = indices.size - n_l
                if n_l < min_child_samples or n_r < min_child_samples:
                    continue
                g_l = float(np.sum(sub_g[mask_l]))
                h_l = float(np.sum(sub_h[mask_l]))
                g_r = g_sum - g_l
                h_r = h_sum - h_l
                gain = 0.5 * (
                    (g_l * g_l) / (h_l + l2_lambda)
                    + (g_r * g_r) / (h_r + l2_lambda)
                    - parent_score
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thr = float(thr)
                    best_left = indices[mask_l]
                    best_right = indices[~mask_l]

        if best_feat >= 0 and best_left is not None and best_right is not None:
            left_id = _build(best_left, depth + 1)
            right_id = _build(best_right, depth + 1)
            features[node_id] = best_feat
            thresholds[node_id] = best_thr
            lefts[node_id] = left_id
            rights[node_id] = right_id
        return node_id

    _build(np.arange(X.shape[0], dtype=np.int64), 0)
    return _ShallowTree(
        feature=tuple(features),
        threshold=tuple(thresholds),
        left=tuple(lefts),
        right=tuple(rights),
        value=tuple(values),
    )


def _fit_boosted_trees(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    n_trees: int,
    max_depth: int,
    learning_rate: float,
    l2_lambda: float,
    min_child_samples: int,
) -> tuple[float, list[_ShallowTree]]:
    """Fit pure-NumPy gradient boosted shallow trees for binary log-loss."""
    n = X.shape[0]
    if n < 2:
        return 0.0, []
    pos_rate = float(np.mean(y))
    if pos_rate <= 1e-6 or pos_rate >= 1.0 - 1e-6:
        p_c = min(max(pos_rate, 1e-6), 1.0 - 1e-6)
        return float(math.log(p_c / (1.0 - p_c))), []

    base_logit = float(math.log(pos_rate / (1.0 - pos_rate)))
    raw = np.full(n, base_logit, dtype=np.float64)
    trees: list[_ShallowTree] = []
    for _ in range(n_trees):
        p = _sigmoid_array(raw)
        g = p - y
        h = np.maximum(p * (1.0 - p), 1e-6)
        tree = _fit_shallow_newton_tree(
            X,
            g,
            h,
            max_depth=max_depth,
            l2_lambda=l2_lambda,
            min_child_samples=min_child_samples,
        )
        # Stop early if tree did not split
        if tree.feature[0] < 0 and abs(tree.value[0]) < 1e-7:
            break
        trees.append(tree)
        raw = np.clip(raw + learning_rate * tree.predict_batch(X), -20.0, 20.0)
    return base_logit, trees


class BoostedTreeKellyStage(BaseExecutionStage):
    """Module 2: Shallow Boosted Trees (depth<=3) + locked Fractional Kelly Sizing (pure NumPy)."""

    name: ClassVar[str] = "boosted_tree_kelly"
    kind: ClassVar[StageKind] = "risk"

    def __init__(
        self,
        *,
        threshold: float = 0.50,
        n_trees: int = 20,
        max_depth: int = 2,
        learning_rate: float = 0.08,
        l2_lambda: float = 2.0,
        min_child_samples: int = 15,
        kelly_fraction: float = 0.5,
        min_size: float = 0.25,
        horizon: int = 21,
        execution_price: Literal["close", "next_open"] = "next_open",
        min_edge_cost_mult: float = 1.0,
        use_realized_vol: bool = True,
        base_logit: float = 0.0,
        trees: Sequence[_ShallowTree] = (),
        payoff_ratio: float = 1.5,
        kelly_ref: float = 0.25,
    ) -> None:
        if not (0.0 <= threshold < 1.0):
            raise ValueError("threshold must be in [0, 1)")
        if n_trees < 1:
            raise ValueError("n_trees must be >= 1")
        if not (1 <= max_depth <= 3):
            raise ValueError("max_depth must be in [1, 3]")
        if not (0.0 < learning_rate <= 1.0):
            raise ValueError("learning_rate must be in (0, 1]")
        if l2_lambda <= 0.0:
            raise ValueError("l2_lambda must be > 0")
        if min_child_samples < 2:
            raise ValueError("min_child_samples must be >= 2")
        if kelly_fraction < 0.0:
            raise ValueError("kelly_fraction must be >= 0")
        if not (0.0 < min_size <= 1.0):
            raise ValueError("min_size must be in (0, 1]")

        self.threshold = float(threshold)
        self.n_trees = int(n_trees)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.l2_lambda = float(l2_lambda)
        self.min_child_samples = int(min_child_samples)
        self.kelly_fraction = float(kelly_fraction)
        self.min_size = float(min_size)
        self.horizon = max(int(horizon), 1)
        self.execution_price: Literal["close", "next_open"] = execution_price
        self.min_edge_cost_mult = max(float(min_edge_cost_mult), 0.0)
        self.use_realized_vol = bool(use_realized_vol)
        self.base_logit = float(base_logit)
        self._trees: list[_ShallowTree] = list(trees)
        self.payoff_ratio = float(np.clip(payoff_ratio, 0.5, 4.0))
        self.kelly_ref = float(max(kelly_ref, 0.05))
        self._fitted: bool = len(self._trees) > 0 or abs(self.base_logit) > 1e-12
        self._cal_entry_probs: NDArray[np.float64] = np.zeros(0, dtype=np.float64)

        names = list(META_BASE_FEATURE_NAMES)
        if self.use_realized_vol:
            names.append(META_VOL_FEATURE_NAME)
        names.extend(META_EXHAUSTION_FEATURE_NAMES)
        names.append(TREE_KELLY_PHASE_FEATURE)
        self.feature_names: tuple[str, ...] = tuple(names)

    @property
    def mode(self) -> Literal["entry_gate", "scale"]:
        """Compatibility property for engine/selector: 'scale' when Kelly sizing is active."""
        return "scale" if self.kelly_fraction > 0.0 else "entry_gate"

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _predict_probs_matrix(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        n = X.shape[0]
        raw = np.full(n, self.base_logit, dtype=np.float64)
        for tree in self._trees:
            raw += self.learning_rate * tree.predict_batch(X)
        return _sigmoid_array(raw)

    def _fit_from_arrays(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        net_bps: NDArray[np.float64],
    ) -> Self:
        if X.shape[0] < max(10, 2 * self.min_child_samples):
            self.base_logit = 0.0
            self._trees = []
            self._fitted = False
            self._cal_entry_probs = np.zeros(0, dtype=np.float64)
            return self

        wins = net_bps[net_bps > 0.0]
        losses = -net_bps[net_bps < 0.0]
        if wins.size >= 3 and losses.size >= 3:
            avg_w = float(np.mean(wins))
            avg_l = max(float(np.mean(losses)), 1e-6)
            self.payoff_ratio = float(np.clip(avg_w / avg_l, 0.5, 4.0))
        else:
            self.payoff_ratio = 1.5

        base_logit, trees = _fit_boosted_trees(
            X,
            y,
            n_trees=self.n_trees,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            l2_lambda=self.l2_lambda,
            min_child_samples=self.min_child_samples,
        )
        self.base_logit = base_logit
        self._trees = trees
        self._fitted = True
        probs = self._predict_probs_matrix(X)
        self._cal_entry_probs = probs
        f_stars = np.maximum(0.0, probs - (1.0 - probs) / self.payoff_ratio)
        pos_f = f_stars[f_stars > 1e-6]
        self.kelly_ref = (
            float(max(0.05, float(np.quantile(pos_f, 0.90)))) if pos_f.size >= 5 else 0.25
        )
        return self

    def fit_trade_events(
        self,
        cal_segments: Sequence[tuple[str, ExecutionContext]],
        *,
        segment_weights: Sequence[NDArray[np.float64]],
        segment_edges: Sequence[NDArray[np.float64]],
        segment_stds: Sequence[NDArray[np.float64]],
        segment_vols: Sequence[NDArray[np.float64]] | None = None,
        segment_past_ret_z: Sequence[NDArray[np.float64]] | None = None,
    ) -> Self:
        """Fit shallow boosted trees + Kelly payoff ratio strictly on Cal trade events."""
        rows: list[NDArray[np.float64]] = []
        labels: list[float] = []
        net_returns: list[float] = []

        for idx, (_, seg_ctx) in enumerate(cal_segments):
            weights = np.asarray(segment_weights[idx], dtype=np.float64)
            edges = np.asarray(segment_edges[idx], dtype=np.float64)
            stds = np.asarray(segment_stds[idx], dtype=np.float64)
            vols = (
                np.asarray(segment_vols[idx], dtype=np.float64)
                if segment_vols is not None
                else np.zeros(len(seg_ctx.close_px), dtype=np.float64)
            )
            past_rz = (
                np.asarray(segment_past_ret_z[idx], dtype=np.float64)
                if segment_past_ret_z is not None
                else np.zeros(len(seg_ctx.close_px), dtype=np.float64)
            )
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            confs = entropy_confidence(proba64)
            ts_arr = seg_ctx.timestamps
            rt_cost = 2.0 * float(seg_ctx.cost_bps)

            events = extract_trade_events(
                seg_ctx,
                weights,
                execution_price=self.execution_price,
            )
            for entry_t, side, gross_bps in events:
                if not np.isfinite(gross_bps):
                    continue
                e_t = float(edges[entry_t])
                if not math.isfinite(e_t):
                    continue
                net_bps = float(gross_bps) - rt_cost
                feat = extract_tree_kelly_features(
                    proba=proba64[entry_t],
                    edge_bps=e_t,
                    std_bps=float(stds[entry_t]),
                    confidence=float(confs[entry_t]),
                    cost_bps=float(seg_ctx.cost_bps),
                    side_sign=side,
                    realized_vol=float(vols[entry_t]),
                    use_realized_vol=self.use_realized_vol,
                    past_ret_z=float(past_rz[entry_t]),
                    minute_of_day=_minute_of_day(ts_arr[entry_t]),
                )
                rows.append(feat)
                labels.append(1.0 if net_bps > 0.0 else 0.0)
                net_returns.append(net_bps)

        if not rows:
            self.base_logit = 0.0
            self._trees = []
            self._fitted = False
            self._cal_entry_probs = np.zeros(0, dtype=np.float64)
            return self
        return self._fit_from_arrays(
            np.vstack(rows),
            np.asarray(labels, dtype=np.float64),
            np.asarray(net_returns, dtype=np.float64),
        )

    def fit_segments(
        self,
        cal_segments: Sequence[tuple[str, ExecutionContext]],
        *,
        segment_edges: Sequence[NDArray[np.float64]],
        segment_stds: Sequence[NDArray[np.float64]],
        segment_vols: Sequence[NDArray[np.float64]] | None = None,
        segment_past_ret_z: Sequence[NDArray[np.float64]] | None = None,
    ) -> Self:
        """Fit on bar-horizon forward returns within each Cal segment (fallback mode)."""
        rows: list[NDArray[np.float64]] = []
        labels: list[float] = []
        net_returns: list[float] = []
        for idx, (_, seg_ctx) in enumerate(cal_segments):
            edges = np.asarray(segment_edges[idx], dtype=np.float64)
            stds = np.asarray(segment_stds[idx], dtype=np.float64)
            vols = (
                np.asarray(segment_vols[idx], dtype=np.float64)
                if segment_vols is not None
                else np.zeros(len(seg_ctx.close_px), dtype=np.float64)
            )
            past_rz = (
                np.asarray(segment_past_ret_z[idx], dtype=np.float64)
                if segment_past_ret_z is not None
                else np.zeros(len(seg_ctx.close_px), dtype=np.float64)
            )
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            confs = entropy_confidence(proba64)
            ts_arr = seg_ctx.timestamps
            fwd = _segment_forward_return_bps(
                seg_ctx,
                horizon=self.horizon,
                execution_price=self.execution_price,
            )
            rt_cost = 2.0 * float(seg_ctx.cost_bps)
            min_edge = self.min_edge_cost_mult * max(float(seg_ctx.cost_bps), 0.5)
            for t in range(len(seg_ctx.close_px)):
                f_t = float(fwd[t])
                e_t = float(edges[t])
                if not (math.isfinite(f_t) and math.isfinite(e_t)) or abs(e_t) < min_edge:
                    continue
                side = 1.0 if e_t > 0.0 else -1.0
                net_bps = side * f_t - rt_cost
                feat = extract_tree_kelly_features(
                    proba=proba64[t],
                    edge_bps=e_t,
                    std_bps=float(stds[t]),
                    confidence=float(confs[t]),
                    cost_bps=float(seg_ctx.cost_bps),
                    side_sign=side,
                    realized_vol=float(vols[t]),
                    use_realized_vol=self.use_realized_vol,
                    past_ret_z=float(past_rz[t]),
                    minute_of_day=_minute_of_day(ts_arr[t]),
                )
                rows.append(feat)
                labels.append(1.0 if net_bps > 0.0 else 0.0)
                net_returns.append(net_bps)

        if not rows:
            self.base_logit = 0.0
            self._trees = []
            self._fitted = False
            self._cal_entry_probs = np.zeros(0, dtype=np.float64)
            return self
        return self._fit_from_arrays(
            np.vstack(rows),
            np.asarray(labels, dtype=np.float64),
            np.asarray(net_returns, dtype=np.float64),
        )

    def fit(self, ctx: StageFitContext) -> Self:
        return self

    def reset(self) -> None:
        return None

    def fit_from_segments(
        self,
        segments: Sequence[
            tuple[
                ExecutionContext,
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
            ]
        ],
    ) -> Self:
        """Adapter matching MetaLabelGateStage.fit_from_segments() for PolicySelector."""
        return self.fit_segments(
            [(f"seg_{i}", s[0]) for i, s in enumerate(segments)],
            segment_edges=[s[1] for s in segments],
            segment_stds=[s[2] for s in segments],
            segment_vols=[s[4] for s in segments],
            segment_past_ret_z=[s[5] for s in segments],
        )

    def fit_from_trade_events(
        self,
        segments: Sequence[
            tuple[
                ExecutionContext,
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
            ]
        ],
    ) -> Self:
        """Adapter matching MetaLabelGateStage.fit_from_trade_events() for PolicySelector."""
        return self.fit_trade_events(
            [(f"seg_{i}", s[0]) for i, s in enumerate(segments)],
            segment_weights=[s[1] for s in segments],
            segment_edges=[s[2] for s in segments],
            segment_stds=[s[3] for s in segments],
            segment_vols=[s[5] for s in segments],
            segment_past_ret_z=[s[6] for s in segments],
        )

    def evaluate_segments_auc(
        self,
        segments: Sequence[
            tuple[
                ExecutionContext,
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
            ]
        ],
    ) -> float:
        """Causal OOS binary ROC-AUC on bar-horizon targets."""
        if not self._fitted:
            return 0.5
        y_true: list[float] = []
        y_score: list[float] = []
        for seg_ctx, edges, stds, confs, vols, past_rz in segments:
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            ts_arr = seg_ctx.timestamps
            fwd = _segment_forward_return_bps(
                seg_ctx,
                horizon=self.horizon,
                execution_price=self.execution_price,
            )
            rt_cost = 2.0 * float(seg_ctx.cost_bps)
            min_edge = self.min_edge_cost_mult * max(float(seg_ctx.cost_bps), 0.5)
            for t in range(len(seg_ctx.close_px)):
                f_t = float(fwd[t])
                e_t = float(edges[t])
                if not (math.isfinite(f_t) and math.isfinite(e_t)) or abs(e_t) < min_edge:
                    continue
                side = 1.0 if e_t > 0.0 else -1.0
                y_true.append(1.0 if side * f_t > rt_cost else 0.0)
                y_score.append(
                    self.predict_proba_row(
                        proba=proba64[t],
                        edge_bps=e_t,
                        std_bps=float(stds[t]),
                        confidence=float(confs[t]),
                        cost_bps=float(seg_ctx.cost_bps),
                        side_sign=side,
                        realized_vol=float(vols[t]),
                        past_ret_z=float(past_rz[t]),
                        minute_of_day=_minute_of_day(ts_arr[t]),
                    )
                )
        return calc_binary_roc_auc(y_true, y_score)

    def evaluate_trade_events_auc(
        self,
        segments: Sequence[
            tuple[
                ExecutionContext,
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64],
            ]
        ],
    ) -> float:
        """Causal OOS binary ROC-AUC on trade-event targets."""
        if not self._fitted:
            return 0.5
        y_true: list[float] = []
        y_score: list[float] = []
        for seg_ctx, weights, edges, stds, confs, vols, past_rz in segments:
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            ts_arr = seg_ctx.timestamps
            rt_cost = 2.0 * float(seg_ctx.cost_bps)
            events = extract_trade_events(
                seg_ctx,
                np.asarray(weights, dtype=np.float64),
                execution_price=self.execution_price,
            )
            for entry_t, side, gross_bps in events:
                if not np.isfinite(gross_bps):
                    continue
                e_t = float(edges[entry_t])
                if not math.isfinite(e_t):
                    continue
                y_true.append(1.0 if float(gross_bps) > rt_cost else 0.0)
                y_score.append(
                    self.predict_proba_row(
                        proba=proba64[entry_t],
                        edge_bps=e_t,
                        std_bps=float(stds[entry_t]),
                        confidence=float(confs[entry_t]),
                        cost_bps=float(seg_ctx.cost_bps),
                        side_sign=side,
                        realized_vol=float(vols[entry_t]),
                        past_ret_z=float(past_rz[entry_t]),
                        minute_of_day=_minute_of_day(ts_arr[entry_t]),
                    )
                )
        return calc_binary_roc_auc(y_true, y_score)

    def resolve_prune_thresholds(self, quantiles: Sequence[float]) -> list[float]:
        out: list[float] = []
        seen: set[float] = set()
        probs = self._cal_entry_probs
        for q in quantiles:
            qf = float(q)
            if qf <= 0.0:
                thr = 0.0
            elif probs.size < 5 or not self._fitted:
                continue
            else:
                thr = float(np.clip(float(np.quantile(probs, qf)), 0.05, 0.95))
                thr = round(thr, 4)
            if thr not in seen:
                seen.add(thr)
                out.append(thr)
        if not out:
            out.append(0.0)
        return out

    def clone_with_threshold(self, threshold: float) -> BoostedTreeKellyStage:
        cloned = BoostedTreeKellyStage(
            threshold=threshold,
            n_trees=self.n_trees,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            l2_lambda=self.l2_lambda,
            min_child_samples=self.min_child_samples,
            kelly_fraction=self.kelly_fraction,
            min_size=self.min_size,
            horizon=self.horizon,
            execution_price=self.execution_price,
            min_edge_cost_mult=self.min_edge_cost_mult,
            use_realized_vol=self.use_realized_vol,
            base_logit=self.base_logit,
            trees=self._trees,
            payoff_ratio=self.payoff_ratio,
            kelly_ref=self.kelly_ref,
        )
        cloned._fitted = self._fitted
        cloned._cal_entry_probs = self._cal_entry_probs.copy()
        return cloned

    def predict_proba_row(
        self,
        *,
        proba: NDArray[np.float64] | NDArray[np.float32],
        edge_bps: float,
        std_bps: float,
        confidence: float,
        cost_bps: float,
        side_sign: float,
        realized_vol: float = 0.0,
        past_ret_z: float = 0.0,
        minute_of_day: int | None = None,
    ) -> float:
        if not self._fitted:
            return 1.0
        x = extract_tree_kelly_features(
            proba=proba,
            edge_bps=edge_bps,
            std_bps=std_bps,
            confidence=confidence,
            cost_bps=cost_bps,
            side_sign=side_sign,
            realized_vol=realized_vol,
            use_realized_vol=self.use_realized_vol,
            past_ret_z=past_ret_z,
            minute_of_day=minute_of_day,
        )
        raw = self.base_logit
        for tree in self._trees:
            raw += self.learning_rate * tree.predict_one(x)
        return _sigmoid_scalar(raw)

    predict_p_win = predict_proba_row

    def kelly_scale(self, p_win: float) -> float:
        if self.kelly_fraction <= 0.0:
            return 1.0
        f_star = max(0.0, float(p_win) - (1.0 - float(p_win)) / self.payoff_ratio)
        raw_scale = self.min_size + (1.0 - self.min_size) * (
            self.kelly_fraction * f_star / self.kelly_ref
        )
        return float(min(1.0, max(self.min_size, raw_scale)))

    def apply_gate(self, *, weight: float, prev_weight: float, p_win: float) -> float:
        if not self._fitted or self.threshold <= 0.0 or abs(weight) <= 1e-12:
            return weight
        is_new_or_flip = abs(prev_weight) <= 1e-9 or (weight * prev_weight < 0.0)
        if not is_new_or_flip:
            if self.kelly_fraction <= 0.0:
                return weight
            capped = min(abs(prev_weight), abs(weight))
            return float(math.copysign(capped, weight))
        if p_win < self.threshold:
            return 0.0
        if self.kelly_fraction <= 0.0:
            return weight
        scale = self.kelly_scale(p_win)
        return float(np.clip(weight * scale, -1.0, 1.0))

    def step(self, state: ExecutionState) -> None:
        if not self._fitted or self.threshold <= 0.0 or abs(state.weight) <= 1e-12:
            return
        proba = state.bar.proba
        if proba is None:
            return
        is_new_or_flip = abs(state.prev_weight) <= 1e-9 or (state.weight * state.prev_weight < 0.0)
        if not is_new_or_flip:
            if self.kelly_fraction > 0.0:
                capped = min(abs(state.prev_weight), abs(state.weight))
                state.weight = float(math.copysign(capped, state.weight))
            return
        side = 1.0 if state.weight > 0.0 else -1.0
        p_win = self.predict_proba_row(
            proba=proba,
            edge_bps=state.signals.get("edge_bps", 0.0),
            std_bps=state.signals.get("std_bps", 1.0),
            confidence=state.signals.get("confidence", 1.0),
            cost_bps=state.bar.cost_bps,
            side_sign=side,
            realized_vol=state.signals.get("realized_vol", 0.0),
            past_ret_z=state.signals.get("past_ret_z", 0.0),
            minute_of_day=_minute_of_day(state.bar.timestamp),
        )
        state.signals["meta_p_win"] = p_win
        state.signals["kelly_scale"] = self.kelly_scale(p_win)
        state.weight = self.apply_gate(
            weight=state.weight,
            prev_weight=state.prev_weight,
            p_win=p_win,
        )

    def to_spec(self) -> StageSpec:
        return StageSpec(
            kind=self.kind,
            name=self.name,
            params={
                "threshold": self.threshold,
                "n_trees": self.n_trees,
                "max_depth": self.max_depth,
                "learning_rate": self.learning_rate,
                "l2_lambda": self.l2_lambda,
                "min_child_samples": self.min_child_samples,
                "kelly_fraction": self.kelly_fraction,
                "min_size": self.min_size,
                "horizon": self.horizon,
                "execution_price": self.execution_price,
                "min_edge_cost_mult": self.min_edge_cost_mult,
                "use_realized_vol": self.use_realized_vol,
                "base_logit": self.base_logit,
                "payoff_ratio": self.payoff_ratio,
                "kelly_ref": self.kelly_ref,
                "trees": [t.to_dict() for t in self._trees],
            },
        )

    @classmethod
    def from_spec(cls, spec: StageSpec) -> BoostedTreeKellyStage:
        p = spec.params
        raw_trees = p.get("trees", [])
        trees = [_ShallowTree.from_dict(t) for t in raw_trees] if isinstance(raw_trees, list) else []
        stage = cls(
            threshold=float(p.get("threshold", 0.50)),
            n_trees=int(p.get("n_trees", 20)),
            max_depth=int(p.get("max_depth", 2)),
            learning_rate=float(p.get("learning_rate", 0.08)),
            l2_lambda=float(p.get("l2_lambda", 2.0)),
            min_child_samples=int(p.get("min_child_samples", 15)),
            kelly_fraction=float(p.get("kelly_fraction", 0.5)),
            min_size=float(p.get("min_size", 0.25)),
            horizon=int(p.get("horizon", 21)),
            execution_price=str(p.get("execution_price", "next_open")),  # type: ignore[arg-type]
            min_edge_cost_mult=float(p.get("min_edge_cost_mult", 1.0)),
            use_realized_vol=bool(p.get("use_realized_vol", True)),
            base_logit=float(p.get("base_logit", 0.0)),
            trees=trees,
            payoff_ratio=float(p.get("payoff_ratio", 1.5)),
            kelly_ref=float(p.get("kelly_ref", 0.25)),
        )
        return stage
