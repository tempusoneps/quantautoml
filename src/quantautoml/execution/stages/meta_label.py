"""Supervised L2-Logistic Meta-Labeling execution stage (pure NumPy fit & inference)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import ClassVar, Literal, Self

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

META_BASE_FEATURE_NAMES: tuple[str, ...] = (
    "ev_zscore",
    "p_aligned_tail",
    "p_move",
    "confidence",
)
META_VOL_FEATURE_NAME: str = "realized_vol"
META_EXHAUSTION_FEATURE_NAMES: tuple[str, ...] = (
    "ev_zscore_sq",
    "aligned_past_ret",
)
MetaGateMode = Literal["entry_gate", "scale"]


def calc_binary_roc_auc(
    y_true: NDArray[np.float64] | Sequence[float],
    y_score: NDArray[np.float64] | Sequence[float],
) -> float:
    """Tie-aware binary ROC-AUC via Mann-Whitney U (pure NumPy; returns 0.5 if degenerate)."""
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    ok = np.isfinite(yt) & np.isfinite(ys)
    yt, ys = yt[ok], ys[ok]
    n = int(yt.size)
    if n < 2:
        return 0.5
    pos = yt > 0.5
    n_pos = int(np.sum(pos))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ys_sorted = ys[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_sorted[j] == ys_sorted[i]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[pos]))
    return float((rank_sum_pos - 0.5 * float(n_pos) * float(n_pos + 1)) / float(n_pos * n_neg))


def _sigmoid_scalar(z: float) -> float:
    z_clip = max(-30.0, min(30.0, float(z)))
    return 1.0 / (1.0 + math.exp(-z_clip))


def _sigmoid_array(z: NDArray[np.float64]) -> NDArray[np.float64]:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def extract_meta_features(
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
    use_exhaustion_features: bool = False,
) -> NDArray[np.float64]:
    """Build a side-symmetric feature vector from predicted class probabilities & execution signals."""
    p = np.clip(np.asarray(proba, dtype=np.float64), 0.0, 1.0)
    total = float(np.sum(p))
    k = p.shape[0]
    if k == 0:
        n_feat = (
            len(META_BASE_FEATURE_NAMES)
            + (1 if use_realized_vol else 0)
            + (len(META_EXHAUSTION_FEATURE_NAMES) if use_exhaustion_features else 0)
        )
        return np.zeros(n_feat, dtype=np.float64)
    p = p / total if total > 0.0 else np.full(k, 1.0 / float(k), dtype=np.float64)

    half = k // 2
    p_move = float(1.0 - p[half]) if (k % 2 == 1 and k >= 3) else 1.0
    p_aligned_tail = float(p[-1]) if side_sign >= 0.0 else float(p[0])

    abs_edge = abs(float(edge_bps)) if np.isfinite(edge_bps) else 0.0
    safe_std = max(float(std_bps), 1e-6) if np.isfinite(std_bps) else 1.0
    conf_val = float(np.clip(confidence, 0.0, 1.0)) if np.isfinite(confidence) else 0.0
    _ = cost_bps  # retained in signature for interface stability

    ev_z = abs_edge / safe_std
    vals = [
        ev_z,
        p_aligned_tail,
        p_move,
        conf_val,
    ]
    if use_realized_vol:
        vals.append(float(realized_vol) if np.isfinite(realized_vol) else 0.0)
    if use_exhaustion_features:
        vals.append(min(ev_z * ev_z, 25.0))
        signed_side = 1.0 if side_sign >= 0.0 else -1.0
        vals.append(signed_side * (float(past_ret_z) if np.isfinite(past_ret_z) else 0.0))
    return np.asarray(vals, dtype=np.float64)


def _fit_l2_logistic_irls(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    l2_alpha: float = 1.0,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> tuple[NDArray[np.float64], float]:
    """Fit mean-normalized L2-regularized binary logistic regression via damped IRLS."""
    n, d = X.shape
    if n == 0 or d == 0:
        return np.zeros(d, dtype=np.float64), 0.0
    pos_rate = float(np.mean(y))
    if pos_rate <= 1e-9 or pos_rate >= 1.0 - 1e-9:
        p_clamped = min(max(pos_rate, 1e-6), 1.0 - 1e-6)
        return np.zeros(d, dtype=np.float64), float(math.log(p_clamped / (1.0 - p_clamped)))

    inv_n = 1.0 / float(n)
    Xa = np.column_stack([X, np.ones(n, dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    theta[-1] = math.log(pos_rate / (1.0 - pos_rate))
    reg_diag = np.full(d + 1, float(l2_alpha), dtype=np.float64)
    reg_diag[-1] = 0.0  # intercept is unpenalized

    def _loss(th: NDArray[np.float64]) -> float:
        eta = np.clip(Xa @ th, -30.0, 30.0)
        ll = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        pen = 0.5 * float(l2_alpha) * float(np.dot(th[:-1], th[:-1]))
        return ll + pen

    cur_loss = _loss(theta)
    eye = np.eye(d + 1, dtype=np.float64)
    for _ in range(max_iter):
        eta = np.clip(Xa @ theta, -30.0, 30.0)
        p = _sigmoid_array(eta)
        w = np.maximum(p * (1.0 - p), 1e-9) * inv_n
        grad = (Xa.T @ (p - y)) * inv_n + reg_diag * theta
        hess = (Xa.T * w) @ Xa + np.diag(reg_diag) + 1e-8 * eye
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        if float(np.max(np.abs(step))) < tol:
            break
        lr = 1.0
        accepted = False
        for _ in range(12):
            cand = theta - lr * step
            cand_loss = _loss(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = cand_loss
                accepted = True
                break
            lr *= 0.5
        if not accepted:
            break

    return theta[:-1].astype(np.float64), float(theta[-1])


def _segment_forward_return_bps(
    seg_ctx: ExecutionContext,
    *,
    horizon: int,
    execution_price: Literal["close", "next_open"],
) -> NDArray[np.float64]:
    """Compute within-segment forward returns in bps aligned to bar ``t`` (NaN on trailing tail)."""
    n = len(seg_ctx.close_px)
    fwd = np.full(n, np.nan, dtype=np.float64)
    if execution_price == "next_open":
        px = np.asarray(seg_ctx.open_px, dtype=np.float64)
        valid_n = n - horizon - 1
        if valid_n > 0:
            denom = px[1 : 1 + valid_n]
            num = px[1 + horizon : 1 + horizon + valid_n]
            ok = np.isfinite(denom) & np.isfinite(num) & (denom > 0.0)
            out = np.full(valid_n, np.nan, dtype=np.float64)
            out[ok] = (num[ok] / denom[ok] - 1.0) * 1e4
            fwd[:valid_n] = out
    else:
        px = np.asarray(seg_ctx.close_px, dtype=np.float64)
        valid_n = n - horizon
        if valid_n > 0:
            denom = px[:valid_n]
            num = px[horizon : horizon + valid_n]
            ok = np.isfinite(denom) & np.isfinite(num) & (denom > 0.0)
            out = np.full(valid_n, np.nan, dtype=np.float64)
            out[ok] = (num[ok] / denom[ok] - 1.0) * 1e4
            fwd[:valid_n] = out
    return fwd


def extract_trade_events(
    seg_ctx: ExecutionContext,
    weights: NDArray[np.float64],
    *,
    execution_price: Literal["close", "next_open"],
) -> list[tuple[int, float, float]]:
    """Extract causal within-segment primary-policy trades as ``(entry_bar, side, gross_ret_bps)``.

    Each trade starts when the primary policy enters from flat or flips direction and ends on
    the first subsequent bar where the position leaves that direction (or the last tradeable bar).
    """
    n = len(seg_ctx.close_px)
    if n < 3 or len(weights) != n:
        return []
    px = (
        np.asarray(seg_ctx.open_px, dtype=np.float64)
        if execution_price == "next_open"
        else np.asarray(seg_ctx.close_px, dtype=np.float64)
    )
    px_offset = 1 if execution_price == "next_open" else 0
    max_bar = n - 1 - px_offset
    if max_bar < 1:
        return []

    signs = np.where(weights > 1e-9, 1.0, np.where(weights < -1e-9, -1.0, 0.0))
    events: list[tuple[int, float, float]] = []
    t = 0
    while t < max_bar:
        s = float(signs[t])
        prev_s = float(signs[t - 1]) if t > 0 else 0.0
        if s != 0.0 and s != prev_s:
            exit_t = t + 1
            while exit_t < max_bar and float(signs[exit_t]) == s:
                exit_t += 1
            entry_px = float(px[t + px_offset])
            exit_px = float(px[exit_t + px_offset])
            if np.isfinite(entry_px) and np.isfinite(exit_px) and entry_px > 0.0:
                gross_bps = s * (exit_px / entry_px - 1.0) * 1e4
                events.append((t, s, float(gross_bps)))
            t = exit_t
        else:
            t += 1
    return events


class MetaLabelGateStage(BaseExecutionStage):
    """Supervised L2-Logistic Meta-Labeling gate/sizer predicting P(net profit > 0 | x_t)."""

    name: ClassVar[str] = "meta_label_gate"
    kind: ClassVar[StageKind] = "risk"

    def __init__(
        self,
        *,
        threshold: float = 0.50,
        mode: MetaGateMode = "entry_gate",
        scale_full_prob: float = 0.65,
        l2_alpha: float = 1.0,
        horizon: int = 21,
        execution_price: Literal["close", "next_open"] = "next_open",
        min_edge_cost_mult: float = 1.0,
        use_realized_vol: bool = True,
        use_exhaustion_features: bool = False,
        feature_mean: Sequence[float] | None = None,
        feature_std: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
        bias: float = 0.0,
    ) -> None:
        if mode not in ("entry_gate", "scale"):
            raise ValueError(f"Unsupported meta-label mode: {mode!r}")
        if not (0.0 <= threshold < 1.0):
            raise ValueError("threshold must be in [0, 1)")
        if not (0.0 < scale_full_prob <= 1.0):
            raise ValueError("scale_full_prob must be in (0, 1]")
        if l2_alpha <= 0.0:
            raise ValueError("l2_alpha must be > 0")
        self.threshold = float(threshold)
        self.mode: MetaGateMode = mode
        self.scale_full_prob = float(scale_full_prob)
        self.l2_alpha = float(l2_alpha)
        self.horizon = max(int(horizon), 1)
        self.execution_price: Literal["close", "next_open"] = execution_price
        self.min_edge_cost_mult = max(float(min_edge_cost_mult), 0.0)
        self.use_realized_vol = bool(use_realized_vol)
        self.use_exhaustion_features = bool(use_exhaustion_features)
        names_list = list(META_BASE_FEATURE_NAMES)
        if self.use_realized_vol:
            names_list.append(META_VOL_FEATURE_NAME)
        if self.use_exhaustion_features:
            names_list.extend(META_EXHAUSTION_FEATURE_NAMES)
        self.feature_names: tuple[str, ...] = tuple(names_list)
        n_feat = len(self.feature_names)
        self.feature_mean: NDArray[np.float64] = (
            np.asarray(feature_mean, dtype=np.float64)
            if feature_mean is not None
            else np.zeros(n_feat, dtype=np.float64)
        )
        self.feature_std: NDArray[np.float64] = (
            np.maximum(np.asarray(feature_std, dtype=np.float64), 1e-6)
            if feature_std is not None
            else np.ones(n_feat, dtype=np.float64)
        )
        self.weights: NDArray[np.float64] = (
            np.asarray(weights, dtype=np.float64)
            if weights is not None
            else np.zeros(n_feat, dtype=np.float64)
        )
        self.bias: float = float(bias)
        self.n_train_samples: int = 0
        self.train_pos_rate: float = 0.0
        self.train_p_wins_: NDArray[np.float64] = np.empty(0, dtype=np.float64)

    def resolve_prune_thresholds(self, quantiles: Sequence[float]) -> list[float]:
        """Map Cal prune quantiles in ``[0, 1)`` to concrete ``p_win`` thresholds (zero leakage)."""
        out: list[float] = []
        seen: set[float] = set()
        finite_p = (
            self.train_p_wins_[np.isfinite(self.train_p_wins_)]
            if self.train_p_wins_.size > 0
            else np.empty(0, dtype=np.float64)
        )
        for raw_q in quantiles:
            q = float(raw_q)
            if q <= 0.0:
                thr = 0.0
            elif finite_p.size == 0:
                continue
            else:
                thr = round(float(np.clip(np.quantile(finite_p, q), 1e-6, 1.0 - 1e-6)), 6)
            if thr not in seen:
                seen.add(thr)
                out.append(thr)
        if 0.0 in out and out[0] != 0.0:
            out = [0.0] + [t for t in out if t != 0.0]
        return out or [0.0]

    def clone_with_threshold(
        self,
        threshold: float,
        *,
        mode: MetaGateMode | None = None,
        scale_full_prob: float | None = None,
    ) -> MetaLabelGateStage:
        """Return a copy sharing fitted weights with a different gating threshold/mode."""
        cloned = MetaLabelGateStage(
            threshold=threshold,
            mode=self.mode if mode is None else mode,
            scale_full_prob=self.scale_full_prob if scale_full_prob is None else scale_full_prob,
            l2_alpha=self.l2_alpha,
            horizon=self.horizon,
            execution_price=self.execution_price,
            min_edge_cost_mult=self.min_edge_cost_mult,
            use_realized_vol=self.use_realized_vol,
            use_exhaustion_features=self.use_exhaustion_features,
            feature_mean=self.feature_mean.copy(),
            feature_std=self.feature_std.copy(),
            weights=self.weights.copy(),
            bias=self.bias,
        )
        cloned.n_train_samples = self.n_train_samples
        cloned.train_pos_rate = self.train_pos_rate
        cloned.train_p_wins_ = self.train_p_wins_.copy()
        return cloned

    @staticmethod
    def _unpack_segment_tuple(
        item: tuple[object, ...],
    ) -> tuple[
        ExecutionContext,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64] | None,
    ]:
        if len(item) == 6:
            return item[0], item[1], item[2], item[3], item[4], item[5]  # type: ignore[return-value]
        return item[0], item[1], item[2], item[3], item[4], None  # type: ignore[return-value]

    @staticmethod
    def _unpack_event_tuple(
        item: tuple[object, ...],
    ) -> tuple[
        ExecutionContext,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64] | None,
    ]:
        if len(item) == 7:
            return item[0], item[1], item[2], item[3], item[4], item[5], item[6]  # type: ignore[return-value]
        return item[0], item[1], item[2], item[3], item[4], item[5], None  # type: ignore[return-value]

    def fit_from_segments(
        self,
        segment_inputs: Sequence[tuple[object, ...]],
    ) -> Self:
        """Fit L2-Logistic weights strictly within each calibration segment (no cross-embargo)."""
        X_rows: list[NDArray[np.float64]] = []
        y_rows: list[float] = []
        for item in segment_inputs:
            seg_ctx, edges, stds, confs, vols, past_rets = self._unpack_segment_tuple(item)
            fwd_bps = _segment_forward_return_bps(
                seg_ctx,
                horizon=self.horizon,
                execution_price=self.execution_price,
            )
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            cost_bps = float(seg_ctx.cost_bps)
            min_edge = self.min_edge_cost_mult * cost_bps
            rt_cost = 2.0 * cost_bps
            n = len(seg_ctx.close_px)
            for t in range(n):
                e_t = float(edges[t])
                f_t = float(fwd_bps[t])
                if not (np.isfinite(e_t) and np.isfinite(f_t)):
                    continue
                if abs(e_t) < min_edge or e_t == 0.0:
                    continue
                side = 1.0 if e_t > 0.0 else -1.0
                pr_t = float(past_rets[t]) if (past_rets is not None and t < len(past_rets)) else 0.0
                feat = extract_meta_features(
                    proba=proba64[t],
                    edge_bps=e_t,
                    std_bps=float(stds[t]),
                    confidence=float(confs[t]),
                    cost_bps=cost_bps,
                    side_sign=side,
                    realized_vol=float(vols[t]) if t < len(vols) else 0.0,
                    use_realized_vol=self.use_realized_vol,
                    past_ret_z=pr_t,
                    use_exhaustion_features=self.use_exhaustion_features,
                )
                X_rows.append(feat)
                y_rows.append(1.0 if (side * f_t) > rt_cost else 0.0)

        n_feat = len(self.feature_names)
        if not X_rows:
            self.feature_mean = np.zeros(n_feat, dtype=np.float64)
            self.feature_std = np.ones(n_feat, dtype=np.float64)
            self.weights = np.zeros(n_feat, dtype=np.float64)
            self.bias = 0.0
            self.n_train_samples = 0
            self.train_pos_rate = 0.0
            self.train_p_wins_ = np.empty(0, dtype=np.float64)
            return self

        X_mat = np.vstack(X_rows)
        y_vec = np.asarray(y_rows, dtype=np.float64)
        mean = np.mean(X_mat, axis=0)
        std = np.std(X_mat, axis=0)
        std = np.where(std > 1e-6, std, 1.0)
        Z = np.clip((X_mat - mean) / std, -5.0, 5.0)
        w, b = _fit_l2_logistic_irls(Z, y_vec, l2_alpha=self.l2_alpha)

        self.feature_mean = mean.astype(np.float64)
        self.feature_std = std.astype(np.float64)
        self.weights = w.astype(np.float64)
        self.bias = float(b)
        self.n_train_samples = int(len(y_vec))
        self.train_pos_rate = float(np.mean(y_vec))
        self.train_p_wins_ = _sigmoid_array(Z @ w + b).astype(np.float64)
        return self

    def fit_from_trade_events(
        self,
        segment_event_inputs: Sequence[tuple[object, ...]],
        *,
        min_events: int = 10,
    ) -> Self:
        """Fit L2-Logistic strictly on actual primary-policy entry events & realized net trade PnL.

        Each tuple is ``(seg_ctx, primary_weights, edges, stds, confs, vols[, past_rets])``. Falls
        back to ``fit_from_segments`` when fewer than ``min_events`` closed trades occur on calibration.
        """
        X_rows: list[NDArray[np.float64]] = []
        y_rows: list[float] = []
        fallback_items: list[tuple[object, ...]] = []
        for item in segment_event_inputs:
            seg_ctx, weights, edges, stds, confs, vols, past_rets = self._unpack_event_tuple(item)
            fallback_items.append(
                (seg_ctx, edges, stds, confs, vols, past_rets)
                if past_rets is not None
                else (seg_ctx, edges, stds, confs, vols)
            )
            events = extract_trade_events(
                seg_ctx, weights, execution_price=self.execution_price
            )
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            cost_bps = float(seg_ctx.cost_bps)
            rt_cost = 2.0 * cost_bps
            for t_entry, side, gross_bps in events:
                e_t = float(edges[t_entry])
                if not np.isfinite(e_t):
                    continue
                pr_t = (
                    float(past_rets[t_entry])
                    if (past_rets is not None and t_entry < len(past_rets))
                    else 0.0
                )
                feat = extract_meta_features(
                    proba=proba64[t_entry],
                    edge_bps=e_t,
                    std_bps=float(stds[t_entry]),
                    confidence=float(confs[t_entry]),
                    cost_bps=cost_bps,
                    side_sign=side,
                    realized_vol=float(vols[t_entry]) if t_entry < len(vols) else 0.0,
                    use_realized_vol=self.use_realized_vol,
                    past_ret_z=pr_t,
                    use_exhaustion_features=self.use_exhaustion_features,
                )
                X_rows.append(feat)
                y_rows.append(1.0 if gross_bps > rt_cost else 0.0)

        if len(X_rows) < min_events:
            return self.fit_from_segments(fallback_items)

        X_mat = np.vstack(X_rows)
        y_vec = np.asarray(y_rows, dtype=np.float64)
        mean = np.mean(X_mat, axis=0)
        std = np.std(X_mat, axis=0)
        std = np.where(std > 1e-6, std, 1.0)
        Z = np.clip((X_mat - mean) / std, -5.0, 5.0)
        w, b = _fit_l2_logistic_irls(Z, y_vec, l2_alpha=self.l2_alpha)

        self.feature_mean = mean.astype(np.float64)
        self.feature_std = std.astype(np.float64)
        self.weights = w.astype(np.float64)
        self.bias = float(b)
        self.n_train_samples = int(len(y_vec))
        self.train_pos_rate = float(np.mean(y_vec))
        self.train_p_wins_ = _sigmoid_array(Z @ w + b).astype(np.float64)
        return self

    def evaluate_segments_auc(
        self,
        segment_inputs: Sequence[tuple[object, ...]],
        *,
        min_samples: int = 10,
    ) -> float:
        """Compute out-of-sample ROC-AUC on held-out bar-horizon segment labels."""
        y_true: list[float] = []
        y_score: list[float] = []
        for item in segment_inputs:
            seg_ctx, edges, stds, confs, vols, past_rets = self._unpack_segment_tuple(item)
            fwd_bps = _segment_forward_return_bps(
                seg_ctx,
                horizon=self.horizon,
                execution_price=self.execution_price,
            )
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            cost_bps = float(seg_ctx.cost_bps)
            min_edge = self.min_edge_cost_mult * cost_bps
            rt_cost = 2.0 * cost_bps
            for t in range(len(seg_ctx.close_px)):
                e_t = float(edges[t])
                f_t = float(fwd_bps[t])
                if not (np.isfinite(e_t) and np.isfinite(f_t)) or abs(e_t) < min_edge or e_t == 0.0:
                    continue
                side = 1.0 if e_t > 0.0 else -1.0
                pr_t = float(past_rets[t]) if (past_rets is not None and t < len(past_rets)) else 0.0
                y_score.append(
                    self.predict_p_win(
                        proba=proba64[t],
                        edge_bps=e_t,
                        std_bps=float(stds[t]),
                        confidence=float(confs[t]),
                        cost_bps=cost_bps,
                        side_sign=side,
                        realized_vol=float(vols[t]) if t < len(vols) else 0.0,
                        past_ret_z=pr_t,
                    )
                )
                y_true.append(1.0 if (side * f_t) > rt_cost else 0.0)
        if len(y_true) < min_samples:
            return 0.5
        return calc_binary_roc_auc(y_true, y_score)

    def evaluate_trade_events_auc(
        self,
        segment_event_inputs: Sequence[tuple[object, ...]],
        *,
        min_events: int = 4,
    ) -> float:
        """Compute out-of-sample ROC-AUC on held-out primary-policy closed trade events."""
        y_true: list[float] = []
        y_score: list[float] = []
        for item in segment_event_inputs:
            seg_ctx, weights, edges, stds, confs, vols, past_rets = self._unpack_event_tuple(item)
            events = extract_trade_events(
                seg_ctx, weights, execution_price=self.execution_price
            )
            proba64 = np.asarray(seg_ctx.proba, dtype=np.float64)
            cost_bps = float(seg_ctx.cost_bps)
            rt_cost = 2.0 * cost_bps
            for t_entry, side, gross_bps in events:
                e_t = float(edges[t_entry])
                if not np.isfinite(e_t):
                    continue
                pr_t = (
                    float(past_rets[t_entry])
                    if (past_rets is not None and t_entry < len(past_rets))
                    else 0.0
                )
                y_score.append(
                    self.predict_p_win(
                        proba=proba64[t_entry],
                        edge_bps=e_t,
                        std_bps=float(stds[t_entry]),
                        confidence=float(confs[t_entry]),
                        cost_bps=cost_bps,
                        side_sign=side,
                        realized_vol=float(vols[t_entry]) if t_entry < len(vols) else 0.0,
                        past_ret_z=pr_t,
                    )
                )
                y_true.append(1.0 if gross_bps > rt_cost else 0.0)
        if len(y_true) < min_events:
            return 0.5
        return calc_binary_roc_auc(y_true, y_score)

    def fit(
        self,
        ctx: StageFitContext,
        *,
        cal_upstream: Sequence[tuple[object, ...]] | None = None,
    ) -> Self:
        if cal_upstream is not None:
            return self.fit_from_segments(cal_upstream)
        if not ctx.cal_segments:
            return self
        # Fallback when fit() is invoked standalone without upstream signals: use scores as proxy edge
        fallback_inputs = []
        for _, seg_ctx, _ in ctx.cal_segments:
            n = len(seg_ctx.close_px)
            edges = np.asarray(seg_ctx.scores, dtype=np.float64)
            stds = np.ones(n, dtype=np.float64)
            confs = entropy_confidence(seg_ctx.proba).astype(np.float64)
            vols = np.zeros(n, dtype=np.float64)
            fallback_inputs.append((seg_ctx, edges, stds, confs, vols))
        return self.fit_from_segments(fallback_inputs)

    def reset(self) -> None:
        return None

    def predict_p_win(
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
    ) -> float:
        x = extract_meta_features(
            proba=proba,
            edge_bps=edge_bps,
            std_bps=std_bps,
            confidence=confidence,
            cost_bps=cost_bps,
            side_sign=side_sign,
            realized_vol=realized_vol,
            use_realized_vol=self.use_realized_vol,
            past_ret_z=past_ret_z,
            use_exhaustion_features=self.use_exhaustion_features,
        )
        z = np.clip((x - self.feature_mean) / self.feature_std, -5.0, 5.0)
        logit = float(np.dot(self.weights, z) + self.bias)
        return _sigmoid_scalar(logit)

    def apply_gate(self, *, weight: float, prev_weight: float, p_win: float) -> float:
        if self.threshold <= 0.0 or abs(weight) <= 1e-12:
            return weight
        is_new_or_flip = abs(prev_weight) <= 1e-9 or (weight * prev_weight < 0.0)
        if self.mode == "entry_gate":
            if is_new_or_flip and p_win < self.threshold:
                return 0.0
            return weight
        # mode == "scale": bet-size on entry/flip; hold entry size on same-side bars (zero churn)
        if is_new_or_flip:
            if p_win < self.threshold:
                return 0.0
            span = max(self.scale_full_prob - self.threshold, 1e-6)
            mult = min(1.0, max(0.0, (p_win - self.threshold) / span))
            return float(np.clip(weight * mult, -1.0, 1.0))
        capped = min(abs(prev_weight), abs(weight))
        return float(math.copysign(capped, weight))

    def step(self, state: ExecutionState) -> None:
        if abs(state.weight) <= 1e-12:
            state.signals["meta_p_win"] = 0.0
            return
        side = 1.0 if state.weight > 0.0 else -1.0
        p_win = self.predict_p_win(
            proba=state.bar.proba,
            edge_bps=state.signals.get("edge_bps", 0.0),
            std_bps=state.signals.get("std_bps", 1.0),
            confidence=state.signals.get("confidence", 1.0),
            cost_bps=state.bar.cost_bps,
            side_sign=side,
            realized_vol=state.signals.get("realized_vol", 0.0),
            past_ret_z=state.signals.get("past_ret_z", 0.0),
        )
        state.signals["meta_p_win"] = p_win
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
                "mode": self.mode,
                "scale_full_prob": self.scale_full_prob,
                "l2_alpha": self.l2_alpha,
                "horizon": self.horizon,
                "execution_price": self.execution_price,
                "min_edge_cost_mult": self.min_edge_cost_mult,
                "use_realized_vol": self.use_realized_vol,
                "use_exhaustion_features": self.use_exhaustion_features,
                "feature_names": list(self.feature_names),
                "feature_mean": [float(v) for v in self.feature_mean],
                "feature_std": [float(v) for v in self.feature_std],
                "weights": [float(v) for v in self.weights],
                "bias": float(self.bias),
            },
        )

    @classmethod
    def from_spec(cls, spec: StageSpec) -> Self:
        p = spec.params
        return cls(
            threshold=float(p.get("threshold", 0.50)),
            mode=str(p.get("mode", "entry_gate")),  # type: ignore[arg-type]
            scale_full_prob=float(p.get("scale_full_prob", 0.65)),
            l2_alpha=float(p.get("l2_alpha", 1.0)),
            horizon=int(p.get("horizon", 21)),
            execution_price=str(p.get("execution_price", "next_open")),  # type: ignore[arg-type]
            min_edge_cost_mult=float(p.get("min_edge_cost_mult", 1.0)),
            use_realized_vol=bool(p.get("use_realized_vol", True)),
            use_exhaustion_features=bool(p.get("use_exhaustion_features", False)),
            feature_mean=p.get("feature_mean"),
            feature_std=p.get("feature_std"),
            weights=p.get("weights"),
            bias=float(p.get("bias", 0.0)),
        )
