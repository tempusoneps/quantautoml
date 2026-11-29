"""Standalone Predict-to-Order engine (pure Python stdlib + numpy only, RULE-07)."""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right, insort
from collections import deque
from pathlib import Path

import numpy as np


class OrderEngine:
    """Decoupled causal order engine loaded from ``02_policy_artifact.json``."""

    def __init__(self, artifact_path: str | Path) -> None:
        cfg = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
        self._policy_name: str = str(cfg["policy_name"])
        self._means = np.asarray(cfg["class_means_bps"], dtype=np.float64)
        self._params: dict[str, object] = dict(cfg["policy_params"])
        self._delta: float = float(cfg["rebalance_delta"])
        vta = cfg.get("vol_target_annual")
        self._vol_target: float | None = None if vta is None else float(vta)
        self._vol_lookback: int = int(cfg["vol_lookback"])
        self._periods_per_year: float = float(cfg["periods_per_year"])
        self._sqrt_ppy: float = float(np.sqrt(self._periods_per_year))
        self._min_conf: float = float(cfg["min_confidence"])
        self._rank_window: int = int(self._params.get("rank_window", 2))
        sft = cfg.get("session_flat_time")
        self._flat_minutes: int | None = (
            None if sft is None else int(str(sft)[:2]) * 60 + int(str(sft)[3:5])
        )
        self.reset()

    def reset(self) -> None:
        self._policy_state: float = 0.0
        self._score_buf: deque[float] = deque()
        self._score_sorted: list[float] = []
        self._prev_close: float | None = None
        self._rets: deque[float] = deque()
        self._ret_sum: float = 0.0
        self._ret_sum_sq: float = 0.0
        self._prev_weight: float = 0.0
        self._turnover_prev: float = 0.0

    @staticmethod
    def _confidence(proba_t: np.ndarray) -> float:
        p = np.asarray(proba_t, dtype=np.float64)
        c = p.shape[0]
        if c <= 1:
            return 1.0
        p_safe = np.clip(p, 1e-12, 1.0)
        p_safe = p_safe / float(p_safe.sum())
        ent = -float(np.sum(p_safe * np.log(p_safe)))
        return float(np.clip(1.0 - ent / np.log(float(c)), 0.0, 1.0))

    def _policy_step(self, score_t: float, edge_bps_t: float, cost_bps: float) -> float:
        if self._policy_name == "cost_aware_deadzone":
            if not np.isfinite(edge_bps_t):
                self._policy_state = 0.0
                return 0.0
            enter_thr = float(self._params["cost_multiplier"]) * max(cost_bps, 0.5)
            exit_thr = float(self._params.get("exit_multiplier", 0.0)) * max(cost_bps, 0.5)
            if self._policy_state == 1.0 and edge_bps_t <= exit_thr:
                self._policy_state = 0.0
            elif self._policy_state == -1.0 and edge_bps_t >= -exit_thr:
                self._policy_state = 0.0
            if self._policy_state == 0.0:
                if edge_bps_t >= enter_thr:
                    self._policy_state = 1.0
                elif edge_bps_t <= -enter_thr:
                    self._policy_state = -1.0
            return self._policy_state

        if self._policy_name == "neutral_cross":
            if len(self._score_buf) == self._rank_window:
                old = self._score_buf.popleft()
                if np.isfinite(old):
                    idx = bisect_left(self._score_sorted, old)
                    if idx < len(self._score_sorted) and self._score_sorted[idx] == old:
                        self._score_sorted.pop(idx)
            self._score_buf.append(score_t)
            if np.isfinite(score_t):
                insort(self._score_sorted, score_t)
            if not np.isfinite(score_t) or len(self._score_buf) < self._rank_window:
                self._policy_state = 0.0
                return 0.0
            n_fin = len(self._score_sorted)
            if n_fin < 2:
                self._policy_state = 0.0
                return 0.0
            less = bisect_left(self._score_sorted, score_t)
            equal = bisect_right(self._score_sorted, score_t) - less
            pct = (less + 0.5 * (equal - 1)) / (n_fin - 1)
            enter_p = float(self._params["enter_pct"])
            exit_p = float(self._params["exit_pct"])
            if self._policy_state == 1.0 and pct < 1.0 - exit_p:
                self._policy_state = 0.0
            elif self._policy_state == -1.0 and pct > exit_p:
                self._policy_state = 0.0
            if self._policy_state == 0.0:
                if pct >= 1.0 - enter_p:
                    self._policy_state = 1.0
                elif pct <= enter_p:
                    self._policy_state = -1.0
            return self._policy_state

        if self._policy_name == "continuous_vol_target":
            deadzone = float(self._params.get("deadzone_bps", 0.0))
            if not np.isfinite(edge_bps_t) or abs(edge_bps_t) <= deadzone:
                return 0.0
            return float(np.clip(edge_bps_t / float(self._params["edge_scale_bps"]), -1.0, 1.0))

        raise ValueError(f"Unsupported policy_name: {self._policy_name!r}")

    def step(
        self,
        proba_t: np.ndarray,
        score_t: float,
        close_t: float,
        cost_bps: float,
        minute_of_day: int | None = None,
    ) -> float:
        edge_t = float(np.asarray(proba_t, dtype=np.float64) @ self._means)
        conf_t = self._confidence(proba_t)
        adj_w = self._policy_step(float(score_t), edge_t, float(cost_bps))

        # Volatility targeting overlay
        if self._prev_close is not None and self._prev_close > 0.0 and np.isfinite(close_t):
            r = close_t / self._prev_close - 1.0
            if len(self._rets) == self._vol_lookback:
                old = self._rets.popleft()
                self._ret_sum -= old
                self._ret_sum_sq -= old * old
            self._rets.append(r)
            self._ret_sum += r
            self._ret_sum_sq += r * r
        self._prev_close = float(close_t)
        if self._vol_target is not None and len(self._rets) >= self._vol_lookback:
            n = float(len(self._rets))
            var = max(0.0, (self._ret_sum_sq - (self._ret_sum * self._ret_sum) / n) / (n - 1.0))
            ann_vol = float(np.sqrt(var)) * self._sqrt_ppy
            if np.isfinite(ann_vol) and ann_vol > 1e-12:
                adj_w = float(np.clip(adj_w * min(1.0, self._vol_target / ann_vol), -1.0, 1.0))

        # Entropy gate overlay
        if self._min_conf > 0.0 and self._prev_weight == 0.0 and adj_w != 0.0 and conf_t < self._min_conf:
            adj_w = 0.0

        # Session flat guard
        if (
            self._flat_minutes is not None
            and minute_of_day is not None
            and minute_of_day >= self._flat_minutes
        ):
            self._turnover_prev = 0.0
            self._prev_weight = 0.0
            return 0.0

        # No-Trade Band turnover controller
        if not np.isfinite(adj_w):
            self._turnover_prev = 0.0
        elif self._delta == 0.0 or abs(adj_w - self._turnover_prev) >= self._delta:
            self._turnover_prev = float(np.clip(adj_w, -1.0, 1.0))

        self._prev_weight = self._turnover_prev
        return self._turnover_prev

    def generate_batch(
        self,
        proba: np.ndarray,
        scores: np.ndarray,
        close_px: np.ndarray,
        cost_bps: float,
        timestamps: np.ndarray | None = None,
    ) -> np.ndarray:
        self.reset()
        n = len(close_px)
        mods = (
            (timestamps.astype("datetime64[m]").astype(np.int64) % 1440)
            if (self._flat_minutes is not None and timestamps is not None)
            else None
        )
        out = np.empty(n, dtype=np.float64)
        for t in range(n):
            out[t] = self.step(
                proba[t],
                float(scores[t]),
                float(close_px[t]),
                cost_bps,
                minute_of_day=None if mods is None else int(mods[t]),
            )
        return out
