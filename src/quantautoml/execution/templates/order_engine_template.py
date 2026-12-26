"""Standalone Predict-to-Order engine (pure Python stdlib + numpy only)."""

from __future__ import annotations

import json
import math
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
        raw_vars = cfg.get("class_vars_bps2")
        if raw_vars and len(raw_vars) == len(self._means):
            self._vars = np.maximum(np.asarray(raw_vars, dtype=np.float64), 1.0)
        else:
            self._vars = np.ones(len(self._means), dtype=np.float64)
        self._edge_horizon: int = max(int(cfg.get("edge_horizon", 21)), 1)
        self._bar_minutes: int = max(int(cfg.get("session_bar_minutes", 5)), 1)
        self._session_scaling: bool = bool(cfg.get("session_scaling", True))
        self._edge_center_window: int = max(int(cfg.get("edge_center_window", 0)), 0)
        self._edge_center_method: str = str(cfg.get("edge_center_method", "mean"))
        self._edge_center_min_warmup: int = max(int(cfg.get("edge_center_min_warmup", 0)), 0)
        self._edge_bias_bps: float = float(cfg.get("edge_bias_bps", 0.0))
        self._pipeline_preset: str = str(cfg.get("pipeline_preset", "standard"))
        self._params: dict[str, object] = dict(cfg["policy_params"])
        self._delta: float = float(cfg["rebalance_delta"])
        vta = cfg.get("vol_target_annual")
        self._vol_target: float | None = (
            None if (vta is None or self._pipeline_preset == "pure_proba") else float(vta)
        )
        self._vol_lookback: int = int(cfg["vol_lookback"])
        self._vol_lock_on_entry: bool = bool(cfg.get("vol_lock_on_entry", False))
        self._periods_per_year: float = float(cfg["periods_per_year"])
        self._sqrt_ppy: float = float(np.sqrt(self._periods_per_year))
        self._min_conf: float = float(cfg["min_confidence"])
        self._rank_window: int = int(self._params.get("rank_window", 2))
        sft = cfg.get("session_flat_time")
        self._flat_minutes: int | None = (
            None if sft is None else int(str(sft)[:2]) * 60 + int(str(sft)[3:5])
        )
        self._meta_enabled: bool = False
        self._meta_threshold: float = 0.0
        self._meta_mode: str = "entry_gate"
        self._meta_scale_full: float = 0.65
        self._meta_use_vol: bool = True
        self._meta_use_exhaustion: bool = False
        self._meta_mean = np.zeros(0, dtype=np.float64)
        self._meta_std = np.ones(0, dtype=np.float64)
        self._meta_weights = np.zeros(0, dtype=np.float64)
        self._meta_bias: float = 0.0
        self._tk_enabled: bool = False
        self._tk_threshold: float = 0.0
        self._tk_lr: float = 0.08
        self._tk_base_logit: float = 0.0
        self._tk_kelly_fraction: float = 0.5
        self._tk_min_size: float = 0.25
        self._tk_payoff_ratio: float = 1.5
        self._tk_kelly_ref: float = 0.25
        self._tk_use_vol: bool = True
        self._tk_trees: list[dict[str, list]] = []
        for st in cfg.get("stages", []):
            if not isinstance(st, dict):
                continue
            if st.get("name") == "meta_label_gate":
                mp = st.get("params", {})
                self._meta_threshold = float(mp.get("threshold", 0.0))
                self._meta_mode = str(mp.get("mode", "entry_gate"))
                self._meta_scale_full = float(mp.get("scale_full_prob", 0.65))
                self._meta_use_vol = bool(mp.get("use_realized_vol", True))
                self._meta_use_exhaustion = bool(mp.get("use_exhaustion_features", False))
                self._meta_mean = np.asarray(mp.get("feature_mean", []), dtype=np.float64)
                self._meta_std = np.maximum(
                    np.asarray(mp.get("feature_std", []), dtype=np.float64), 1e-6
                )
                self._meta_weights = np.asarray(mp.get("weights", []), dtype=np.float64)
                self._meta_bias = float(mp.get("bias", 0.0))
                self._meta_enabled = self._meta_threshold > 0.0 and self._meta_weights.size > 0
                break
            if st.get("name") == "boosted_tree_kelly":
                tp = st.get("params", {})
                self._tk_threshold = float(tp.get("threshold", 0.0))
                self._tk_lr = float(tp.get("learning_rate", 0.08))
                self._tk_base_logit = float(tp.get("base_logit", 0.0))
                self._tk_kelly_fraction = float(tp.get("kelly_fraction", 0.5))
                self._tk_min_size = float(tp.get("min_size", 0.25))
                self._tk_payoff_ratio = float(tp.get("payoff_ratio", 1.5))
                self._tk_kelly_ref = max(float(tp.get("kelly_ref", 0.25)), 0.05)
                self._tk_use_vol = bool(tp.get("use_realized_vol", True))
                raw_trees = tp.get("trees", [])
                self._tk_trees = list(raw_trees) if isinstance(raw_trees, list) else []
                self._tk_enabled = self._tk_threshold > 0.0 and (
                    len(self._tk_trees) > 0 or abs(self._tk_base_logit) > 1e-12
                )
                break
        self.reset()

    def reset(self) -> None:
        self._policy_state: float = 0.0
        self._score_buf: deque[float] = deque()
        self._score_sorted: list[float] = []
        self._edge_buf: deque[float] = deque()
        self._edge_sorted: list[float] = []
        self._edge_sum: float = 0.0
        self._prev_close: float | None = None
        self._rets: deque[float] = deque()
        self._ret_sum: float = 0.0
        self._ret_sum_sq: float = 0.0
        self._locked_scale: float | None = None
        self._locked_dir: int = 0
        self._prev_weight: float = 0.0
        self._turnover_prev: float = 0.0

    def reset_position_state(self) -> None:
        """Reset active position/turnover state after warm-up while keeping rolling buffers."""
        self._policy_state = 0.0
        self._prev_close = None
        self._locked_scale = None
        self._locked_dir = 0
        self._prev_weight = 0.0
        self._turnover_prev = 0.0

    def warmup(
        self,
        proba: np.ndarray,
        scores: np.ndarray,
        close_px: np.ndarray,
        cost_bps: float,
        timestamps: np.ndarray | None = None,
        *,
        target_first_ts: np.datetime64 | None = None,
    ) -> None:
        """Warm up causal rolling buffers from a strictly preceding chronological tail."""
        if timestamps is not None and target_first_ts is not None and not np.isnat(target_first_ts):
            wu_ts = np.asarray(timestamps)
            valid_wu = wu_ts[~np.isnat(wu_ts)]
            if valid_wu.size > 0 and valid_wu[-1] >= target_first_ts:
                raise ValueError("warmup timestamps must strictly precede target timestamps")
        max_k = 0
        if self._edge_center_window >= 2:
            max_k = max(max_k, self._edge_center_window)
        if self._policy_name == "neutral_cross":
            max_k = max(max_k, self._rank_window)
        if self._vol_target is not None:
            max_k = max(max_k, self._vol_lookback + 1)
        n_wu = len(close_px)
        if n_wu == 0 or max_k == 0:
            return
        start = max(0, n_wu - max_k)
        ts_tail = None if timestamps is None else timestamps[start:]
        mods = (
            (ts_tail.astype("datetime64[m]").astype(np.int64) % 1440)
            if (self._flat_minutes is not None and ts_tail is not None)
            else None
        )
        for i, t in enumerate(range(start, n_wu)):
            mod_t = None if (mods is None or (ts_tail is not None and np.isnat(ts_tail[i]))) else int(mods[i])
            self.step(
                proba[t],
                float(scores[t]),
                float(close_px[t]),
                cost_bps,
                minute_of_day=mod_t,
            )
        self.reset_position_state()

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

    def _tau_rem(self, minute_of_day: int | None) -> float:
        if not self._session_scaling or self._flat_minutes is None or minute_of_day is None:
            return 1.0
        b_rem = max(0.0, float(self._flat_minutes - minute_of_day) / float(self._bar_minutes))
        return min(1.0, b_rem / float(self._edge_horizon))

    def _policy_step(
        self,
        score_t: float,
        edge_bps_t: float,
        cost_bps: float,
        std_bps_t: float,
        tau_rem: float,
    ) -> float:
        if self._policy_name == "risk_adjusted_ev":
            if (
                not np.isfinite(edge_bps_t)
                or not np.isfinite(std_bps_t)
                or not np.isfinite(tau_rem)
                or tau_rem <= 0.0
            ):
                self._policy_state = 0.0
                return 0.0
            edge_rem = float(tau_rem) * float(edge_bps_t)
            std_rem = math.sqrt(float(tau_rem)) * float(std_bps_t)
            if not np.isfinite(edge_rem) or not np.isfinite(std_rem) or std_rem <= 1e-6:
                self._policy_state = 0.0
                return 0.0
            c_rt = 2.0 * max(cost_bps, 0.5)
            z_enter = float(self._params["z_enter"])
            z_exit = float(self._params.get("z_exit", 0.0))
            hold_ratio = edge_rem / std_rem
            if self._policy_state == 1.0 and hold_ratio <= z_exit:
                self._policy_state = 0.0
            elif self._policy_state == -1.0 and -hold_ratio <= z_exit:
                self._policy_state = 0.0
            if self._policy_state == 0.0:
                if (edge_rem - c_rt) / std_rem >= z_enter:
                    self._policy_state = 1.0
                elif (-edge_rem - c_rt) / std_rem >= z_enter:
                    self._policy_state = -1.0
            return self._policy_state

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

    def _apply_meta_label_gate(
        self,
        *,
        proba_t: np.ndarray,
        eff_edge: float,
        std_t: float,
        conf_t: float,
        cost_bps: float,
        realized_vol: float,
        past_ret_z: float,
        adj_w: float,
    ) -> float:
        if not self._meta_enabled or abs(adj_w) <= 1e-12:
            return adj_w
        is_new_or_flip = abs(self._prev_weight) <= 1e-9 or (adj_w * self._prev_weight < 0.0)
        if not is_new_or_flip:
            if self._meta_mode == "entry_gate":
                return adj_w
            capped = min(abs(self._prev_weight), abs(adj_w))
            return float(math.copysign(capped, adj_w))
        p = np.clip(np.asarray(proba_t, dtype=np.float64), 0.0, 1.0)
        total = float(np.sum(p))
        k = p.shape[0]
        if k == 0:
            return adj_w
        p = p / total if total > 0.0 else np.full(k, 1.0 / float(k), dtype=np.float64)
        half = k // 2
        p_move = float(1.0 - p[half]) if (k % 2 == 1 and k >= 3) else 1.0
        p_aligned_tail = float(p[-1]) if adj_w > 0.0 else float(p[0])
        abs_edge = abs(float(eff_edge)) if math.isfinite(eff_edge) else 0.0
        safe_std = max(float(std_t), 1e-6) if math.isfinite(std_t) else 1.0
        _ = cost_bps
        ev_z = abs_edge / safe_std
        vals = [
            ev_z,
            p_aligned_tail,
            p_move,
            float(np.clip(conf_t, 0.0, 1.0)) if math.isfinite(conf_t) else 0.0,
        ]
        if self._meta_use_vol:
            vals.append(float(realized_vol) if math.isfinite(realized_vol) else 0.0)
        if self._meta_use_exhaustion:
            vals.append(min(ev_z * ev_z, 25.0))
            signed_side = 1.0 if adj_w > 0.0 else -1.0
            vals.append(signed_side * (float(past_ret_z) if math.isfinite(past_ret_z) else 0.0))
        x = np.asarray(vals, dtype=np.float64)
        z = np.clip((x - self._meta_mean) / self._meta_std, -5.0, 5.0)
        logit = float(np.dot(self._meta_weights, z) + self._meta_bias)
        z_clip = max(-30.0, min(30.0, logit))
        p_win = 1.0 / (1.0 + math.exp(-z_clip))
        if self._meta_mode == "entry_gate":
            if p_win < self._meta_threshold:
                return 0.0
            return adj_w
        if p_win < self._meta_threshold:
            return 0.0
        span = max(self._meta_scale_full - self._meta_threshold, 1e-6)
        mult = min(1.0, max(0.0, (p_win - self._meta_threshold) / span))
        return float(np.clip(adj_w * mult, -1.0, 1.0))

    def _apply_tree_kelly_gate(
        self,
        *,
        proba_t: np.ndarray,
        eff_edge: float,
        std_t: float,
        conf_t: float,
        realized_vol: float,
        past_ret_z: float,
        minute_of_day: int | None,
        adj_w: float,
    ) -> float:
        if not self._tk_enabled or abs(adj_w) <= 1e-12:
            return adj_w
        is_new_or_flip = abs(self._prev_weight) <= 1e-9 or (adj_w * self._prev_weight < 0.0)
        if not is_new_or_flip:
            if self._tk_kelly_fraction <= 0.0:
                return adj_w
            capped = min(abs(self._prev_weight), abs(adj_w))
            return float(math.copysign(capped, adj_w))
        p = np.clip(np.asarray(proba_t, dtype=np.float64), 0.0, 1.0)
        total = float(np.sum(p))
        k = p.shape[0]
        if k == 0:
            return adj_w
        p = p / total if total > 0.0 else np.full(k, 1.0 / float(k), dtype=np.float64)
        half = k // 2
        p_move = float(1.0 - p[half]) if (k % 2 == 1 and k >= 3) else 1.0
        p_aligned_tail = float(p[-1]) if adj_w > 0.0 else float(p[0])
        abs_edge = abs(float(eff_edge)) if math.isfinite(eff_edge) else 0.0
        safe_std = max(float(std_t), 1e-6) if math.isfinite(std_t) else 1.0
        ev_z = abs_edge / safe_std
        vals = [
            ev_z,
            p_aligned_tail,
            p_move,
            float(np.clip(conf_t, 0.0, 1.0)) if math.isfinite(conf_t) else 0.0,
        ]
        if self._tk_use_vol:
            vals.append(float(realized_vol) if math.isfinite(realized_vol) else 0.0)
        vals.append(min(ev_z * ev_z, 25.0))
        signed_side = 1.0 if adj_w > 0.0 else -1.0
        vals.append(signed_side * (float(past_ret_z) if math.isfinite(past_ret_z) else 0.0))
        phase = 0.5 if minute_of_day is None else min(max(float(minute_of_day) / 1440.0, 0.0), 1.0)
        vals.append(phase)
        x = np.asarray(vals, dtype=np.float64)
        raw = self._tk_base_logit
        for tree in self._tk_trees:
            feats = tree["feature"]
            thrs = tree["threshold"]
            lefts = tree["left"]
            rights = tree["right"]
            values = tree["value"]
            idx = 0
            while True:
                f = int(feats[idx])
                if f < 0 or f >= x.size:
                    raw += self._tk_lr * float(values[idx])
                    break
                idx = int(lefts[idx]) if float(x[f]) <= float(thrs[idx]) else int(rights[idx])
        z_clip = max(-30.0, min(30.0, raw))
        p_win = 1.0 / (1.0 + math.exp(-z_clip))
        if p_win < self._tk_threshold:
            return 0.0
        if self._tk_kelly_fraction <= 0.0:
            return adj_w
        f_star = max(0.0, p_win - (1.0 - p_win) / self._tk_payoff_ratio)
        raw_scale = self._tk_min_size + (1.0 - self._tk_min_size) * (
            self._tk_kelly_fraction * f_star / self._tk_kelly_ref
        )
        scale = min(1.0, max(self._tk_min_size, raw_scale))
        return float(np.clip(adj_w * scale, -1.0, 1.0))

    def step(
        self,
        proba_t: np.ndarray,
        score_t: float,
        close_t: float,
        cost_bps: float,
        minute_of_day: int | None = None,
    ) -> float:
        p = np.asarray(proba_t, dtype=np.float64)
        edge_t = float(p @ self._means)
        var_t = float(np.sum(p * (self._vars + (self._means - edge_t) ** 2)))
        std_t = float(np.sqrt(max(var_t, 1.0)))
        if np.isfinite(edge_t):
            shifted_edge = edge_t - self._edge_bias_bps
            if self._edge_center_window >= 2:
                req = max(1, self._edge_center_min_warmup)
                if len(self._edge_buf) >= req:
                    if self._edge_center_method == "median":
                        m = len(self._edge_sorted)
                        mid = m // 2
                        center = (
                            self._edge_sorted[mid]
                            if (m % 2 == 1)
                            else 0.5 * (self._edge_sorted[mid - 1] + self._edge_sorted[mid])
                        )
                    else:
                        center = self._edge_sum / float(len(self._edge_buf))
                    eff_edge = shifted_edge - center
                else:
                    eff_edge = shifted_edge
                if len(self._edge_buf) == self._edge_center_window:
                    old = self._edge_buf.popleft()
                    self._edge_sum -= old
                    if self._edge_center_method == "median":
                        idx = bisect_left(self._edge_sorted, old)
                        if idx < len(self._edge_sorted) and self._edge_sorted[idx] == old:
                            self._edge_sorted.pop(idx)
                self._edge_buf.append(shifted_edge)
                self._edge_sum += shifted_edge
                if self._edge_center_method == "median":
                    insort(self._edge_sorted, shifted_edge)
            else:
                eff_edge = shifted_edge
        else:
            eff_edge = edge_t
        tau_rem = self._tau_rem(minute_of_day)
        conf_t = self._confidence(p)
        adj_w = self._policy_step(float(score_t), eff_edge, float(cost_bps), std_t, tau_rem)

        # Volatility targeting overlay
        realized_vol = 0.0
        past_ret_z = 0.0
        if self._vol_target is not None:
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
            cur_scale = 1.0
            if len(self._rets) >= self._vol_lookback:
                n = float(len(self._rets))
                var = max(0.0, (self._ret_sum_sq - (self._ret_sum * self._ret_sum) / n) / (n - 1.0))
                sd = float(np.sqrt(var))
                ann_vol = sd * self._sqrt_ppy
                if np.isfinite(ann_vol):
                    realized_vol = ann_vol
                    if ann_vol > 1e-12:
                        cur_scale = min(1.0, self._vol_target / ann_vol)
                if np.isfinite(sd) and sd > 1e-12:
                    rz = self._ret_sum / (sd * float(np.sqrt(n)))
                    if np.isfinite(rz):
                        past_ret_z = float(np.clip(rz, -5.0, 5.0))
            if not self._vol_lock_on_entry:
                adj_w = float(np.clip(adj_w * cur_scale, -1.0, 1.0))
            elif abs(adj_w) <= 1e-12:
                self._locked_scale = None
                self._locked_dir = 0
                adj_w = 0.0
            else:
                cur_dir = 1 if adj_w > 0.0 else -1
                if (
                    abs(self._prev_weight) <= 1e-12
                    or self._prev_weight * adj_w < 0.0
                    or self._locked_scale is None
                    or cur_dir != self._locked_dir
                ):
                    self._locked_scale = cur_scale
                    self._locked_dir = cur_dir
                adj_w = float(np.clip(adj_w * self._locked_scale, -1.0, 1.0))

        # Meta-labeling gate/sizer stage
        adj_w = self._apply_meta_label_gate(
            proba_t=p,
            eff_edge=eff_edge,
            std_t=std_t,
            conf_t=conf_t,
            cost_bps=float(cost_bps),
            realized_vol=realized_vol,
            past_ret_z=past_ret_z,
            adj_w=adj_w,
        )
        # BoostedTreeKelly gate/sizer stage
        adj_w = self._apply_tree_kelly_gate(
            proba_t=p,
            eff_edge=eff_edge,
            std_t=std_t,
            conf_t=conf_t,
            realized_vol=realized_vol,
            past_ret_z=past_ret_z,
            minute_of_day=minute_of_day,
            adj_w=adj_w,
        )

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
        *,
        warmup_proba: np.ndarray | None = None,
        warmup_scores: np.ndarray | None = None,
        warmup_close_px: np.ndarray | None = None,
        warmup_timestamps: np.ndarray | None = None,
    ) -> np.ndarray:
        self.reset()
        n = len(close_px)
        if (
            warmup_proba is not None
            and warmup_scores is not None
            and warmup_close_px is not None
        ):
            first_ts = timestamps[0] if (timestamps is not None and n > 0) else None
            self.warmup(
                warmup_proba,
                warmup_scores,
                warmup_close_px,
                cost_bps,
                timestamps=warmup_timestamps,
                target_first_ts=first_ts,
            )
        mods = (
            (timestamps.astype("datetime64[m]").astype(np.int64) % 1440)
            if ((self._flat_minutes is not None or self._tk_enabled) and timestamps is not None)
            else None
        )
        out = np.empty(n, dtype=np.float64)
        for t in range(n):
            mod_t = None if (mods is None or (timestamps is not None and np.isnat(timestamps[t]))) else int(mods[t])
            out[t] = self.step(
                proba[t],
                float(scores[t]),
                float(close_px[t]),
                cost_bps,
                minute_of_day=mod_t,
            )
        return out
