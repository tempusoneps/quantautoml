"""Pipeline configuration loaded from a TOML file and validated with Pydantic."""

from __future__ import annotations

import math
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def parse_iso_bound(value: str, *, end_of_day: bool = False) -> datetime:
    """Parse an ISO-8601 date or datetime string into a UTC-aware ``datetime``.

    A date-only string (``YYYY-MM-DD``) becomes ``00:00:00+00:00`` when ``end_of_day=False``
    or ``23:59:59.999999+00:00`` when ``end_of_day=True``. Naive datetimes are assumed UTC.
    """
    s = value.strip()
    if not s:
        raise ValueError("date bound must not be empty")
    is_date_only = len(s) == 10 and "T" not in s and "t" not in s and " " not in s
    dt = datetime.fromisoformat(s)
    if is_date_only and end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59, microsecond=999_999)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DataConfig(_Strict):
    features_path: Path
    labels_path: Path | None = None
    timestamp_col: str = "timestamp"
    min_match_ratio: float = Field(default=0.95, gt=0.0, le=1.0)
    date_from: str | None = None
    date_to: str | None = None

    @model_validator(mode="after")
    def _validate_date_range(self) -> Self:
        start = parse_iso_bound(self.date_from, end_of_day=False) if self.date_from is not None else None
        end = parse_iso_bound(self.date_to, end_of_day=True) if self.date_to is not None else None
        if start is not None and end is not None and start > end:
            raise ValueError(f"data.date_from ({self.date_from!r}) must be <= data.date_to ({self.date_to!r})")
        return self


class LabelsConfig(_Strict):
    selected: str | None = None
    # True: ingestion keeps only the selected label column and ignores every other
    # label column (they are neither type-checked nor exposed as labels_aux).
    ignore_other_columns: bool = False
    # Text label -> directional number (e.g. {"Long": 1, "Short": -1, "None": 0}).
    # Several texts may share a number (they merge into one class). Applied in ingestion;
    # `classes_` then holds the mapped numbers in ascending order.
    mapping: dict[str, float] | None = None

    @field_validator("mapping")
    @classmethod
    def _mapping_is_usable(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        if v is not None:
            if not v:
                raise ValueError("labels.mapping must not be empty")
            if not all(math.isfinite(x) for x in v.values()):
                raise ValueError("labels.mapping values must be finite numbers")
        return v


class SplitConfig(_Strict):
    horizon_h: int = Field(ge=1)
    static_ratios: tuple[int, int, int, int, int] = (60, 10, 10, 10, 10)

    @field_validator("static_ratios")
    @classmethod
    def _static_ratios_valid(
        cls, v: tuple[int, int, int, int, int]
    ) -> tuple[int, int, int, int, int]:
        if any(r <= 0 for r in v):
            raise ValueError("split.static_ratios entries must all be > 0")
        if sum(v) != 100:
            raise ValueError(f"split.static_ratios must sum to 100, got {sum(v)}")
        return v


_ALLOWED_MODELS = {"lightgbm", "xgboost", "catboost"}


class FeaturesConfig(_Strict):
    mode: Literal["funnel_stat", "funnel_gbdt", "dual_gbdt"] = "funnel_stat"
    ic_horizons: dict[int, str] = Field(default_factory=dict)
    target_horizon: int | None = None
    # Ingestion derives any ic_horizons column missing from the labels file as
    # fwd_ret_h = price[t+h] / price[t] - 1 using this feature column.
    price_col: str = "Close"
    icir_min: float = 0.30
    fdr_alpha: float = Field(default=0.05, gt=0.0, le=0.05)
    rolling_window: int = Field(default=63, ge=2)
    dcor_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    cluster_distance: float = Field(default=0.30, gt=0.0, lt=1.0)
    max_nan_ratio: float = Field(default=0.6, gt=0.0, le=1.0)
    min_unique_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    max_top_freq_ratio: float = Field(default=0.995, gt=0.0, le=1.0)
    min_cv: float = Field(default=1e-6, ge=0.0)
    max_peak_var_ratio: float | None = Field(default=None, gt=0.0)
    max_temporal_drift: float | None = Field(default=1.5, gt=0.0)
    max_unconditional_drift: float | None = Field(default=None, gt=0.0)
    max_block_std_ratio: float | None = Field(default=None, gt=1.0)
    max_adjacent_equal_ratio: float | None = Field(default=None, gt=0.0, lt=1.0)
    max_temporal_eta2: float | None = Field(default=None, gt=0.0, lt=1.0)
    temporal_eta2_blocks: int = Field(default=8, ge=2)
    max_lag1_autocorr: float = Field(default=0.995, gt=0.0, lt=1.0)
    stationarity_blocks: int = Field(default=4, ge=2)
    min_ic_sign_consistency: float | None = Field(default=None, gt=0.0, le=1.0)
    winsorize_quantiles: tuple[float, float] | None = None
    exclude_patterns: list[str] = Field(default_factory=list)
    max_features: int = Field(default=30, ge=1)
    monotonic_tolerance: float = Field(default=0.05, ge=0.0)
    mi_floor: float = Field(default=0.0, ge=0.0)
    synergy_delta: float = Field(default=0.01, ge=0.0)
    regime_max_features: int = Field(default=20, ge=0)
    regime_mi_ir_min: float = Field(default=0.5, ge=0.0)
    regime_f3_top_k: int | None = Field(default=None, ge=0)
    # F4: 3-model GBDT importance mix (before collinearity/clustering/regime/JMI)
    gbdt_mix_models: list[str] = Field(
        default_factory=lambda: ["xgboost", "catboost", "lightgbm"]
    )
    gbdt_mix_top_k_per_model: int = Field(default=100, ge=1)
    gbdt_mix_strategy: Literal["union", "rrf", "vote"] = "union"
    gbdt_mix_min_votes: int = Field(default=2, ge=1)
    gbdt_mix_max_features: int | None = Field(default=None, ge=1)
    gbdt_mix_n_folds: int = Field(default=1, ge=1)
    gbdt_mix_n_estimators: int = Field(default=150, ge=10)
    gbdt_mix_max_depth: int = Field(default=5, ge=2, le=12)
    gbdt_mix_device: Literal["auto", "cpu", "cuda"] = "cpu"
    gbdt_mix_random_state: int = Field(default=42)
    # Dual-head GBDT feature selection (mode == "dual_gbdt")
    dual_regime_max_features: int = Field(default=25, ge=1)
    dual_direction_max_features: int = Field(default=25, ge=1)
    dual_direction_use_f3: bool = False
    dual_direction_max_temporal_eta2: float | None = Field(default=None, gt=0.0, lt=1.0)
    dual_regime_balance_power: float = Field(default=0.5, ge=0.0, le=1.0)
    dual_direction_tier_power: float = Field(default=1.0, ge=0.0, le=2.0)
    dual_direction_balance_prior: bool = True

    @field_validator("winsorize_quantiles")
    @classmethod
    def _validate_winsorize_quantiles(
        cls, v: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        if v is not None:
            lo, hi = v
            if not (0.0 < lo < hi < 1.0):
                raise ValueError(
                    f"features.winsorize_quantiles must satisfy 0 < low < high < 1, got {v}"
                )
        return v

    @field_validator("gbdt_mix_models")
    @classmethod
    def _validate_gbdt_mix_models(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("features.gbdt_mix_models cannot be empty")
        for m in v:
            if m not in _ALLOWED_MODELS:
                raise ValueError(
                    f"Unknown model {m!r} in features.gbdt_mix_models; allowed: {sorted(_ALLOWED_MODELS)}"
                )
        return v

    @model_validator(mode="after")
    def _validate_mode_requirements(self) -> Self:
        needs_ic = self.mode != "dual_gbdt" or self.dual_direction_use_f3
        if needs_ic:
            if not self.ic_horizons or self.target_horizon is None:
                raise ValueError(
                    f"features.ic_horizons and features.target_horizon are required for {self.mode}"
                )
            if self.target_horizon not in self.ic_horizons:
                raise ValueError("features.target_horizon must be a key of features.ic_horizons")
        elif self.target_horizon is not None and self.ic_horizons and self.target_horizon not in self.ic_horizons:
            raise ValueError("features.target_horizon must be a key of features.ic_horizons")
        if (
            self.mode in ("funnel_gbdt", "dual_gbdt")
            and self.gbdt_mix_strategy == "vote"
            and self.gbdt_mix_min_votes > len(self.gbdt_mix_models)
        ):
            raise ValueError(
                "features.gbdt_mix_min_votes cannot exceed len(features.gbdt_mix_models)"
            )
        return self


class ModelsConfig(_Strict):
    tournament_trials: int = Field(default=30, ge=1)
    tuning_trials: int = Field(default=50, ge=1)
    n_wf_folds: int = Field(default=5, ge=2)
    diversity_threshold: float = Field(default=0.88, gt=0.0, le=1.0)
    marginal_gain_metric: Literal["rank_ic", "ic_sharpe"] = "rank_ic"
    marginal_gain_threshold: float = Field(default=0.015, ge=0.0)
    wf_consistency_threshold: float = Field(default=0.60, gt=0.0, le=1.0)
    complexity_penalty: float = Field(default=0.25, ge=0.0)
    ic_window: int | None = Field(default=None, ge=20)
    random_state: int = Field(default=42)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    refit_on_train_cal: bool = False
    enabled_models: list[str] = Field(default_factory=lambda: ["lightgbm", "xgboost", "catboost"])
    multiclass_mode: Literal["flat", "factorized"] = "factorized"
    regime_balance_power: float = Field(default=0.5, ge=0.0, le=1.0)
    direction_tier_power: float = Field(default=1.0, ge=0.0, le=2.0)
    balance_direction_prior: bool = True
    tuning_objective: Literal["ic_sharpe", "dual_head"] = "ic_sharpe"
    regime_tuning_trials: int = Field(default=40, ge=1)
    regime_complexity_penalty: float = Field(default=0.02, ge=0.0)
    direction_logloss_weight: float = Field(default=0.25, ge=0.0)
    tournament_logloss_weight: float = Field(default=0.25, ge=0.0)
    turnover_penalty: float = Field(default=0.0, ge=0.0)
    symmetry_penalty: float = Field(default=0.0, ge=0.0)
    tail_inversion_penalty: float = Field(default=0.0, ge=0.0)

    @field_validator("enabled_models")
    @classmethod
    def _validate_enabled_models(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("enabled_models cannot be empty")
        for m in v:
            if m not in _ALLOWED_MODELS:
                raise ValueError(f"Unknown model '{m}', must be one of {_ALLOWED_MODELS}")
        return v


class EnsembleConfig(_Strict):
    min_weight: float = Field(default=0.05, ge=0.0, le=1.0)
    max_weight: float = Field(default=0.60, gt=0.0, le=1.0)
    n_bootstrap: int = Field(default=200, ge=10)
    bootstrap_sample_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    bootstrap_block_size: int = Field(default=20, ge=1)
    shrinkage_factor: float = Field(default=0.10, ge=0.0, le=1.0)
    hurdle_ratio: float = Field(default=0.05, ge=0.0)
    max_ece_threshold: float = Field(default=0.05, gt=0.0, le=1.0)
    min_temperature: float = Field(default=0.01, gt=0.0, le=1.0)
    ic_window: int | None = Field(default=None, ge=20)
    random_state: int = Field(default=42)
    tune_class_multipliers: bool = True
    max_accuracy_drop: float = Field(default=0.02, ge=0.0, le=0.20)

    @model_validator(mode="after")
    def _weights_consistency(self) -> Self:
        if self.min_weight >= self.max_weight:
            raise ValueError("ensemble.min_weight must be strictly less than ensemble.max_weight")
        return self


class PackagingConfig(_Strict):
    precision_tol: float = Field(default=1e-4, gt=0.0)
    drift_z_threshold: float = Field(default=3.0, gt=0.0)
    latency_budget_ms: float = Field(default=5.0, gt=0.0)
    std_floor: float = Field(default=1e-8, gt=0.0)
    latency_repeats: int = Field(default=200, ge=1)


class BacktestConfig(_Strict):
    price_col: str = "Close"
    open_col: str = "Open"
    execution_price: Literal["close", "next_open"] = "close"
    fee_bps: float = Field(default=4.0, ge=0.0)
    slippage_bps: float = Field(default=1.0, ge=0.0)
    top_pct: float = Field(default=0.20, gt=0.0, lt=0.5)
    exit_pct: float = Field(default=0.30, gt=0.0, lt=0.5)
    signal_ema_span: int = Field(default=1, ge=1)
    min_hold_bars: int = Field(default=0, ge=0)
    eod_flat_time: str | None = None
    rank_window: int = Field(default=2000, ge=20)
    ic_window: int = Field(default=500, ge=20)
    min_rank_ic: float = 0.035
    min_icir: float = 0.40
    min_net_sharpe: float = 1.20
    max_mdd: float = Field(default=0.18, gt=0.0)
    downside_quantile: float = Field(default=0.20, gt=0.0, lt=0.5)
    min_downside_ic: float = 0.0
    mc_enabled: bool = True
    mc_n_simulations: int = Field(default=2000, ge=50, le=50000)
    mc_block_size: int | None = Field(default=None, ge=1)
    mc_slippage_jitter_cv: float = Field(default=0.5, ge=0.0, le=5.0)
    mc_drop_trade_prob: float = Field(default=0.05, ge=0.0, lt=0.5)
    mc_delay_bar_prob: float = Field(default=0.05, ge=0.0, lt=0.5)
    mc_random_state: int = 42

    @field_validator("eod_flat_time")
    @classmethod
    def _validate_eod_flat_time(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if len(s) != 5 or s[2] != ":" or not (s[:2].isdigit() and s[3:].isdigit()):
            raise ValueError("backtest.eod_flat_time must be in 'HH:MM' format (e.g. '14:25')")
        hh, mm = int(s[:2]), int(s[3:])
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError("backtest.eod_flat_time must be a valid 24h time in 00:00..23:59")
        return s

    @model_validator(mode="after")
    def _exit_not_tighter_than_entry(self) -> Self:
        if self.exit_pct < self.top_pct:
            raise ValueError("backtest.exit_pct must be >= backtest.top_pct")
        return self


class RealWorldConfig(_Strict):
    enabled: bool = False
    cash: float = Field(default=1_000_000.0, gt=0.0)
    commission: float = Field(default=0.0005, ge=0.0)
    margin: float = Field(default=1.0, gt=0.0)
    size: str | int | float = "auto"
    trade_on_close: bool = False
    out_html: str | None = None
    out_trades_csv: str | None = None
    out_returns_curve: str | None = None
    ohlcv_open_col: str = "Open"
    ohlcv_high_col: str = "High"
    ohlcv_low_col: str = "Low"
    ohlcv_close_col: str = "Close"
    ohlcv_volume_col: str = "Volume"

    @field_validator("size")
    @classmethod
    def _validate_size(cls, v: str | int | float) -> str | int | float:
        if isinstance(v, bool):
            raise ValueError("realworld.size cannot be a boolean")
        if isinstance(v, str):
            s = v.strip()
            if s in ("auto", "start_cash", "_start_cash"):
                return v
            try:
                num = float(s)
            except ValueError as exc:
                raise ValueError(
                    "realworld.size must be 'auto', 'start_cash' ('_start_cash'), "
                    "a positive integer unit count (>= 1), or an equity fraction in (0, 1)"
                ) from exc
            if num <= 0 or (num >= 1.0 and not num.is_integer()):
                raise ValueError(
                    "numeric realworld.size must be an integer >= 1 or a fraction in (0, 1)"
                )
            return v
        num_val = float(v)
        if not math.isfinite(num_val) or num_val <= 0:
            raise ValueError("realworld.size must be > 0")
        if num_val >= 1.0 and not num_val.is_integer():
            raise ValueError(
                "realworld.size >= 1 must be a whole integer number of units/contracts"
            )
        return v


_ALLOWED_EXECUTION_POLICIES = {
    "risk_adjusted_ev",
    "cost_aware_deadzone",
    "neutral_cross",
    "continuous_vol_target",
}


class ExecutionConfig(_Strict):
    enabled: bool = True
    mode: Literal["select", "fixed"] = "select"
    module: Literal["meta_label", "boosted_tree_kelly", "nsga2"] = "meta_label"
    candidates: list[str] = Field(
        default_factory=lambda: [
            "risk_adjusted_ev",
            "cost_aware_deadzone",
            "neutral_cross",
            "continuous_vol_target",
        ]
    )
    edge_horizon: int = Field(default=21, ge=1)
    execution_price: Literal["close", "next_open"] = "next_open"
    cost_multiplier_grid: list[float] = Field(default_factory=lambda: [1.5, 2.5, 3.5])
    exit_multiplier_grid: list[float] = Field(default_factory=lambda: [0.0])
    deadzone_bps_grid: list[float] = Field(default_factory=lambda: [0.0])
    rebalance_delta_grid: list[float] = Field(default_factory=lambda: [0.20, 0.35, 0.50])
    enter_pct_grid: list[float] = Field(default_factory=lambda: [0.10, 0.15, 0.20])
    exit_pct_grid: list[float] = Field(default_factory=lambda: [0.30, 0.40, 0.50, 0.55])
    ev_z_enter_grid: list[float] = Field(default_factory=lambda: [0.03, 0.06, 0.10, 0.15])
    ev_z_exit_grid: list[float] = Field(default_factory=lambda: [0.0, 0.02, 0.05])
    session_bar_minutes: int = Field(default=5, ge=1)
    session_scaling: bool = True
    rank_window: int = Field(default=500, ge=20)
    vol_target_annual: float | None = Field(default=0.15, gt=0.0)
    vol_lookback: int = Field(default=42, ge=5)
    vol_lock_on_entry: bool = False
    min_confidence: float = Field(default=0.0, ge=0.0, lt=1.0)
    min_trades_per_segment: int = Field(default=20, ge=1)
    min_trades_per_day: float | None = Field(default=None, gt=0.0)
    vol_adaptive_trade_floor: bool = False
    trade_density_penalty_weight: float = Field(default=2.0, ge=0.0)
    min_side_trade_ratio: float = Field(default=0.0, ge=0.0, le=0.5)
    side_parity_penalty: float = Field(default=0.0, ge=0.0)
    max_sharpe_drag: float | None = Field(default=None, gt=0.0)
    edge_center_window: int = Field(default=0, ge=0)
    edge_center_method: Literal["mean", "median"] = "mean"
    edge_center_min_warmup: int = Field(default=0, ge=0)
    causal_warmup: bool = False
    max_mdd_penalty_threshold: float = Field(default=0.18, gt=0.0)
    mdd_penalty_weight: float = Field(default=5.0, ge=0.0)
    complexity_penalty: float = Field(default=0.05, ge=0.0)
    hurdle_ratio: float = Field(default=0.05, ge=0.0)
    selection_metric: Literal["daily_lcb", "daily_sharpe", "bar_sharpe"] = "daily_lcb"
    selection_lcb_z: float = Field(default=0.5, ge=0.0)
    auto_scale_grid: bool = False
    auto_debias: bool = False
    pipeline_preset: Literal["standard", "pure_proba"] = "standard"
    edge_cal_center: bool = False
    meta_label_enabled: bool = False
    meta_label_mode: Literal["entry_gate", "scale"] = "entry_gate"
    meta_label_target: Literal["bar_horizon", "trade_event"] = "trade_event"
    meta_label_l2_alpha: float = Field(default=1.0, gt=0.0)
    meta_label_threshold_grid: list[float] = Field(default_factory=lambda: [0.0, 0.45, 0.50, 0.55])
    meta_label_prune_quantiles: list[float] | None = Field(default=None)
    meta_label_scale_full_prob: float = Field(default=0.65, gt=0.0, le=1.0)
    meta_label_min_edge_cost_mult: float = Field(default=1.0, ge=0.0)
    meta_label_use_exhaustion_features: bool = False
    meta_label_min_oos_auc: float = Field(default=0.0, ge=0.0, le=1.0)
    # Module 2: BoostedTreeKellyStage (when module == "boosted_tree_kelly")
    tree_kelly_n_trees: int = Field(default=20, ge=1, le=100)
    tree_kelly_max_depth: int = Field(default=2, ge=1, le=3)
    tree_kelly_learning_rate: float = Field(default=0.08, gt=0.0, le=1.0)
    tree_kelly_l2_lambda: float = Field(default=2.0, gt=0.0)
    tree_kelly_min_child_samples: int = Field(default=15, ge=2)
    tree_kelly_fraction: float = Field(default=0.5, ge=0.0, le=2.0)
    tree_kelly_min_size: float = Field(default=0.25, gt=0.0, le=1.0)
    # Module 3: NSGA2PolicyOptimizer (when module == "nsga2")
    evo_population_size: int = Field(default=32, ge=8, le=200)
    evo_generations: int = Field(default=15, ge=1, le=100)
    evo_crossover_prob: float = Field(default=0.85, ge=0.0, le=1.0)
    evo_mutation_prob: float = Field(default=0.20, ge=0.0, le=1.0)
    evo_seed: int = Field(default=42, ge=0)
    evo_pareto_val_limit: int = Field(default=12, ge=1, le=64)
    evo_winrate_weight: float = Field(default=0.25, ge=0.0, le=5.0)
    evo_return_weight: float = Field(default=0.15, ge=0.0, le=5.0)

    @field_validator("candidates")
    @classmethod
    def _validate_candidates(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("execution.candidates cannot be empty")
        for name in v:
            if name not in _ALLOWED_EXECUTION_POLICIES:
                raise ValueError(
                    f"Unknown execution policy '{name}', must be one of {_ALLOWED_EXECUTION_POLICIES}"
                )
        return v

    @field_validator("cost_multiplier_grid", "ev_z_enter_grid")
    @classmethod
    def _validate_positive_grid(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("grid must not be empty")
        if any(not math.isfinite(x) or x <= 0.0 for x in v):
            raise ValueError("grid values must be finite and > 0")
        return v

    @field_validator("ev_z_exit_grid", "deadzone_bps_grid")
    @classmethod
    def _validate_nonneg_grid(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("grid must not be empty")
        if any(not math.isfinite(x) or x < 0.0 for x in v):
            raise ValueError("grid values must be finite and >= 0")
        return v

    @field_validator("exit_multiplier_grid")
    @classmethod
    def _validate_exit_multiplier_grid(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("exit_multiplier_grid must not be empty")
        if any(not math.isfinite(x) or x < -20.0 or x > 20.0 for x in v):
            raise ValueError("exit_multiplier_grid values must be finite and in [-20, 20]")
        return v

    @field_validator("rebalance_delta_grid")
    @classmethod
    def _validate_rebalance_grid(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("rebalance_delta_grid must not be empty")
        if any(not math.isfinite(x) or x < 0.0 or x > 2.0 for x in v):
            raise ValueError("rebalance_delta_grid values must be in [0, 2]")
        return v

    @field_validator("enter_pct_grid")
    @classmethod
    def _validate_enter_pct_grid(cls, v: list[float]) -> list[float]:
        if not v or any(not (0.0 < x < 0.5) for x in v):
            raise ValueError("enter_pct_grid values must be in (0, 0.5)")
        return v

    @field_validator("exit_pct_grid")
    @classmethod
    def _validate_exit_pct_grid(cls, v: list[float]) -> list[float]:
        if not v or any(not (0.0 < x <= 0.85) for x in v):
            raise ValueError("exit_pct_grid values must be in (0, 0.85]")
        return v

    @field_validator("meta_label_threshold_grid")
    @classmethod
    def _validate_meta_label_threshold_grid(cls, v: list[float]) -> list[float]:
        if not v or any(not math.isfinite(x) or x < 0.0 or x >= 1.0 for x in v):
            raise ValueError("meta_label_threshold_grid values must be finite and in [0, 1)")
        return v

    @field_validator("meta_label_prune_quantiles")
    @classmethod
    def _validate_meta_label_prune_quantiles(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if not v or any(not math.isfinite(x) or x < 0.0 or x >= 1.0 for x in v):
            raise ValueError("meta_label_prune_quantiles values must be finite and in [0, 1)")
        return v


class PipelineConfig(_Strict):
    data: DataConfig
    labels: LabelsConfig = LabelsConfig()
    split: SplitConfig
    features: FeaturesConfig | None = None
    models: ModelsConfig | None = None
    ensemble: EnsembleConfig | None = None
    packaging: PackagingConfig | None = None
    execution: ExecutionConfig | None = None
    backtest: BacktestConfig | None = None
    realworld: RealWorldConfig | None = None

    @model_validator(mode="after")
    def _labels_consistency(self) -> Self:
        has_path = self.data.labels_path is not None
        has_selected = self.labels.selected is not None
        if has_path and not has_selected:
            raise ValueError("labels.selected is required when data.labels_path is set")
        if has_selected and not has_path:
            raise ValueError("labels.selected given but data.labels_path is not set")
        return self


def load_config(path: str | Path) -> PipelineConfig:
    with Path(path).open("rb") as fh:
        raw = tomllib.load(fh)
    return PipelineConfig.model_validate(raw)
