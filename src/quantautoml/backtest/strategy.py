"""Thin tempusonebt adapter: replays pre-computed positions (Tier 2)."""

from __future__ import annotations

try:
    from tempusonebt import Strategy
except ImportError as e:
    raise ImportError(
        'tempusonebt package required: uv add --dev "tempusonebt @ git+https://github.com/tempusoneps/tempusonebt.git"'
    ) from e


class BacktestingPyStrategy(Strategy):  # type: ignore[misc]
    """Issues Market orders following the pre-computed ``_position`` column.

    The order is placed at bar t and filled at Open[t+1] (``trade_on_close=False``).
    Positions are computed once in Tier 1 (HysteresisBuffer); nothing is re-derived here.

    Supported ``size_mode`` values:
    - ``"auto"`` (default): full compounded equity (``tempusonebt`` default).
    - ``"start_cash"`` or ``"_start_cash"``: fixed notional budget equal to ``initial_cash``
      (capped by currently available equity so orders are never rejected on drawdowns).
    - ``int >= 1`` (or numeric string ``"1"``, ``"5"``): fixed number of contracts/units.
    - ``float in (0, 1)`` (or numeric string ``"0.5"``): fraction of current equity.
    """

    size_mode: str | int | float = "auto"
    initial_cash: float = 1_000_000.0
    commission_rate: float = 0.0
    margin_rate: float = 1.0

    def init(self) -> None:
        self._pos = self.I(lambda x: x, self.data["_position"], name="position")

    def _can_afford_one_unit(self, frac_size: float) -> bool:
        price = float(self.data.Close[-1])
        margin_per_unit = price * (float(self.margin_rate) + float(self.commission_rate))
        if margin_per_unit <= 0.0:
            return False
        return int((float(self.equity) * frac_size) // margin_per_unit) >= 1

    def _order_kwargs(self, weight_scale: float = 1.0) -> dict[str, int | float] | None:
        scale = min(1.0, max(1e-6, abs(float(weight_scale))))
        mode = self.size_mode
        if isinstance(mode, str):
            s = mode.strip()
            if s == "auto":
                if scale >= 0.999999:
                    return {} if self._can_afford_one_unit(1.0) else None
                return {"size": scale} if self._can_afford_one_unit(scale) else None
            if s in ("start_cash", "_start_cash"):
                price = float(self.data.Close[-1])
                budget = (
                    min(float(self.initial_cash), float(self.equity))
                    * scale
                    * (1.0 - float(self.commission_rate))
                )
                units = max(1, int(budget // price)) if price > 0 else 1
                return {"size": units}
            num = float(s)
            if num >= 1.0:
                return {"size": max(1, int(round(num * scale)))}
            frac = num * scale
            return {"size": frac} if self._can_afford_one_unit(frac) else None
        num_val = float(mode)
        if num_val >= 1.0:
            return {"size": max(1, int(round(num_val * scale)))}
        frac = num_val * scale
        return {"size": frac} if self._can_afford_one_unit(frac) else None

    def next(self) -> None:
        raw_target = float(self._pos[-1])
        target_dir = 1 if raw_target > 1e-9 else (-1 if raw_target < -1e-9 else 0)
        current_dir = 1 if self.position.is_long else (-1 if self.position.is_short else 0)
        if target_dir == current_dir:
            return
        if self.position:
            self.position.close()
        if target_dir == 0:
            return
        kwargs = self._order_kwargs(weight_scale=abs(raw_target))
        if kwargs is None:
            return
        if target_dir == 1:
            self.buy(**kwargs)
        elif target_dir == -1:
            self.sell(**kwargs)
