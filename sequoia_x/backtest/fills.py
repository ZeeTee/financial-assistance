"""成交模型：限价买入 + 止损/目标卖出，规则写死以可复现。

所有判定只看"当日 OHLC + 昨收"，不引用任何未来信息：

买入（信号日 t 生成，t+1 生效，价格上限 ``entry_high``）：
- 停牌（无 bar / 成交量为 0）→ 放弃
- 开盘即涨停 → 买不到，放弃
- 开盘价 > ``entry_high`` → 高开超区间，放弃（对应计划里的 cancel_if）
- 否则以开盘价成交（开盘已在区间内，拿到更好的价格）
- 成交量约束：单笔 ≤ 当日成交量的 1%

卖出（每个交易日判定，止损优先）：
- 开盘 ≤ 止损 → 以开盘价卖出（跳空破位）
- 盘中最低 ≤ 止损 → 以止损价卖出
- 开盘 ≥ 目标 → 以开盘价卖出（跳空高开）
- 盘中最高 ≥ 目标 → 以目标价卖出
- 同日同时触及止损与目标 → 按止损成交（日线无法判断先后，取保守假设）
- 一字跌停 → 卖不出去，顺延
"""

from __future__ import annotations

from dataclasses import dataclass

from sequoia_x.core import boards


@dataclass
class Bar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    prev_close: float


@dataclass
class BuyFill:
    symbol: str
    date: str
    price: float
    qty: float
    cost: float
    reason: str = "open_in_zone"


@dataclass
class SellFill:
    symbol: str
    date: str
    price: float
    qty: float
    cost: float
    reason: str


def _one_word_down(bar: Bar, limit_pct: float) -> bool:
    limit_down = round(bar.prev_close * (1 - limit_pct), 2)
    return bar.high == bar.low and bar.open <= limit_down + 1e-9


def _one_word_up(bar: Bar, limit_pct: float) -> bool:
    limit_up = round(bar.prev_close * (1 + limit_pct), 2)
    return bar.open >= limit_up - 1e-9


def buy_fill(
    order: dict,
    bar: Bar | None,
    equity: float,
    cash: float,
    limit_pct: float,
    name: str | None,
    commission: float,
    slippage: float,
    participation: float = 0.01,
    min_commission: float = 0.0,
) -> BuyFill | None:
    """尝试在 ``bar`` 这一天为一条买入订单成交。"""
    if bar is None or bar.volume <= 0 or not bar.open:
        return None
    if _one_word_up(bar, limit_pct):
        return None
    if bar.open > order["entry_high"] + 1e-9:
        return None

    price = float(bar.open)
    target_amount = min(float(order["weight"]) * equity, cash)
    if target_amount <= 0 or price <= 0:
        return None
    qty = target_amount / price
    qty = min(qty, participation * bar.volume)
    if qty <= 0:
        return None

    amount = qty * price
    cost = max(amount * commission, min_commission) + amount * slippage
    return BuyFill(symbol=order["symbol"], date=bar.date, price=price, qty=qty, cost=cost)


def sell_fill(
    position: dict,
    bar: Bar | None,
    limit_pct: float,
    commission: float,
    slippage: float,
    stamp_tax: float,
    min_commission: float = 0.0,
) -> SellFill | None:
    """按止损 / 目标 / 到期判定是否卖出。"""
    if bar is None or bar.volume <= 0:
        return None
    stop = float(position["stop"])
    target = float(position["target1"])
    qty = float(position["qty"])

    price: float | None = None
    reason = ""

    # 1) 跳空低开破止损
    if bar.open <= stop:
        if _one_word_down(bar, limit_pct):
            return None
        price, reason = bar.open, "stop_gap"
    # 2) 盘中破止损
    elif bar.low <= stop:
        price, reason = stop, "stop"
    # 3) 跳空高开过目标
    elif bar.open >= target:
        price, reason = bar.open, "target_gap"
    # 4) 盘中触及目标
    elif bar.high >= target:
        price, reason = target, "target"

    if price is None:
        return None

    amount = price * qty
    cost = max(amount * commission, min_commission) + amount * (slippage + stamp_tax)
    return SellFill(
        symbol=position["symbol"], date=bar.date, price=float(price),
        qty=qty, cost=cost, reason=reason,
    )


def limit_pct_of(symbol: str, name: str | None) -> float:
    return boards.limit_pct(symbol, name)
