"""仓位与价位：把打分结果翻译成可执行的买入区间、止损、目标、权重。

原则：
- 权重来自"风险预算法"：单笔亏损固定为净值的 ``risk_per_trade``，
  止损越宽、仓位越小，而不是拍一个固定比例；
- 止损距离用 ATR14 推导，并夹在 4%–8%，避免极端值；
- 买入区间是"次日可成交区间"，高开超过上沿即放弃。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

# 策略 → 持有期（交易日）
HORIZON_BY_STRATEGY = {
    "limit_up_shakeout": 5,
    "ma_volume": 10,
    "high_tight_flag": 10,
    "uptrend_limit_down": 10,
    "turtle": 20,
    "rps": 20,
}
DEFAULT_HORIZON = 10

MIN_STOP_PCT = 0.04
MAX_STOP_PCT = 0.15
ENTRY_LOW_FACTOR = 0.985
ENTRY_HIGH_FACTOR = 1.02


@dataclass
class Order:
    symbol: str
    name: str
    industry: str
    score: float
    strategies: list[str]
    ref_close: float
    entry_low: float
    entry_high: float
    stop: float
    target1: float
    target2: float
    weight: float
    horizon_days: int
    rating: str = "buy"
    reason: str = field(default="")

    def to_dict(self) -> dict:
        return asdict(self)


def stop_distance_pct(atr14: float, close: float, max_stop: float = MAX_STOP_PCT) -> float:
    """ATR 止损比例，夹在 [4%, 8%]。"""
    if not close or close <= 0 or pd.isna(atr14):
        return MAX_STOP_PCT
    raw = 2.0 * float(atr14) / float(close)
    return float(min(max(raw, MIN_STOP_PCT), max_stop))


def horizon_for(strategies: list[str]) -> int:
    return max((HORIZON_BY_STRATEGY.get(s, DEFAULT_HORIZON) for s in strategies), default=DEFAULT_HORIZON)


def risk_weight(stop_pct: float, risk_per_trade: float, max_single: float) -> float:
    """单笔风险预算 / 止损距离，封顶单票上限。"""
    if stop_pct <= 0:
        return 0.0
    return float(min(risk_per_trade / stop_pct, max_single))


MIN_WEIGHT = 0.05   # 低于 5% 的仓位没有执行意义（成本占比过高）


def build_orders(
    picks: pd.DataFrame,
    risk_per_trade: float = 0.005,
    max_single: float = 0.15,
    max_exposure: float = 0.8,
    min_weight: float = MIN_WEIGHT,
    min_profit_ratio: float = 0.0,
    cost_pct: float = 0.0,
) -> list[Order]:
    """按风险预算生成订单，并把总权重归一到 ``max_exposure`` 之内。

    仓位不足 ``min_weight`` 的候选直接丢弃：可用仓位很小时宁可少买几只，
    也不要摊成 1% 的碎单——那样交易成本会吃掉全部收益。

    ``min_profit_ratio`` × ``cost_pct`` 是成本闸门：2R 预期收益覆盖不了
    往返成本的若干倍时，这笔交易不值得做。
    """
    orders: list[Order] = []
    for symbol, row in picks.iterrows():
        close = float(row["close"])
        if close <= 0 or pd.isna(close):
            continue
        stop_pct = stop_distance_pct(row.get("atr14"), close)
        stop = round(close * (1 - stop_pct), 2)
        weight = risk_weight(stop_pct, risk_per_trade, max_single)
        risk = close - stop
        target_gain = (close + 2 * risk) / close - 1      # 2R 的预期收益
        if min_profit_ratio > 0 and cost_pct > 0:
            # 成本闸门：预期收益太薄的交易不做
            if target_gain < min_profit_ratio * cost_pct:
                continue
        orders.append(
            Order(
                symbol=symbol,
                name=str(row.get("name") or ""),
                industry=str(row.get("industry") or "未知"),
                score=round(float(row.get("score", 0.0)), 2),
                strategies=list(row.get("strategies") or []),
                ref_close=round(close, 2),
                entry_low=round(close * ENTRY_LOW_FACTOR, 2),
                entry_high=round(close * ENTRY_HIGH_FACTOR, 2),
                stop=stop,
                target1=round(close + 2 * risk, 2),
                target2=round(close + 3 * risk, 2),
                weight=round(weight, 4),
                horizon_days=horizon_for(list(row.get("strategies") or [])),
                reason=",".join(f"{s}({row.get('score', 0):.1f})" for s in (row.get("strategies") or [])),
            )
        )

    if not orders:
        return orders

    total = sum(o.weight for o in orders)
    if total > max_exposure and total > 0:
        scale = max_exposure / total
        for o in orders:
            o.weight = round(o.weight * scale, 4)

    # 归一后不足最小仓位的订单剔除，避免碎单
    orders = [o for o in orders if o.weight >= min_weight]
    total = sum(o.weight for o in orders)
    if total > max_exposure and total > 0:
        scale = max_exposure / total
        for o in orders:
            o.weight = round(o.weight * scale, 4)
    return orders
