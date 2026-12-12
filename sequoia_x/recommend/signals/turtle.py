"""海龟突破：收盘价突破前20日最高 + 成交额>1亿 + 阳线 + 真涨。"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class TurtleBreakout(BaseSignal):
    name = "turtle"
    weight = 1.0
    min_bars = 21
    description = "收盘价突破前20日最高 + 成交额>1亿 + 阳线 + 真涨"

    def compute(self, ctx: SignalContext) -> pd.Series:
        last = ctx.last
        return (
            (last["close"] > ctx.high20_prev)
            & (last["turnover"] > 1e8)
            & (last["close"] > last["open"])
            & (last["close"] > ctx.prev_close)
        )
