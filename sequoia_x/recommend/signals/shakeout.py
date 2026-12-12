"""涨停洗盘：昨日涨停 + 今日阴线放量 + 不破昨收。"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class LimitUpShakeout(BaseSignal):
    name = "shakeout"
    weight = 0.8
    min_bars = 3
    description = "昨日涨停 + 今日收阴放量(>2倍) + 最低价不破昨收"

    def compute(self, ctx: SignalContext) -> pd.Series:
        last = ctx.last
        return (
            ctx.limit_up_prev
            & (last["close"] < last["open"])
            & (last["volume"] > ctx.prev_volume * 2.0)
            & (last["low"] >= ctx.prev_close)
        )
