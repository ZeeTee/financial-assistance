"""上升趋势跌停错杀：MA20>MA60 + 今日跌停 + 放量。"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class UptrendLimitDown(BaseSignal):
    name = "uptrend_ld"
    weight = 0.7
    min_bars = 62
    description = "上升趋势(MA20>MA60)中放量跌停，可能是错杀机会"

    def compute(self, ctx: SignalContext) -> pd.Series:
        last = ctx.last
        return (
            (ctx.prev_ma20 > ctx.prev_ma60)
            & ctx.limit_down_today
            & (last["volume"] > ctx.vol_ma20.iloc[-1] * 2.0)
        )
