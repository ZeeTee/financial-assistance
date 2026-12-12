"""60日突破：越过前60日最高 + 放量 + 站上MA60。"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class Breakout60(BaseSignal):
    name = "breakout_60"
    weight = 1.0
    min_bars = 61
    description = "突破前60日最高价 + 量>1.5倍均量 + 站上MA60"

    def compute(self, ctx: SignalContext) -> pd.Series:
        last = ctx.last
        return (
            (last["close"] > ctx.high60_prev)
            & (last["volume"] > ctx.vol_ma20.iloc[-1] * 1.5)
            & (last["close"] > ctx.ma60.iloc[-1])
            & (last["turnover"] >= 1e8)
        )
