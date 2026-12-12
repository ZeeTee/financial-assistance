"""均线放量金叉：MA5上穿MA20 + 量>1.5倍均量。"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class MAVolumeCross(BaseSignal):
    name = "ma_volume"
    weight = 1.0
    min_bars = 22
    description = "MA5上穿MA20 + 成交量>1.5倍20日均量"

    def compute(self, ctx: SignalContext) -> pd.Series:
        last = ctx.last
        return (
            (ctx.prev_ma5 < ctx.prev_ma20)
            & (ctx.ma5.iloc[-1] > ctx.ma20.iloc[-1])
            & (last["volume"] > ctx.vol_ma20.iloc[-1] * 1.5)
        )
