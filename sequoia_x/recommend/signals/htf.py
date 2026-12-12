"""高位旗形整理：40日振幅大后10日收敛 + 缩量。"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class HighTightFlag(BaseSignal):
    name = "htf"
    weight = 0.9
    min_bars = 41
    description = "40日振幅>60%后10日收敛<15% + 缩量至均量60%以下"

    def compute(self, ctx: SignalContext) -> pd.Series:
        last = ctx.last
        vol_ma20_prev = ctx.prev_vol_ma20
        return (
            (ctx.tail40h / ctx.tail40l > 1.6)
            & (ctx.tail10h / ctx.tail10l < 1.15)
            & (ctx.tail10l >= ctx.tail40h * 0.8)
            & (last["volume"] < vol_ma20_prev * 0.6)
        )
