"""行业动量：强行业(前20%) + 行业内前30% + 站上MA20 + 有流动性。"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class IndustryMomentum(BaseSignal):
    name = "industry_momentum"
    weight = 1.1
    min_bars = 21
    description = "行业20日收益前20% + 行业内排名前30% + 站上MA20"

    def compute(self, ctx: SignalContext) -> pd.Series:
        last = ctx.last
        return (
            (ctx.ind_rank >= 80)
            & (ctx.within_rank >= 70)
            & (last["close"] > ctx.ma20.iloc[-1])
            & (last["turnover"] >= 5e7)
        )
