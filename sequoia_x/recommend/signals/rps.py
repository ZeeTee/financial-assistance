"""RPS强势：120日涨幅分位≥90 + 距120日高<10%。"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class RPSStrong(BaseSignal):
    name = "rps"
    weight = 1.2
    min_bars = 121
    description = "120日涨幅全市场分位≥90 且距120日高点<10%"

    def compute(self, ctx: SignalContext) -> pd.Series:
        last = ctx.last
        return (ctx.rps >= 90) & (last["close"] >= ctx.roll_high120 * 0.9)
