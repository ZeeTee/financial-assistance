"""KDJ金叉：K线上穿D线且在超卖区(<30)。

短线反转信号，在低位更可靠。
"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class KDJGoldenCross(BaseSignal):
    name = "kdj_cross"
    weight = 0.7
    min_bars = 20
    description = "KDJ金叉(K上穿D) + J值<30(超卖区)"

    def compute(self, ctx: SignalContext) -> pd.Series:
        high = ctx.high
        low = ctx.low
        close = ctx.close

        low9 = low.rolling(9).min()
        high9 = high.rolling(9).max()
        rsv = (close - low9) / (high9 - low9).replace(0, float("nan")) * 100

        # K = SMA(RSV, 3), D = SMA(K, 3) — 用 EWM 近似
        k = rsv.ewm(com=2, adjust=False).mean()
        d = k.ewm(com=2, adjust=False).mean()
        j = 3 * k - 2 * d

        prev_k = k.iloc[-2]
        prev_d = d.iloc[-2]
        curr_k = k.iloc[-1]
        curr_d = d.iloc[-1]
        curr_j = j.iloc[-1]

        cross = (prev_k <= prev_d) & (curr_k > curr_d)
        oversold = curr_j < 30

        return cross & oversold & curr_k.notna()
