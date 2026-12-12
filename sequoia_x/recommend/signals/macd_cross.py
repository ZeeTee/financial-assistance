"""MACD金叉：DIF上穿DEA + MACD柱由负转正。

经典趋势跟踪信号，适合捕捉中期趋势启动点。
参数：快线12、慢线26、信号线9（标准参数）。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class MACDGoldenCross(BaseSignal):
    name = "macd_cross"
    weight = 0.9
    min_bars = 35
    description = "MACD金叉(DIF上穿DEA) + 柱状图由负转正"

    def compute(self, ctx: SignalContext) -> pd.Series:
        close = ctx.close
        # EMA12 / EMA26
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        dif = ema12 - ema26
        dea = dif.ewm(span=9, adjust=False).mean()
        macd_bar = (dif - dea) * 2

        prev_dif = dif.iloc[-2]
        prev_dea = dea.iloc[-2]
        curr_dif = dif.iloc[-1]
        curr_dea = dea.iloc[-1]
        prev_bar = macd_bar.iloc[-2]
        curr_bar = macd_bar.iloc[-1]

        # 金叉：前一日 DIF<=DEA，今日 DIF>DEA；且柱由负转正或放大
        cross = (prev_dif <= prev_dea) & (curr_dif > curr_dea)
        bar_turn = (prev_bar <= 0) | (curr_bar > prev_bar)

        return cross & bar_turn
