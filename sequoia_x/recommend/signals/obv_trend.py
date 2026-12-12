"""OBV趋势：能量潮指标MA20上升 + 价格站上MA20。

OBV反映资金流向，上升趋势确认价格动量有量的支撑。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class OBVTrend(BaseSignal):
    name = "obv_trend"
    weight = 0.8
    min_bars = 40
    description = "OBV的MA20连续上升 + 价格站上MA20"

    def compute(self, ctx: SignalContext) -> pd.Series:
        close = ctx.close
        volume = ctx.volume

        # OBV: 涨日加量，跌日减量
        direction = np.sign(close.diff())
        obv = (direction * volume).cumsum()
        obv_ma20 = obv.rolling(20).mean()

        # MA20连续3日上升
        rising = (
            (obv_ma20.iloc[-1] > obv_ma20.iloc[-2])
            & (obv_ma20.iloc[-2] > obv_ma20.iloc[-3])
        )
        price_above_ma20 = close.iloc[-1] > ctx.ma20.iloc[-1]

        return rising & price_above_ma20 & obv_ma20.iloc[-1].notna()
