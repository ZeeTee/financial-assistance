"""布林带缩口突破：带宽创20日新低 + 收盘突破上轨。

波动率收缩后的方向选择，常预示大幅行情启动。
"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class BollSqueezeBreakout(BaseSignal):
    name = "boll_squeeze"
    weight = 0.9
    min_bars = 40
    description = "布林带宽度创20日新低 + 收盘价突破上轨"

    def compute(self, ctx: SignalContext) -> pd.Series:
        close = ctx.close
        ma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        upper = ma20 + 2 * std20
        lower = ma20 - 2 * std20
        bandwidth = (upper - lower) / ma20.replace(0, float("nan"))

        bw_min20 = bandwidth.rolling(20).min()
        last_bw = bandwidth.iloc[-1]
        last_upper = upper.iloc[-1]
        last_close = close.iloc[-1]

        # 带宽处于20日最低附近(≤最低×1.1) + 收盘突破上轨
        squeeze = last_bw <= bw_min20.iloc[-1] * 1.1
        breakout = last_close > last_upper

        return squeeze & breakout
