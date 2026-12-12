"""RSI超卖反弹：RSI(14)从<30回升到≥30。

超卖区域的均值回归信号，配合趋势过滤避免接飞刀。
"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class RSIOversoldBounce(BaseSignal):
    name = "rsi_bounce"
    weight = 0.8
    min_bars = 20
    description = "RSI(14)从<30回升至≥30 + 站上MA20(趋势过滤)"

    def compute(self, ctx: SignalContext) -> pd.Series:
        close = ctx.close
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss.replace(0, float("nan"))
        rsi = 100 - 100 / (1 + rs)

        prev_rsi = rsi.iloc[-2]
        curr_rsi = rsi.iloc[-1]
        last_close = close.iloc[-1]
        ma20 = ctx.ma20.iloc[-1]

        # RSI从超卖区回升 + 站上MA20避免纯下跌趋势中接飞刀
        bounce = (prev_rsi < 30) & (curr_rsi >= 30)
        trend_ok = last_close > ma20

        return bounce & trend_ok & curr_rsi.notna()
