"""均值回归：价格偏离MA20超过2倍标准差 + RSI<25。

极端超卖后的反弹候选，需配合止损防止趋势性下跌。
"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class MeanReversion(BaseSignal):
    name = "mean_revert"
    weight = 0.7
    min_bars = 25
    description = "价格<MA20-2σ + RSI<25，极端超卖反弹候选"

    def compute(self, ctx: SignalContext) -> pd.Series:
        close = ctx.close
        ma20_full = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        lower_band = ma20_full - 2 * std20

        # RSI(14)
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss.replace(0, float("nan"))
        rsi = 100 - 100 / (1 + rs)

        last_close = close.iloc[-1]
        last_lower = lower_band.iloc[-1]
        last_rsi = rsi.iloc[-1]

        below_band = last_close < last_lower
        rsi_extreme = last_rsi < 25

        return below_band & rsi_extreme & last_close.notna()
