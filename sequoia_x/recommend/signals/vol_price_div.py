"""量价背离：价格创新低但成交量递减，看涨反转信号。

底部放量是恐慌出清，缩量新低说明卖压衰竭。
"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class VolPriceDivergence(BaseSignal):
    name = "vol_price_div"
    weight = 0.8
    min_bars = 20
    description = "价格创20日新低 + 成交量低于前次低点的量(卖压衰竭)"

    def compute(self, ctx: SignalContext) -> pd.Series:
        close = ctx.close
        volume = ctx.volume

        low20 = close.rolling(20).min()
        vol_at_low = volume.rolling(20).min()

        last_close = close.iloc[-1]
        last_vol = volume.iloc[-1]
        prev_low = low20.iloc[-2] if len(close) >= 2 else pd.Series(float("nan"), index=close.columns)
        prev_vol_min = vol_at_low.iloc[-2] if len(volume) >= 2 else pd.Series(float("nan"), index=volume.columns)

        # 今日创20日新低 + 量比前次低点还小
        new_low = last_close <= low20.iloc[-1]
        vol_shrink = last_vol < prev_vol_min * 0.8

        return new_low & vol_shrink & last_close.notna() & prev_vol_min.notna()
