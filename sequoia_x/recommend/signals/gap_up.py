"""跳空高开延续：向上跳空>2% + 收盘填补缺口>50% + 放量。

强势缺口不补反涨，说明买方力量强劲。
"""
from __future__ import annotations
import pandas as pd
from sequoia_x.recommend.signal_base import BaseSignal, SignalContext


class GapUpContinuation(BaseSignal):
    name = "gap_up"
    weight = 0.8
    min_bars = 5
    description = "向上跳空>2% + 收盘填补>50%缺口 + 量>1.5倍均量"

    def compute(self, ctx: SignalContext) -> pd.Series:
        last = ctx.last
        prev_close = ctx.prev_close

        gap_pct = (last["open"] / prev_close - 1)
        gap_size = last["open"] - prev_close
        fill_ratio = (last["close"] - last["open"]) / gap_size.replace(0, float("nan"))
        vol_ratio = last["volume"] / ctx.vol_ma20.iloc[-1]

        # 跳空>2% + 收盘高于开盘(正向填补) + 放量
        big_gap = gap_pct > 0.02
        filled = fill_ratio > 0.5
        vol_ok = vol_ratio > 1.5

        return big_gap & filled & vol_ok & prev_close.notna()
