"""内置研究策略：参数真正参与计算，用于验证参数实验链路。

注意：这些策略**不进生产**（不注册到 SIGNAL_REGISTRY），只在实验时由
``SignalEngine.extra_strategies`` 注入，因此不影响每日推荐。
"""

from __future__ import annotations

import pandas as pd

from .core import BaseStrategy, StrategySignal


class BreakoutQualityStrategy(BaseStrategy):
    """突破质量：突破 N 日高点 + 放量 + RPS 达标 + 波动不过热。"""

    strategy_id = "breakout_quality"
    strategy_name = "突破质量策略"
    version = "1.0.0"
    category = "technical"
    description = "收盘突破 N 日高点、放量、RPS 达标且 ATR 波动可控"
    min_bars = 40
    param_schema = {
        "breakout_period": {"type": "int", "min": 5, "max": 120, "default": 20},
        "volume_ratio": {"type": "float", "min": 0.5, "max": 10.0, "default": 1.5},
        "min_rps": {"type": "float", "min": 0, "max": 100, "default": 85},
        "max_atr_pct": {"type": "float", "min": 0.005, "max": 0.5, "default": 0.08},
    }

    def _params(self, params: dict) -> dict:
        p = {**self.get_default_params(), **(params or {})}
        self.validate_params(p)
        return p

    def compute_hits(self, ctx, params: dict) -> pd.Series:
        p = self._params(params)
        close_now = ctx.last["close"]
        period = int(p["breakout_period"])
        hist = ctx.close.iloc[:-1] if len(ctx.close) > 1 else ctx.close
        prev_high = hist.tail(period).max()
        vol = ctx.last["volume"]
        vol_ma = ctx.vol_ma20.iloc[-1]
        atr_pct = (ctx.atr14.iloc[-1] / close_now.replace(0, float("nan")))
        hits = (
            (close_now >= prev_high)
            & (vol >= vol_ma * float(p["volume_ratio"]))
            & (ctx.rps >= float(p["min_rps"]))
            & (atr_pct <= float(p["max_atr_pct"]))
        )
        return hits.fillna(False).astype(bool)

    def generate_signals(self, market_data, params: dict) -> list[StrategySignal]:
        hits = self.compute_hits(market_data, params)
        as_of = str(getattr(market_data, "as_of", "") or "")
        return [
            StrategySignal(strategy_id=self.strategy_id, strategy_version=self.version,
                           symbol=str(s), trade_date=as_of, signal_type="BUY",
                           strength=100.0, reason="突破质量命中")
            for s in hits.index[hits.to_numpy()]
        ]


RESEARCH_STRATEGIES = {BreakoutQualityStrategy.strategy_id: BreakoutQualityStrategy}


def get_research_strategy(strategy_id: str) -> BaseStrategy | None:
    cls = RESEARCH_STRATEGIES.get(strategy_id)
    return cls() if cls else None
