"""可插拔信号框架：每个信号是一个独立类，自动注册，按需启用/禁用。

设计要点：
- BaseSignal 定义标准接口：name / weight / min_bars / compute(ctx) → bool Series
- SignalContext 封装预计算的宽表数据（MA、ATR、行业等），避免重复计算
- SIGNAL_REGISTRY 自动收集所有子类；config.disabled_signals 控制禁用
- 默认全部启用；要禁用某个信号，在 .env 里加 DISABLED_SIGNALS=htf,shakeout
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import pandas as pd


@dataclass(frozen=True)
class SignalContext:
    """预计算的宽表切片，供所有信号共享。

    所有字段都是 DataFrame/Series，index=日期，columns=股票代码。
    ``last`` 字典存当日（最后一行）的 Series，index=symbol。
    """

    # 原始 OHLCV + turnover（index=date, columns=symbol）
    close: pd.DataFrame
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    turnover: pd.DataFrame

    # 预计算指标（index=date, columns=symbol）
    ma5: pd.DataFrame
    ma20: pd.DataFrame
    ma60: pd.DataFrame
    vol_ma20: pd.DataFrame
    atr14: pd.DataFrame

    # 滚动极值
    high20_prev: pd.Series       # index=symbol
    roll_high120: pd.Series
    high60_prev: pd.Series
    tail40h: pd.Series
    tail40l: pd.Series
    tail10h: pd.Series
    tail10l: pd.Series

    # 涨跌幅 & 距离
    pct1d: pd.Series
    pct5: pd.Series
    pct20: pd.Series
    dist_high60: pd.Series
    rps: pd.Series               # 120日涨幅分位 0–100

    # 行业
    ind_rank: pd.Series          # 行业20日收益分位
    within_rank: pd.Series       # 行业内相对强度分位

    # 涨跌停
    limit: pd.Series             # 每只票的涨跌停幅度
    limit_up_prev: pd.Series     # 昨日是否涨停
    limit_down_today: pd.Series  # 今日是否跌停

    # 当日快照（index=symbol）
    last: dict[str, pd.Series] = field(default_factory=dict)

    # 前一日
    prev_close: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    prev_ma5: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    prev_ma20: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    prev_ma60: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    prev_vol_ma20: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    prev_volume: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))


class BaseSignal(ABC):
    """所有信号的基类。子类只需实现 compute()。"""

    name: ClassVar[str] = ""
    weight: ClassVar[float] = 1.0
    min_bars: ClassVar[int] = 20
    description: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if cls.name and not getattr(cls, "_abstract", False):
            SIGNAL_REGISTRY[cls.name] = cls

    @abstractmethod
    def compute(self, ctx: SignalContext) -> pd.Series:
        """返回布尔 Series（index=symbol），True=命中。"""

    def __repr__(self) -> str:
        return f"<Signal {self.name} w={self.weight}>"


# ── 全局注册表 ──

SIGNAL_REGISTRY: dict[str, type[BaseSignal]] = {}


def _ensure_registered() -> None:
    """确保所有信号模块已导入并注册。"""
    if not SIGNAL_REGISTRY:
        import sequoia_x.recommend.signals  # noqa: F401


def get_enabled_signals(disabled: set[str] | None = None) -> list[BaseSignal]:
    """返回已启用的信号实例列表。"""
    _ensure_registered()
    off = disabled or set()
    return [cls() for name, cls in SIGNAL_REGISTRY.items() if name not in off]


def get_signal_weights(disabled: set[str] | None = None) -> dict[str, float]:
    """返回已启用信号的 {name: weight} 映射。"""
    _ensure_registered()
    off = disabled or set()
    return {name: cls.weight for name, cls in SIGNAL_REGISTRY.items() if name not in off}
