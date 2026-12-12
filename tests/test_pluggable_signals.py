"""可插拔信号框架测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from sequoia_x.recommend.signal_base import (
    SIGNAL_REGISTRY,
    BaseSignal,
    SignalContext,
    get_enabled_signals,
    get_signal_weights,
)


def test_all_16_signals_registered():
    """确认 16 个信号全部注册。"""
    import sequoia_x.recommend.signals  # noqa: F401  trigger registration
    assert len(SIGNAL_REGISTRY) == 16
    expected = {
        "turtle", "ma_volume", "rps", "htf", "shakeout", "uptrend_ld",
        "industry_momentum", "breakout_60",
        "macd_cross", "boll_squeeze", "vol_price_div", "rsi_bounce",
        "kdj_cross", "obv_trend", "gap_up", "mean_revert",
    }
    assert set(SIGNAL_REGISTRY.keys()) == expected


def test_get_enabled_signals_default_all():
    """默认全部启用。"""
    enabled = get_enabled_signals()
    assert len(enabled) == 16


def test_disabled_signals_excluded():
    """禁用列表生效。"""
    enabled = get_enabled_signals(disabled={"htf", "shakeout"})
    names = {s.name for s in enabled}
    assert "htf" not in names
    assert "shakeout" not in names
    assert len(enabled) == 14


def test_get_signal_weights():
    """权重表正确。"""
    weights = get_signal_weights()
    assert weights["rps"] == 1.2
    assert weights["turtle"] == 1.0
    assert weights["macd_cross"] == 0.9
    assert len(weights) == 16


def test_custom_signal_registration():
    """自定义信号可以注册。"""
    class TestSignal(BaseSignal):
        name = "_test_custom"
        weight = 0.5
        min_bars = 5
        description = "测试用"

        def compute(self, ctx: SignalContext) -> pd.Series:
            return pd.Series(True, index=["A"])

    assert "_test_custom" in SIGNAL_REGISTRY
    # 清理
    del SIGNAL_REGISTRY["_test_custom"]


def test_each_signal_has_required_attrs():
    """每个信号都有必要的类属性。"""
    for name, cls in SIGNAL_REGISTRY.items():
        assert cls.name, f"{name} missing name"
        assert cls.weight > 0, f"{name} weight must be positive"
        assert cls.min_bars >= 1, f"{name} min_bars must be >= 1"
        assert cls.description, f"{name} missing description"


def test_backward_compat_imports():
    """旧版 import 路径仍然有效。"""
    from sequoia_x.recommend.signals import SignalEngine, Snapshot, WARMUP
    assert SignalEngine is not None
    assert Snapshot is not None
    assert WARMUP > 0
