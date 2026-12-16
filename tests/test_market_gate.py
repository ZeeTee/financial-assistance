"""市场闸门模式（block / warn）。

warn 的语义：闸门只提示不拦截——低于常规上限时抬到常规上限（默认 80%），
高于它的档位不受影响；建议仓位 ``max_exposure_pct`` 始终保留供展示与审计。
"""

from __future__ import annotations

import pandas as pd
import pytest

from sequoia_x.recommend import regime


def _index(shape: str) -> pd.DataFrame:
    n = 120
    if shape == "bull":          # close > ma20 > ma60
        close = [100 + i * 0.5 for i in range(n)]
    elif shape == "deep":        # close < ma60 且 ma20 < ma60
        close = [200 - i * 0.6 for i in range(n)]
    elif shape == "bear":        # close < ma20，但未形成空头排列
        close = [150.0] * 70 + [150 - i * 0.22 for i in range(50)]
    else:                        # 横盘 → weak_bull
        close = [150.0] * n
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n).strftime("%Y-%m-%d"),
        "close": close,
    })


def _state(shape: str, mode: str) -> dict:
    df = _index(shape)
    return regime.market_state(df, pd.DataFrame(), df["date"].iloc[-1], gate_mode=mode)


class TestClassify:
    def test_deep_bear_is_zero(self):
        assert regime.classify(100, 110, 120) == regime.REGIMES[3]   # ("deep_bear", 0.0, ...)

    def test_bull_is_eighty(self):
        r = regime.classify(120, 110, 100)
        assert r[0] == "bull" and r[1] == 0.80

    def test_missing_data_falls_back_to_neutral(self):
        r = regime.classify(float("nan"), 1.0, 2.0)
        assert r[0] == "weak_bull" and r[1] == 0.50


class TestGateMode:
    def test_block_keeps_deep_bear_at_zero(self):
        m = _state("deep", "block")
        assert m["regime"] == "deep_bear"
        assert m["max_exposure_pct"] == 0.0
        assert m["effective_max_exposure_pct"] == 0.0
        assert m["gate_note"] == ""

    def test_warn_relaxes_deep_bear_but_keeps_advice(self):
        m = _state("deep", "warn")
        assert m["max_exposure_pct"] == 0.0            # 建议值仍展示
        assert m["effective_max_exposure_pct"] == 80.0  # 但不拦截
        assert "只提示不拦截" in m["gate_note"]

    def test_warn_does_not_inflate_bull(self):
        """bull 的 80% 是正常上限，warn 不应把它放大。"""
        m = _state("bull", "warn")
        assert m["max_exposure_pct"] == m["effective_max_exposure_pct"] == 80.0
        assert m["gate_note"] == ""

    def test_warn_is_monotonic_never_lowers_exposure(self):
        """warn 下实际仓位上限不低于闸门建议值（避免误伤正常档位）。"""
        for shape in ("bull", "weak", "bear", "deep"):
            block = _state(shape, "block")
            warn = _state(shape, "warn")
            assert warn["effective_max_exposure_pct"] >= block["effective_max_exposure_pct"]
            assert warn["max_exposure_pct"] == block["max_exposure_pct"]

    def test_warn_ceiling_is_configurable(self):
        df = _index("deep")
        m = regime.market_state(df, pd.DataFrame(), df["date"].iloc[-1],
                                gate_mode="warn", warn_exposure=0.5)
        assert m["effective_max_exposure_pct"] == 50.0

    def test_unknown_mode_behaves_like_block(self):
        assert _state("deep", "nonsense")["effective_max_exposure_pct"] == 0.0


def test_settings_default_is_warn_with_80_ceiling():
    from sequoia_x.core.config import get_settings

    s = get_settings()
    assert s.market_gate_mode == "warn"
    assert s.market_gate_warn_exposure_pct == 80.0
    assert s.config_version == "baseline-v1.1"
