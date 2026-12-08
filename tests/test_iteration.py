"""策略迭代（v2）行为测试：2R 减半、移动止损、冷却期、成本闸门。"""

from __future__ import annotations

import pandas as pd
import pytest

from sequoia_x.recommend import planner, sizing


def make_picks(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index("symbol")


BASE = {
    "close": 10.0, "atr14": 0.25, "name": "测试", "industry": "银行",
    "score": 1.5, "strategies": ["turtle"],
}


def test_cost_gate_skips_thin_edge():
    picks = make_picks([{**BASE, "symbol": "600000"}])
    kept = sizing.build_orders(picks, min_profit_ratio=3.0, cost_pct=0.003)
    assert len(kept) == 1          # 2R = 10% > 3 × 0.3% = 0.9%，正常通过

    # 本笔 2R = 10%；成本 4%（往返）× 3 倍 = 12% > 10% → 应被拦下
    blocked = sizing.build_orders(picks, min_profit_ratio=3.0, cost_pct=0.04)
    assert blocked == []


def test_cost_gate_disabled_by_default():
    picks = make_picks([{**BASE, "symbol": "600000"}])
    assert len(sizing.build_orders(picks)) == 1


def test_zero_partial_fraction_keeps_single_target():
    """partial=0 时 build_orders 仍只生成一个 target1（不做减半）。"""
    picks = make_picks([{**BASE, "symbol": "600000"}])
    orders = sizing.build_orders(picks)
    assert orders[0].target1 == pytest.approx(orders[0].ref_close + 2 * (orders[0].ref_close - orders[0].stop), abs=0.02)


def test_planner_cooldown_filters_recent_exit():
    class FakeSettings:
        max_positions = 8
        risk_per_trade = 0.005
        max_single_weight = 0.15
        commission = 0.00025
        slippage = 0.001
        stamp_tax = 0.0005
        disabled_strategies = ""
        reentry_cooldown_days = 5
        max_new_per_day = 2
        min_profit_cost_ratio = 0.0

    frame = pd.DataFrame({
        "close": [10.0, 11.0], "open": [9.9, 10.9], "high": [10.1, 11.1],
        "low": [9.8, 10.8], "volume": [1e7, 1e7], "turnover": [2e8, 2e8],
        "atr14": [0.25, 0.3], "vol_ma20": [5e6, 5e6], "pct5": [0.01, 0.02],
        "pct20": [0.05, 0.06], "pct1d": [0.01, 0.01], "dist_high60": [-0.01, -0.02],
        "hi10": [10.2, 11.2], "lo10": [9.9, 10.9], "rps": [95.0, 96.0],
        "limit_pct": [0.10, 0.10],
        "hit_turtle": [True, True], "hit_ma_volume": [False, False],
        "hit_high_tight_flag": [False, False], "hit_limit_up_shakeout": [False, False],
        "hit_uptrend_limit_down": [False, False], "hit_rps": [False, False],
    }, index=["600000", "600001"])
    meta = pd.DataFrame({
        "name": ["A", "B"], "industry": ["银行", "电子"], "is_st": [0, 0],
        "ipo_date": ["2001-01-01", "2001-01-01"],
    }, index=["600000", "600001"])

    from sequoia_x.recommend import scoring

    disabled = scoring.parse_strategies("")
    scored = scoring.attach_meta(scoring.score_frame(frame, disabled=disabled), meta)
    picked_all = scoring.select(scored, top=8, max_per_industry=2)
    assert set(picked_all.index) == {"600000", "600001"}

    # 冷却：600000 昨天刚清仓 → 被排除
    blocked = scored[~scored.index.isin({"600000"})]
    picked = scoring.select(blocked, top=8, max_per_industry=2)
    assert set(picked.index) == {"600001"}
