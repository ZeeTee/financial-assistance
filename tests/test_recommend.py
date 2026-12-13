"""打分 / 选股 / 仓位 / 过滤的单元测试（纯函数）。"""

import pandas as pd
import pytest

from sequoia_x.recommend import planner, scoring, sizing


def make_frame(**overrides) -> pd.DataFrame:
    """构造一只票的快照行。"""
    base = {
        "close": 10.0, "open": 9.9, "high": 10.2, "low": 9.8, "volume": 1e7,
        "turnover": 2e8, "atr14": 0.2, "vol_ma20": 5e6, "pct5": 0.02, "pct20": 0.05,
        "pct1d": 0.01, "dist_high60": -0.01, "hi10": 10.2, "lo10": 9.9,
        "rps": 95.0, "limit_pct": 0.10,
        "hit_turtle": False, "hit_ma_volume": False, "hit_high_tight_flag": False,
        "hit_limit_up_shakeout": False, "hit_uptrend_limit_down": False, "hit_rps": False,
    }
    base.update(overrides)
    return pd.DataFrame([base], index=["600000"])


# ── 打分 ──


def test_score_weights():
    f = make_frame(hit_turtle=True, hit_rps=True)
    s = scoring.score_frame(f)
    # 1.0 (turtle) + 1.2 (rps) + 0.3 (贴近高点) + 0.2 (温和放量) + 0.2 (成交额) + 0.1 (pct20>0)
    assert s.loc["600000", "score"] == pytest.approx(3.0, abs=1e-6)
    assert set(s.loc["600000", "strategies"]) == {"turtle", "rps"}
    assert s.loc["600000", "hits"] == 2


def test_score_penalties():
    f = make_frame(hit_turtle=True, pct20=0.5, close=1.5, hi10=12.0, lo10=9.0)
    s = scoring.score_frame(f)
    # 1.0(turtle) +0.3(贴近高点) +0.2(放量) +0.2(成交额) +0.1(pct20>0)
    #   -0.3(20日涨50%) -0.2(振幅200%) -0.5(股价1.5元) = 0.8
    assert s.loc["600000", "score"] == pytest.approx(0.8, abs=1e-9)


def test_select_top_and_industry_cap():
    rows = []
    for i, (sym, ind, score) in enumerate([
        ("600000", "银行", 3.0), ("600001", "银行", 2.8), ("600002", "银行", 2.6),
        ("600003", "电子", 2.9), ("600004", "医药", 1.5),
    ]):
        rows.append({"symbol": sym, "industry": ind, "score": score})
    df = pd.DataFrame(rows).set_index("symbol")
    picked = scoring.select(df, min_score=1.0, top=8, max_per_industry=2)
    assert set(picked.index) == {"600000", "600001", "600003", "600004"}
    assert "600002" not in picked.index  # 银行已满 2 只


def test_select_respects_min_score_and_top():
    df = pd.DataFrame(
        {"score": [1.5, 0.5, 2.0], "industry": ["A", "B", "C"]},
        index=["600000", "600001", "600002"],
    )
    picked = scoring.select(df, min_score=1.0, top=1)
    assert list(picked.index) == ["600002"]


# ── 仓位 ──


def test_stop_distance_clamped():
    assert sizing.stop_distance_pct(0.05, 10.0) == pytest.approx(0.04)   # 太窄 → 下限 4%
    assert sizing.stop_distance_pct(1.0, 10.0) == pytest.approx(0.15)    # 太宽 → 上限 15%
    assert sizing.stop_distance_pct(0.30, 10.0) == pytest.approx(0.06)   # 2*ATR/close = 6%


def test_risk_weight_inverse_to_stop():
    tight = sizing.risk_weight(0.04, 0.005, 0.15)
    wide = sizing.risk_weight(0.08, 0.005, 0.15)
    assert tight > wide
    assert tight == pytest.approx(0.125)
    assert wide == pytest.approx(0.0625)
    assert sizing.risk_weight(0.02, 0.005, 0.15) == pytest.approx(0.15)  # 封顶


def test_horizon_by_strategy():
    assert sizing.horizon_for(["limit_up_shakeout"]) == 5
    assert sizing.horizon_for(["ma_volume"]) == 10
    assert sizing.horizon_for(["turtle", "rps"]) == 20
    assert sizing.horizon_for([]) == sizing.DEFAULT_HORIZON


def test_build_orders_prices_and_cap():
    picks = pd.DataFrame(
        {
            "close": [10.0, 20.0],
            "atr14": [0.30, 0.40],
            "name": ["浦发银行", "某科技"],
            "industry": ["银行", "电子"],
            "score": [2.0, 1.5],
            "strategies": [["turtle"], ["rps"]],
        },
        index=["600000", "600001"],
    )
    orders = sizing.build_orders(picks, risk_per_trade=0.005, max_single=0.15, max_exposure=0.8)
    assert len(orders) == 2
    o = orders[0]
    assert o.stop == pytest.approx(10.0 * 0.94, abs=0.01)   # 2*0.3/10 = 6%
    assert o.target1 == pytest.approx(o.ref_close + 2 * (o.ref_close - o.stop), abs=0.02)
    assert sum(x.weight for x in orders) <= 0.8 + 1e-9


def test_build_orders_drops_dust_positions():
    # 可用仓位很小（10%），单票 12.5% → 归一后 ~5%，勉强保留；
    # 若 6% 仓位，归一后 6%，仍保留；用 10% 上限与 8 只票会摊成 1.25% → 全部剔除
    picks = pd.DataFrame(
        {
            "close": [10.0] * 8,
            "atr14": [0.25] * 8,
            "name": ["票"] * 8,
            "industry": list("ABCDEFGH"),
            "score": [1.1] * 8,
            "strategies": [["turtle"]] * 8,
        },
        index=[f"60000{i}" for i in range(8)],
    )
    orders = sizing.build_orders(picks, max_exposure=0.10, min_weight=0.05)
    assert orders == []


# ── 过滤 ──


def make_meta(**overrides) -> pd.DataFrame:
    base = {"name": "浦发银行", "industry": "银行", "is_st": 0, "ipo_date": "2001-01-01"}
    base.update(overrides)
    return pd.DataFrame([base], index=["600000"])


def test_filter_excludes_st():
    frame = make_frame()
    meta = make_meta(is_st=1)
    out, stats = planner.filter_frame(frame, meta, "2026-12-07")
    assert out.empty and stats["st"] == 1


def test_filter_excludes_new_stock():
    frame = make_frame()
    meta = make_meta(ipo_date="2026-10-01")   # 上市不足 90 天
    out, stats = planner.filter_frame(frame, meta, "2026-12-07")
    assert out.empty and stats["new_stock"] == 1


def test_filter_excludes_illiquid():
    frame = make_frame(turnover=1e7)          # 1000 万 < 5000 万
    out, stats = planner.filter_frame(frame, make_meta(), "2026-12-07")
    assert out.empty and stats["low_liquidity"] == 1


def test_filter_excludes_one_word_board():
    frame = make_frame(open=11.0, high=11.0, low=11.0, close=11.0, pct1d=0.10)
    out, stats = planner.filter_frame(frame, make_meta(), "2026-12-07")
    assert out.empty and stats["one_word"] == 1


def test_filter_keeps_normal_stock():
    out, stats = planner.filter_frame(make_frame(), make_meta(), "2026-12-07")
    assert len(out) == 1 and stats["after"] == 1
