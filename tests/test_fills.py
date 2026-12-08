"""成交模型与指标的单元测试（纯函数，不依赖数据库与网络）。"""

import pandas as pd
import pytest

from sequoia_x.backtest import fills, metrics


def bar(o, h, l, c, v, prev, day="2026-12-07"):
    return fills.Bar(date=day, open=o, high=h, low=l, close=c, volume=v, prev_close=prev)


ORDER = {
    "symbol": "600000",
    "entry_low": 9.80,
    "entry_high": 10.20,
    "weight": 0.10,
    "stop": 9.20,
    "target1": 11.60,
    "target2": 12.80,
}

BUY_COSTS = dict(commission=0.00025, slippage=0.001)
SELL_COSTS = dict(commission=0.00025, slippage=0.001, stamp_tax=0.0005)


# ── 买入 ──


def test_buy_at_open_inside_zone():
    f = fills.buy_fill(ORDER, bar(10.0, 10.3, 9.9, 10.1, 1e6, 9.9), 1e6, 1e6, 0.10, "浦发银行", **BUY_COSTS)
    assert f is not None
    assert f.price == pytest.approx(10.0)
    assert f.qty == pytest.approx(0.10 * 1e6 / 10.0)


def test_buy_rejects_gap_above_zone():
    # 开盘 10.5 高于 entry_high 10.2 → 放弃
    assert fills.buy_fill(ORDER, bar(10.5, 10.8, 10.4, 10.6, 1e6, 9.9), 1e6, 1e6, 0.10, None, **BUY_COSTS) is None


def test_buy_rejects_one_word_limit_up():
    # 昨收 9.09 → 涨停 10.00，开盘就涨停且全天封死
    limit_up_bar = bar(10.0, 10.0, 10.0, 10.0, 1e5, 9.09)
    assert fills.buy_fill(ORDER, limit_up_bar, 1e6, 1e6, 0.10, None, **BUY_COSTS) is None


def test_buy_rejects_suspended():
    assert fills.buy_fill(ORDER, bar(0, 0, 0, 0, 0, 9.9), 1e6, 1e6, 0.10, None, **BUY_COSTS) is None
    assert fills.buy_fill(ORDER, None, 1e6, 1e6, 0.10, None, **BUY_COSTS) is None


def test_buy_capped_by_cash_and_volume():
    # 现金只有 5 万，权重想要 10 万
    f = fills.buy_fill(ORDER, bar(10.0, 10.3, 9.9, 10.1, 1e6, 9.9), 1e6, 5e4, 0.10, None, **BUY_COSTS)
    assert f is not None and f.qty * f.price <= 5e4 + 1

    # 成交量 1000 股，1% 参与率 → 最多 10 股
    f2 = fills.buy_fill(ORDER, bar(10.0, 10.3, 9.9, 10.1, 1000, 9.9), 1e6, 1e6, 0.10, None, **BUY_COSTS)
    assert f2 is not None and f2.qty <= 10 + 1e-9


def test_buy_allows_gap_down_below_zone():
    # 低开 9.5 仍在可买范围（成本更低），按开盘价成交
    f = fills.buy_fill(ORDER, bar(9.5, 9.7, 9.4, 9.6, 1e6, 9.9), 1e6, 1e6, 0.10, None, **BUY_COSTS)
    assert f is not None and f.price == pytest.approx(9.5)


# ── 卖出 ──

POS = {"symbol": "600000", "stop": 9.20, "target1": 11.60, "qty": 1000}


def test_sell_on_intraday_stop():
    f = fills.sell_fill(POS, bar(9.8, 9.9, 9.0, 9.3, 1e6, 9.9), 0.10, **SELL_COSTS)
    assert f is not None and f.price == pytest.approx(9.20) and f.reason == "stop"


def test_sell_on_gap_down_stop_uses_open():
    f = fills.sell_fill(POS, bar(9.0, 9.1, 8.9, 9.0, 1e6, 9.9), 0.10, **SELL_COSTS)
    assert f is not None and f.price == pytest.approx(9.0) and f.reason == "stop_gap"


def test_sell_on_target():
    f = fills.sell_fill(POS, bar(11.0, 11.8, 10.9, 11.7, 1e6, 11.0), 0.10, **SELL_COSTS)
    assert f is not None and f.price == pytest.approx(11.60) and f.reason == "target"


def test_sell_on_gap_up_target_uses_open():
    f = fills.sell_fill(POS, bar(12.0, 12.2, 11.9, 12.1, 1e6, 11.0), 0.10, **SELL_COSTS)
    assert f is not None and f.price == pytest.approx(12.0) and f.reason == "target_gap"


def test_stop_wins_when_both_touched():
    # 当日既破止损又摸到目标 → 保守按止损
    f = fills.sell_fill(POS, bar(10.0, 12.0, 9.0, 10.5, 1e6, 10.0), 0.10, **SELL_COSTS)
    assert f is not None and f.reason == "stop"


def test_sell_blocked_by_one_word_limit_down():
    # 昨收 10.22 → 跌停 9.20，开盘即跌停且全天无波动 → 卖不出
    f = fills.sell_fill(POS, bar(9.20, 9.20, 9.20, 9.20, 1e5, 10.22), 0.10, **SELL_COSTS)
    assert f is None


def test_sell_holds_when_nothing_triggered():
    assert fills.sell_fill(POS, bar(10.0, 10.2, 9.8, 10.1, 1e6, 10.0), 0.10, **SELL_COSTS) is None


# ── 指标 ──


def make_equity(values, dates=None):
    dates = dates or [f"2026-12-{i+1:02d}" for i in range(len(values))]
    return pd.DataFrame({
        "date": dates,
        "equity": values,
        "cash": [0] * len(values),
        "position_value": [0] * len(values),
        "positions": [0] * len(values),
        "exposure": [0.0] * len(values),
        "csi300": [4000] * len(values),
    })


def test_metrics_basic_return_and_drawdown():
    eq = make_equity([100.0, 110.0, 99.0, 121.0])
    m = metrics.summarize(eq, pd.DataFrame(), 100.0)
    assert m["total_return_pct"] == pytest.approx(21.0)
    assert m["max_drawdown_pct"] == pytest.approx(-10.0)
    assert m["trades"] == 0


def test_metrics_trade_stats():
    trades = pd.DataFrame([
        {"pnl": 100.0, "ret_pct": 10.0, "r_multiple": 2.0, "cost": 1.0,
         "hold_days": 3, "strategies": "turtle", "industry": "银行"},
        {"pnl": -50.0, "ret_pct": -5.0, "r_multiple": -1.0, "cost": 1.0,
         "hold_days": 5, "strategies": "rps", "industry": "电子"},
    ])
    m = metrics.summarize(make_equity([100.0, 100.5]), trades, 100.0)
    assert m["trades"] == 2
    assert m["win_rate_pct"] == pytest.approx(50.0)
    assert m["profit_factor"] == pytest.approx(2.0)
    assert m["avg_r"] == pytest.approx(0.5)
    assert m["by_strategy"][0]["name"] in {"turtle", "rps"}


def test_monthly_split():
    eq = make_equity(
        [100.0, 105.0, 110.0],
        dates=["2026-10-31", "2026-11-02", "2026-11-30"],
    )
    out = metrics.monthly(eq)
    assert [m["month"] for m in out] == ["2026-10", "2026-11"]
    assert out[0]["ret_pct"] == pytest.approx(0.0)
    assert out[1]["ret_pct"] == pytest.approx((110 / 105 - 1) * 100, abs=0.01)
