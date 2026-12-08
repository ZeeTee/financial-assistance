"""模拟器 v2 行为：2R 减半、移动止损、到期、冷却。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from sequoia_x.backtest import simulator as sim_mod
from sequoia_x.backtest.simulator import Simulator
from sequoia_x.recommend.signals import SignalEngine
from sequoia_x.recommend.store import Store


def build_db(tmp_path: Path, closes: list[float], highs: list[float] | None = None,
             lows: list[float] | None = None) -> tuple[Store, list[str]]:
    db = str(tmp_path / "t.db")
    store = Store(db)
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=len(closes))]
    highs = highs or [c * 1.01 for c in closes]
    lows = lows or [c * 0.99 for c in closes]
    with sqlite3.connect(db) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO trade_calendar (date,is_open) VALUES (?,1)",
            [(d,) for d in days],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO stock_daily "
            "(symbol,date,open,high,low,close,volume,turnover) VALUES (?,?,?,?,?,?,?,?)",
            [
                ("600000", d, c, h, l, c, 1e6, 5e8)
                for d, c, h, l in zip(days, closes, highs, lows)
            ],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO stock_meta (symbol,name,ipo_date,status,board,is_st,industry) "
            "VALUES (?,?,?,?,?,?,?)",
            [("600000", "测试股", "2001-01-01", "1", "主板", 0, "银行")],
        )
        conn.execute(
            "INSERT OR REPLACE INTO index_daily (symbol,date,open,high,low,close,volume) "
            "VALUES (?,?,?,?,?,?,?)",
            ("sh.000300", days[0], 4000, 4000, 4000, 4000, 1),
        )
        conn.commit()
    return store, days


def make_settings(**over):
    from sequoia_x.core.config import Settings

    base = dict(
        db_path=":memory:", feishu_webhook_url="https://x.invalid",
        commission=0.00025, slippage=0.0, stamp_tax=0.0,
        risk_per_trade=0.005, max_single_weight=0.15, max_positions=8,
        partial_exit_fraction=0.5, trailing_atr_mult=2.0,
        reentry_cooldown_days=0, max_new_per_day=0, min_profit_cost_ratio=0.0,
        disabled_strategies="",
    )
    base.update(over)
    return Settings(**base)


ORDER = {
    "symbol": "600000", "name": "测试股", "industry": "银行", "score": 2.0,
    "strategies": ["turtle"], "ref_close": 10.0,
    "entry_low": 9.9, "entry_high": 10.1,
    "stop": 9.5, "target1": 11.0, "target2": 11.5,
    "weight": 0.5, "horizon_days": 20, "rating": "buy",
}


def run_case(tmp_path, closes, highs, lows, settings=None, days_override=None):
    store, days = build_db(tmp_path, closes, highs, lows)
    sig = SignalEngine(store, load_start=days[0]).prepare()
    settings = settings or make_settings()

    def fake_plan(*args, **kwargs):
        as_of = args[2]
        trade_date = store.next_trading_day(as_of)
        return {
            "as_of": as_of, "trade_date": trade_date,
            "market": {"regime": "bull", "max_exposure_pct": 100.0},
            "orders": [dict(ORDER)] if as_of == days_override[0] else [],
            "positions": [], "watchlist": [],
        }

    sim_mod.planner.generate_plan = fake_plan
    try:
        sim = Simulator(store, sig, settings, days[0], days_override[1], 100_000)
        return sim.run()
    finally:
        import importlib
        importlib.reload(sim_mod.planner)


def test_partial_exit_then_trailing(tmp_path: Path) -> None:
    # 第 0 天信号 → 第 1 天开盘买入 10.0；随后冲到 11.6（越过 2R=11.0）再回落
    closes = [10.0, 10.0, 10.6, 11.3, 11.6, 11.2, 10.9, 10.5, 10.0, 9.8]
    highs = [10.0, 10.2, 10.7, 11.4, 11.7, 11.3, 11.0, 10.6, 10.1, 9.9]
    lows = [10.0, 9.9, 10.4, 11.0, 11.2, 10.9, 10.3, 10.4, 9.9, 9.7]
    res = run_case(tmp_path, closes, highs, lows, days_override=("2026-01-05", "2026-01-16"))
    tr = res["trades"]
    reasons = set(tr["exit_reason"])
    assert "target1_half" in reasons, reasons          # 减半发生过
    assert tr["symbol"].unique().tolist() == ["600000"]
    # 两条腿：一半在触发日成交（跳空高开则按开盘价，本例 11.3），余仓被移动止损带走
    assert len(tr) == 2
    half = tr[tr["exit_reason"] == "target1_half"].iloc[0]
    assert half["exit_price"] >= 11.0 - 1e-9
    assert half["exit_price"] == pytest.approx(11.3)
    rest = tr[tr["exit_reason"] != "target1_half"]["qty"].sum()
    assert half["qty"] == pytest.approx(rest, rel=0.01)   # 正好一半
    # 剩余腿必须是止损类（trail/stop），不能是 horizon
    assert tr.iloc[-1]["exit_reason"] in {"trail", "stop", "stop_gap"}, tr.iloc[-1]["exit_reason"]


def test_no_partial_when_target_not_reached(tmp_path: Path) -> None:
    closes = [10.0, 10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8]
    highs = [c * 1.01 for c in closes]
    lows = [c * 0.99 for c in closes]
    res = run_case(tmp_path, closes, highs, lows, days_override=("2026-01-05", "2026-01-16"))
    tr = res["trades"]
    assert tr.empty or "target1_half" not in set(tr["exit_reason"])


def test_horizon_exit(tmp_path: Path) -> None:
    closes = [10.0] * 30
    highs = [10.02] * 30
    lows = [9.98] * 30
    settings = make_settings(trailing_atr_mult=0.0)
    res = run_case(tmp_path, closes, highs, lows, settings=settings,
                   days_override=("2026-01-05", "2026-02-13"))
    tr = res["trades"]
    assert not tr.empty
    # 订单里的 horizon_days=20；平坦行情不会触发止损/目标 → 到期退出
    assert tr.iloc[-1]["exit_reason"] == "horizon"
