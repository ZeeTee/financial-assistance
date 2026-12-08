"""推荐台账：结算、幂等、状态更新。"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

from sequoia_x.recommend.store import Store


def _days(n: int, start: str = "2026-01-05") -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, periods=n)]


def _setup(tmp_path: Path, closes: list[float]) -> tuple[Store, list[str]]:
    db = str(tmp_path / "t.db")
    store = Store(db)
    days = _days(len(closes))
    with sqlite3.connect(db) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO trade_calendar (date, is_open) VALUES (?,1)",
            [(d,) for d in days],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO stock_daily "
            "(symbol,date,open,high,low,close,volume,turnover) VALUES (?,?,?,?,?,?,?,?)",
            [("600000", d, c, c, c, c, 1e6, 1e8) for d, c in zip(days, closes)],
        )
        conn.commit()
    return store, days


def _plan(days: list[str], stop: float = 9.0, target: float = 13.0) -> dict:
    return {
        "as_of": days[0],
        "trade_date": days[1],
        "orders": [{
            "symbol": "600000", "name": "浦发银行", "industry": "银行",
            "score": 2.0, "strategies": ["turtle", "rps"],
            "ref_close": 10.0, "entry_low": 9.8, "entry_high": 10.2,
            "stop": stop, "target1": target, "target2": 14.0,
            "weight": 0.1, "horizon_days": 20, "rating": "buy",
        }],
    }


def test_save_and_settle_offsets(tmp_path: Path) -> None:
    closes = [10 + i * 0.1 for i in range(30)]   # 缓慢上涨，不会触发止损
    store, days = _setup(tmp_path, closes)
    plan = _plan(days)
    assert store.save_recommendations(plan) == 1

    # 第 5 个交易日：只应结算 offset=5
    r = store.settle(days[5])
    assert r["settled"] == 1
    assert r["closed"] == 0
    s = store.rec_stats()
    assert s["by_offset"]["5"]["n"] == 1
    assert "10" not in s["by_offset"]

    # 第 20 个交易日：6..20 之前没结算过的 11 个会一起补上？不会——只补 10/20 两个档
    r2 = store.settle(days[20])
    assert r2["settled"] >= 2
    s2 = store.rec_stats()
    assert s2["by_offset"]["10"]["n"] == 1
    assert s2["by_offset"]["20"]["n"] == 1

    # 幂等：同一天再结算不应新增
    r3 = store.settle(days[20])
    assert r3["settled"] == 0


def test_settle_marks_stop(tmp_path: Path) -> None:
    # 一路下跌，第 3 天就跌破止损
    closes = [10.0, 9.6, 9.2, 8.8, 8.5, 8.2, 8.0]
    store, days = _setup(tmp_path, closes)
    store.save_recommendations(_plan(days, stop=9.0))
    r = store.settle(days[4])
    assert r["closed"] == 1
    with sqlite3.connect(store.db_path) as conn:
        row = conn.execute("SELECT status, exit_reason FROM rec").fetchone()
    assert row[0] == "stop" and row[1] == "stop"


def test_settle_marks_target(tmp_path: Path) -> None:
    closes = [10.0, 11.0, 12.0, 13.2, 13.5, 14.0]
    store, days = _setup(tmp_path, closes)
    store.save_recommendations(_plan(days, target=13.0))
    r = store.settle(days[5])
    assert r["closed"] == 1
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT status FROM rec").fetchone()[0] == "target"


def test_stats_by_strategy(tmp_path: Path) -> None:
    closes = [10 + i * 0.2 for i in range(30)]
    store, days = _setup(tmp_path, closes)
    store.save_recommendations(_plan(days))
    store.settle(days[12])
    s = store.rec_stats()
    assert "turtle" in s["by_strategy_10d"]
    assert s["by_strategy_10d"]["turtle"]["n"] == 1
    assert s["by_strategy_10d"]["turtle"]["avg"] > 0


def test_save_is_idempotent(tmp_path: Path) -> None:
    store, days = _setup(tmp_path, [10.0] * 10)
    plan = _plan(days)
    store.save_recommendations(plan)
    store.save_recommendations(plan)   # 同 (as_of, symbol) 覆盖
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM rec").fetchone()[0] == 1
