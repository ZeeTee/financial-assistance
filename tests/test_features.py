"""特征工程管道测试。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from sequoia_x.core.config import Settings
from sequoia_x.recommend.features import FeatureEngine
from sequoia_x.recommend.signals import SignalEngine
from sequoia_x.recommend.store import Store


def _setup(tmp_path: Path) -> tuple[Store, str]:
    """创建最小可用 DB：日历 + 元数据 + 少量日线。"""
    db = str(tmp_path / "t.db")
    store = Store(db)
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=30)]
    with sqlite3.connect(db) as conn:
        # 日历
        conn.executemany(
            "INSERT OR REPLACE INTO trade_calendar (date,is_open) VALUES (?,1)", [(d,) for d in days]
        )
        # 元数据
        conn.executemany(
            "INSERT OR REPLACE INTO stock_meta (symbol,name,ipo_date,status,board,is_st,industry) "
            "VALUES (?,?,?,?,?,?,?)",
            [("600000", "浦发银行", "2001-01-01", "1", "主板", 0, "J66货币金融服务"),
             ("600519", "贵州茅台", "2001-08-27", "1", "主板", 0, "C15酒制造业")],
        )
        # 日线（30 天，缓慢上涨）
        rows = []
        for sym, base in [("600000", 10.0), ("600519", 100.0)]:
            price = base
            for d in days:
                price *= 1.005
                rows.append((sym, d, price, price * 1.01, price * 0.99, price, 1e6, 2e8))
        conn.executemany(
            "INSERT OR REPLACE INTO stock_daily "
            "(symbol,date,open,high,low,close,volume,turnover) VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
        # 指数
        conn.executemany(
            "INSERT OR REPLACE INTO index_daily (symbol,date,open,high,low,close,volume) "
            "VALUES (?,?,?,?,?,?,?)",
            [("sh.000300", d, 4000, 4010, 3990, 4000 + i * 2, 1e9) for i, d in enumerate(days)],
        )
        # margin 表
        conn.execute("""CREATE TABLE IF NOT EXISTS margin (
            date TEXT, symbol TEXT, name TEXT,
            fin_balance REAL, fin_buy REAL, fin_repay REAL,
            PRIMARY KEY (date, symbol))""")
        # 龙虎榜（空表，避免查询报错）
        conn.execute("""CREATE TABLE IF NOT EXISTS lhb (
            date TEXT, symbol TEXT, name TEXT, reason TEXT,
            net_amt REAL, buy_amt REAL, sell_amt REAL, turnover_amt REAL,
            float_mktcap REAL, net_ratio REAL, pct REAL, close REAL,
            ret1 REAL, ret2 REAL, ret5 REAL, ret10 REAL,
            PRIMARY KEY (date, symbol))""")
        # 融资数据（仅 600000）
        conn.executemany(
            "INSERT OR REPLACE INTO margin (date,symbol,name,fin_balance,fin_buy,fin_repay) "
            "VALUES (?,?,?,?,?,?)",
            [(d, "600000", "浦发银行", 1e9 + i * 1e7, 5e6, 3e6) for i, d in enumerate(days)],
        )
        conn.commit()
    return store, days[-1]


def test_feature_engine_columns(tmp_path: Path) -> None:
    store, as_of = _setup(tmp_path)
    sig = SignalEngine(store, load_start="2026-01-01").prepare()
    fe = FeatureEngine(store, sig, Settings(feishu_webhook_url="https://x.invalid"))
    df = fe.compute(as_of)

    assert len(df) == 2
    required = [
        "date", "symbol", "close", "pct1d", "score", "n_hits",
        "fin_bal_chg5", "market_regime", "name", "industry",
    ]
    for col in required:
        assert col in df.columns, f"missing column: {col}"


def test_feature_engine_save_and_load(tmp_path: Path) -> None:
    store, as_of = _setup(tmp_path)
    sig = SignalEngine(store, load_start="2026-01-01").prepare()
    fe = FeatureEngine(store, sig, Settings(feishu_webhook_url="https://x.invalid"))
    n = fe.save(as_of)
    assert n == 2

    with store._conn() as conn:
        rows = conn.execute("SELECT COUNT(*) FROM features WHERE date=?", (as_of,)).fetchone()[0]
    assert rows == 2


def test_fin_chg5_populated(tmp_path: Path) -> None:
    store, as_of = _setup(tmp_path)
    sig = SignalEngine(store, load_start="2026-01-01").prepare()
    fe = FeatureEngine(store, sig, Settings(feishu_webhook_url="https://x.invalid"))
    df = fe.compute(as_of)

    # 600000 有融资数据，应有 chg5；600519 没有，应为 NaN
    row_600000 = df[df.symbol == "600000"].iloc[0]
    row_600519 = df[df.symbol == "600519"].iloc[0]
    assert pd.notna(row_600000["fin_bal_chg5"])
    assert pd.isna(row_600519["fin_bal_chg5"])


def test_market_state_populated(tmp_path: Path) -> None:
    store, as_of = _setup(tmp_path)
    sig = SignalEngine(store, load_start="2026-01-01").prepare()
    fe = FeatureEngine(store, sig, Settings(feishu_webhook_url="https://x.invalid"))
    df = fe.compute(as_of)

    assert df["market_regime"].notna().all()
    assert df["market_breadth_up_ratio"].notna().all()
