"""行业动量与 60 日突破信号的正确性测试（合成数据，不依赖外部）。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from sequoia_x.recommend.signals import SignalEngine
from sequoia_x.recommend.store import Store


def _build(tmp_path: Path) -> tuple[Store, str]:
    db = str(tmp_path / "t.db")
    store = Store(db)
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-06-02", periods=160)]
    # 行业 C36：三只稳步上涨；行业 J66：三只横盘
    plan = {
        "600001": ("C36", 0.006), "600002": ("C36", 0.004), "600003": ("C36", 0.002),
        "600011": ("J66", 0.000), "600012": ("J66", 0.000), "600013": ("J66", 0.000),
    }
    rows, meta = [], []
    for symbol, (ind, drift) in plan.items():
        price = 10.0
        for i, d in enumerate(days):
            price *= 1 + drift
            vol = 3e6 if i == len(days) - 1 else 1e6   # 最后一天放量，配合突破判定
            rows.append((symbol, d, price, price * 1.0005, price * 0.9995, price, vol, 2e8))
        meta.append((symbol, symbol, "2001-01-01", "1", "主板", 0, ind))
    with sqlite3.connect(db) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO stock_daily "
            "(symbol,date,open,high,low,close,volume,turnover) VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO stock_meta "
            "(symbol,name,ipo_date,status,board,is_st,industry) VALUES (?,?,?,?,?,?,?)",
            meta,
        )
        conn.commit()
    return store, days[-1]


def test_industry_momentum_prefers_strong_industry(tmp_path: Path) -> None:
    store, as_of = _build(tmp_path)
    eng = SignalEngine(store, load_start="2025-06-01").prepare()
    snap = eng.snapshot(as_of)
    f = snap.frame

    # 看涨行业的三只都应有更高的行业分位
    assert (f.loc[["600001", "600002", "600003"], "ind_rank"] > 80).all()
    assert (f.loc[["600011", "600012", "600013"], "ind_rank"] < 60).all()

    # 行业内相对强度：涨得最快的那只 = 100 分位
    assert f.loc["600001", "within_rank"] == 100.0

    # 行业动量命中：强行业 + 行业内前 30% + 站上 MA20 + 流动性
    assert bool(f.loc["600001", "hit_industry_momentum"]) is True
    assert bool(f.loc["600011", "hit_industry_momentum"]) is False


def test_breakout_60_requires_new_high(tmp_path: Path) -> None:
    store, as_of = _build(tmp_path)
    eng = SignalEngine(store, load_start="2025-06-01").prepare()
    f = eng.snapshot(as_of).frame
    # 持续上涨 → 每天都是 60 日新高；横盘 → 不是
    assert bool(f.loc["600001", "hit_breakout_60"]) is True
    assert bool(f.loc["600011", "hit_breakout_60"]) is False


def test_industry_missing_falls_back_to_other(tmp_path: Path) -> None:
    store, as_of = _build(tmp_path)
    db = store.db_path
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE stock_meta SET industry='' WHERE symbol='600013'")
        conn.commit()
    eng = SignalEngine(Store(db), load_start="2025-06-01").prepare()
    f = eng.snapshot(as_of).frame
    # 缺失行业归入"其他"，不会因为 NaN 报错，也不会给出高行业分位
    assert pd.notna(f.loc["600013", "ind_rank"])
    assert bool(f.loc["600013", "hit_industry_momentum"]) is False
