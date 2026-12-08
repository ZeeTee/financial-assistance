"""点对点（PIT）无未来函数测试。

核心断言：把 t 之后的数据改成极端值，**不得**影响 ``snapshot(t)`` 的任何输出。
这是回测可信度的第一道防线。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sequoia_x.recommend.signals import SignalEngine
from sequoia_x.recommend.store import Store


def _seed(db: str, symbols: list[str], dates: list[str], crash: bool = False) -> None:
    """写入人造行情：稳定上涨；crash=True 时把最后 10 天改成暴跌。"""
    rows = []
    for s in symbols:
        base = 10.0
        for i, d in enumerate(dates):
            drift = 1.0 + 0.004 * i
            o = base * drift
            c = o * (1.001)
            if crash and i >= len(dates) - 10:
                c = o * 0.5          # 极端暴跌，若被提前使用会显著改变信号
            rows.append((s, d, o, max(o, c) * 1.01, min(o, c) * 0.99, c, 1e6, 1e8))
    with sqlite3.connect(db) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO stock_daily "
            "(symbol,date,open,high,low,close,volume,turnover) VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.commit()


def _dates(n: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-06-02", periods=n)]


@pytest.mark.parametrize("as_of_idx", [150, 180])
def test_future_bars_do_not_change_snapshot(tmp_path: Path, as_of_idx: int) -> None:
    db = str(tmp_path / "t.db")
    store = Store(db)
    dates = _dates(220)
    symbols = ["600000", "600001", "600002"]
    _seed(db, symbols, dates)
    with sqlite3.connect(db) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO stock_meta (symbol,name,ipo_date,status,board,is_st) "
            "VALUES (?,?,?,?,?,?)",
            [(s, s, "2001-01-01", "1", "主板", 0) for s in symbols],
        )
        conn.commit()

    as_of = dates[as_of_idx]

    # 干净版本
    clean = SignalEngine(store, load_start=dates[0]).prepare().snapshot(as_of)

    # 往 as_of 之后注入极端暴跌数据（若存在未来函数，信号会变）
    later = dates[as_of_idx + 1:]
    rows = []
    for s in symbols:
        for d in later:
            rows.append((s, d, 1.0, 1.0, 1.0, 0.5, 1e6, 1e8))
    with sqlite3.connect(db) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO stock_daily "
            "(symbol,date,open,high,low,close,volume,turnover) VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.commit()

    dirty = SignalEngine(Store(db), load_start=dates[0]).prepare().snapshot(as_of)

    pd.testing.assert_frame_equal(clean.frame, dirty.frame, check_exact=True)


def test_snapshot_excludes_suspended_symbol(tmp_path: Path) -> None:
    """停牌（当日无 bar）的票不得出现在快照里。"""
    db = str(tmp_path / "t2.db")
    store = Store(db)
    dates = _dates(160)
    _seed(db, ["600000", "600001"], dates)
    # 600001 最后一天缺失
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM stock_daily WHERE symbol='600001' AND date=?", (dates[-1],))
        conn.commit()
    snap = SignalEngine(Store(db), load_start=dates[0]).prepare().snapshot(dates[-1])
    assert "600001" not in snap.frame.index
    assert "600000" in snap.frame.index


def test_no_future_data_used_in_indicators(tmp_path: Path) -> None:
    """同一 as_of，无论库里还有多少后续数据，均线与 ATR 必须一致。"""
    db = str(tmp_path / "t3.db")
    store = Store(db)
    dates = _dates(200)
    _seed(db, ["600000"], dates)
    mid = dates[150]
    a = SignalEngine(Store(db), load_start=dates[0]).prepare().snapshot(mid).frame
    _seed(db, ["600000"], dates, crash=True)   # 全量改写，含 mid 之后的暴跌
    b = SignalEngine(Store(db), load_start=dates[0]).prepare().snapshot(mid).frame
    assert a.loc["600000", "ma20"] == pytest.approx(b.loc["600000", "ma20"], rel=1e-12)
    assert a.loc["600000", "atr14"] == pytest.approx(b.loc["600000", "atr14"], rel=1e-12)
    assert np.isfinite(a.loc["600000", "atr14"])
