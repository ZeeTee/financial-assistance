"""收盘结算：纸上组合逐日盈亏 + 不调 LLM 的复盘。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sequoia_x.recommend.store import Store


@pytest.fixture()
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "plans").mkdir(parents=True)
    s = Store(str(tmp_path / "t.db"), boards_cfg={})
    with s._conn() as c:
        # 交易日历：12-10(四) 12-11(五) 12-14(一) 12-15(二)
        c.executemany("INSERT OR REPLACE INTO trade_calendar (date, is_open) VALUES (?,?)", [
            ("2026-12-10", 1), ("2026-12-11", 1), ("2026-12-12", 0), ("2026-12-13", 0),
            ("2026-12-14", 1), ("2026-12-15", 1),
        ])
        c.commit()
    s._cal = None
    return s


def _bar(s: Store, sym: str, d: str, o: float, c: float) -> None:
    with s._conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO stock_daily (symbol,date,open,high,low,close,volume,turnover) "
            "VALUES (?,?,?,?,?,?,?,?)", (sym, d, o, max(o, c), min(o, c), c, 1000, 1e6),
        )
        conn.commit()


def _rec(s: Store, sym: str, as_of: str, trade_date: str, weight: float = 0.1,
         lo: float = 9.8, hi: float = 10.2, status: str = "open", closed_on=None) -> int:
    with s._conn() as conn:
        cur = conn.execute(
            "INSERT INTO rec (as_of, trade_date, symbol, name, ref_close, entry_low, entry_high, "
            "weight, stop, target1, status, closed_on) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (as_of, trade_date, sym, sym, 10.0, lo, hi, weight, 9.0, 11.0, status, closed_on),
        )
        conn.commit()
        return int(cur.lastrowid)


class TestComputeDailyPnl:
    def test_entry_day_uses_open_as_basis(self, store: Store):
        """建仓日：基准是开盘价（不是前一日收盘），避免把买不到的隔夜跳空算进来。"""
        _rec(store, "600000", "2026-12-11", "2026-12-14")
        _bar(store, "600000", "2026-12-14", o=10.0, c=10.5)   # 开盘在区间内 → 成交
        r = store.compute_daily_pnl("2026-12-14")
        assert r["positions"] == 1 and r["entries"] == 1
        assert r["day_ret"] == pytest.approx(0.5)           # 权重 0.1 × 5% = 0.5pp
        row = store.daily_pnl_series()["detail"][0]
        assert row["basis"] == 10.0 and row["is_entry"] == 1

    def test_unfilled_open_is_skipped(self, store: Store):
        """开盘高于买入区间上沿 → 没成交 → 不算持仓。"""
        _rec(store, "600000", "2026-12-11", "2026-12-14")
        _bar(store, "600000", "2026-12-14", o=10.5, c=10.9)  # 10.5 > 10.2
        r = store.compute_daily_pnl("2026-12-14")
        assert r["positions"] == 0 and r["skipped"]["unfilled"] == 1

    def test_holding_day_uses_prev_close(self, store: Store):
        """持有日：基准是前一日收盘。"""
        _rec(store, "600000", "2026-12-10", "2026-12-11")
        _bar(store, "600000", "2026-12-11", o=10.0, c=10.0)
        _bar(store, "600000", "2026-12-14", o=10.2, c=10.3)
        r = store.compute_daily_pnl("2026-12-14")
        assert r["positions"] == 1 and r["entries"] == 0
        assert r["day_ret"] == pytest.approx(0.3)           # 权重 0.1 × (10.3/10.0 − 1) = 0.3pp

    def test_closed_today_is_included_closed_earlier_is_not(self, store: Store):
        """止损/止盈当天仍持有 → 计入；更早平仓 → 不计入。"""
        a = _rec(store, "600000", "2026-12-10", "2026-12-11", status="stop", closed_on="2026-12-14")
        b = _rec(store, "600001", "2026-12-10", "2026-12-11", status="target", closed_on="2026-12-11")
        _bar(store, "600000", "2026-12-11", 10, 10); _bar(store, "600000", "2026-12-14", 9.0, 9.0)
        _bar(store, "600001", "2026-12-11", 10, 11); _bar(store, "600001", "2026-12-14", 11, 11)
        r = store.compute_daily_pnl("2026-12-14")
        assert r["positions"] == 1                           # 只有 a
        with store._conn() as conn:
            assert conn.execute("SELECT rec_id FROM daily_pnl WHERE date='2026-12-14'").fetchone()[0] == a
            assert b not in [x[0] for x in conn.execute("SELECT rec_id FROM daily_pnl")]

    def test_manual_close_is_excluded(self, store: Store):
        """手工清仓（status=closed）不是跟踪中的仓位。"""
        _rec(store, "600000", "2026-12-10", "2026-12-11", status="closed", closed_on="2026-12-14")
        _bar(store, "600000", "2026-12-14", 10, 11)
        assert store.compute_daily_pnl("2026-12-14")["positions"] == 0

    def test_idempotent_overwrites(self, store: Store):
        """重算同一天：先删后插，不会翻倍。"""
        _rec(store, "600000", "2026-12-10", "2026-12-11")
        _bar(store, "600000", "2026-12-11", 10, 10); _bar(store, "600000", "2026-12-14", 10, 10.2)
        store.compute_daily_pnl("2026-12-14")
        store.compute_daily_pnl("2026-12-14")
        with store._conn() as conn:
            assert conn.execute("SELECT COUNT(*) FROM daily_pnl WHERE date='2026-12-14'").fetchone()[0] == 1

    def test_cumulative_compounds(self, store: Store):
        """累计收益按日复利：+10% 再 +10% = +21%，再 −5% = +14.95%。"""
        rec = _rec(store, "600000", "2026-12-10", "2026-12-11", weight=1.0)
        _bar(store, "600000", "2026-12-11", 10, 11.0)       # 建仓日 +10%
        _bar(store, "600000", "2026-12-14", 11, 12.1)       # +10%
        store.compute_daily_pnl("2026-12-11")
        store.compute_daily_pnl("2026-12-14")
        rows = store.daily_pnl_series()["dates"]
        assert [r["cum_ret"] for r in rows] == pytest.approx([10.0, 21.0])
        # 15:30 的部分数据可以被 01:00 覆盖：改价后重算
        _bar(store, "600000", "2026-12-14", 11, 11.55)       # 改成 +5%
        store.compute_daily_pnl("2026-12-14")
        rows = store.daily_pnl_series()["dates"]
        assert rows[-1]["day_ret"] == pytest.approx(5.0)
        assert rows[-1]["cum_ret"] == pytest.approx(15.5)
        assert rec


class TestRunReviewNoLlm:
    def test_exec_date_writes_paper_tracking_without_llm(self, store: Store, monkeypatch: pytest.MonkeyPatch):
        """15:30 路径：按执行日复盘，只写数值，不碰 LLM。"""
        plan = {"as_of": "2026-12-11", "trade_date": "2026-12-14",
                "orders": [{"symbol": "600000", "name": "浦发", "entry_low": 9.8, "entry_high": 10.2,
                            "stop": 9.0, "target1": 11.0, "ref_close": 10.0, "weight": 0.1}]}
        Path("data/plans/2026-12-14.json").write_text(json.dumps(plan), encoding="utf-8")
        _bar(store, "600000", "2026-12-11", 10, 10)
        _bar(store, "600000", "2026-12-14", 10.0, 10.4)       # 开盘 10.0 成交，收 10.4 → +4%

        with store._conn() as conn:                           # daily.py 当天早上已记录的决策
            conn.execute("INSERT INTO paper_tracking (date,source,symbol,action,entry_price) "
                         "VALUES ('2026-12-11','rule','600000','buy',9.8)")
            conn.commit()
        _rec(store, "600000", "2026-12-11", "2026-12-14")

        # 任何 LLM 调用都会让测试失败
        def _boom(*a, **k):
            raise AssertionError("不应调用 LLM")
        monkeypatch.setattr("sequoia_x.recommend.llm_strategy.LLMStrategyEngine.generate_review", _boom)

        from scripts.evening_review import run_review

        res = run_review(store, exec_date="2026-12-14", no_llm=True)
        assert res["exec_date"] == "2026-12-14"
        assert res["pnl_summary"]["filled"] == 1
        with store._conn() as conn:
            row = conn.execute("SELECT ret_pct, exit_price FROM paper_tracking "
                               "WHERE date='2026-12-11' AND source='rule'").fetchone()
            assert row["ret_pct"] == pytest.approx(4.0) and row["exit_price"] == pytest.approx(10.4)
            assert conn.execute("SELECT COUNT(*) FROM llm_review").fetchone()[0] == 0
        assert res["daily_pnl"]["positions"] == 1

    def test_skips_when_bars_missing(self, store: Store):
        """执行日整日没行情 → 跳过，不写空复盘。"""
        Path("data/plans/2026-12-14.json").write_text(json.dumps(
            {"as_of": "2026-12-11", "trade_date": "2026-12-14", "orders": []}), encoding="utf-8")
        from scripts.evening_review import run_review

        res = run_review(store, exec_date="2026-12-14", no_llm=True)
        assert "行情尚未同步" in res["skipped"]
        with store._conn() as conn:
            assert conn.execute("SELECT COUNT(*) FROM daily_pnl").fetchone()[0] == 0


def test_close_settle_probe_skips_when_unpublished(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """数据源还没发布当天 K 线 → 探测后立即退出，不做 20 分钟的全量同步。"""
    import scripts.close_settle as cs

    synced = {"called": False}

    class _Store:
        def universe(self):
            return ["600000", "600001", "600002"]

        def _sina_code(self, s):
            return "sh" + s

        def is_trading_day(self, d):
            return True

        def sync_bars_sina(self, *a, **k):
            synced["called"] = True

    class _Df:
        def __init__(self): self.date = ["2026-12-14"]; self.empty = False

    import pandas as pd
    df = pd.DataFrame({"date": ["2026-12-14"]})   # 最新只到昨天
    import akshare as ak
    monkeypatch.setattr(ak, "stock_zh_a_hist_sina", lambda **k: df)

    from sequoia_x.core.config import get_settings
    st = get_settings()
    st.db_path = str(tmp_path / "t.db")
    monkeypatch.setattr(cs, "Store", lambda *a, **k: _Store())
    monkeypatch.setattr(cs, "get_settings", lambda: st)
    monkeypatch.setattr("sys.argv", ["close_settle.py", "--date", "2026-12-15"])

    assert cs.main() == 0
    assert synced["called"] is False
