"""阶段 2：纸上跟踪多周期收益与归因（方案 §7）。

覆盖：
- 可执行口径（rule）：开盘价须在买入区间内，一字涨停买不进，未成交不记收益；
- 信号研究口径（llm）：全部 keep/watch/reject 按开盘价假设买入，用于归因；
- 多周期结算只用已成熟窗口（绝不看未来）；settled_horizon 只增不减；
- 费用只扣可执行组；超额按同期基准（指数开盘 → 同 horizon 收盘）；
- MAE/MFE 按窗口区分（5 日与 20 日不同）。
"""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from sequoia_x.recommend.store import Store


def _weekdays(n: int, start: str = "2026-01-05") -> list[str]:
    d = date.fromisoformat(start)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


DAYS = _weekdays(30)
T0 = DAYS[0]


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = Store(str(tmp_path / "t.db"), boards_cfg={})
    with s._conn() as c:
        c.executemany("INSERT OR REPLACE INTO trade_calendar (date,is_open) VALUES (?,1)", [(d,) for d in DAYS])
        c.commit()
    s._cal = None
    return s


SET = SimpleNamespace(commission=0.00025, stamp_tax=0.0005, slippage=0.001, boards="main")
FEES = (2 * 0.00025 + 0.0005 + 2 * 0.001) * 100     # 0.3%


def _bars(s, sym, *, open_px=10.0, closes=None, low=None, high=None):
    closes = closes or [10.0 + i * 0.1 for i in range(len(DAYS))]
    with s._conn() as c:
        for i, d in enumerate(DAYS):
            cl = closes[i]
            c.execute(
                "INSERT OR REPLACE INTO stock_daily (symbol,date,open,high,low,close,volume,turnover) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (sym, d, open_px if i == 0 else cl, high if high else cl * 1.01,
                 low if low else cl * 0.99, cl, 1000, 1e8),
            )
        c.commit()


def _index(s, *, open_px=100.0):
    with s._conn() as c:
        for i, d in enumerate(DAYS):
            c.execute(
                "INSERT OR REPLACE INTO index_daily (symbol,date,open,high,low,close,volume) "
                "VALUES ('sh.000300',?,?,?,?,?,?)",
                (d, open_px if i == 0 else 100 + i, 0, 0, 100 + i, 0),
            )
        c.commit()


def _rule_plan(sym="600000", lo=9.8, hi=10.2, ref=10.0):
    return {"as_of": "2026-01-02", "trade_date": T0, "orders": [
        {"symbol": sym, "name": "测试", "entry_low": lo, "entry_high": hi,
         "ref_close": ref, "score": 2.5, "stop": 9.0, "target1": 11.0, "weight": 0.1},
    ]}


def _decisions(*items):
    return [{"symbol": s, "decision": d, "rank": i + 1, "name": s,
             "ref_close": 10.0, "rule_score": 2.0} for i, (s, d) in enumerate(items)]


def _row(s, sym, source):
    with s._conn() as c:
        r = c.execute("SELECT * FROM paper_outcome WHERE symbol=? AND source=?",
                      (sym, source)).fetchone()
        return dict(r) if r else None


class TestSeed:
    def test_rule_filled_when_open_in_range(self, store):
        _bars(store, "600000", open_px=10.0)
        assert store.seed_paper_outcomes("2026-01-02", T0, _rule_plan(), settings=SET) == 1
        r = _row(store, "600000", "rule")
        assert r["entry_status"] == "filled" and r["entry_price"] == 10.0
        assert r["basis"] == "executable" and r["decision"] == "buy"
        assert r["fees_pct"] == pytest.approx(FEES)

    def test_rule_gap_up_is_unfilled(self, store):
        """开盘高于买入区间上沿 → 买不到，不能假装成交。"""
        _bars(store, "600000", open_px=11.0)
        store.seed_paper_outcomes("2026-01-02", T0, _rule_plan(), settings=SET)
        r = _row(store, "600000", "rule")
        assert r["entry_status"] == "gap_up" and r["entry_price"] is None

    def test_rule_one_word_limit_up_cannot_buy(self, store):
        _bars(store, "600000", open_px=10.0, high=10.0, low=10.0)
        with store._conn() as c:   # 前一日收盘 9.0 → 今日一字涨停
            c.execute("INSERT OR REPLACE INTO stock_daily (symbol,date,open,high,low,close,volume,turnover) "
                      "VALUES ('600000','2026-01-02',9.0,9.0,9.0,9.0,1,1)")
            c.commit()
        store.seed_paper_outcomes("2026-01-02", T0, _rule_plan(lo=9.8, hi=10.2), settings=SET)
        assert _row(store, "600000", "rule")["entry_status"] == "limit_up"

    def test_llm_tracks_all_decisions_signal_basis(self, store):
        """LLM 组按信号研究口径：不管区间，按开盘价假设买入。"""
        _bars(store, "600001", open_px=11.0)
        store.seed_paper_outcomes(
            "2026-01-02", T0, {"orders": []},
            decisions=_decisions(("600001", "reject"), ("600002", "watch"), ("600003", "keep")),
            settings=SET)
        r = _row(store, "600001", "llm")
        assert r["decision"] == "reject" and r["entry_status"] == "filled"
        assert r["entry_price"] == 11.0 and r["basis"] == "signal"
        assert r["fees_pct"] == 0.0          # 信号研究口径不扣费

    def test_missing_bar_marks_no_data(self, store):
        store.seed_paper_outcomes("2026-01-02", T0, _rule_plan(sym="999999"), settings=SET)
        assert _row(store, "999999", "rule")["entry_status"] == "no_data"

    def test_reseed_is_idempotent(self, store):
        _bars(store, "600000")
        for _ in range(3):
            store.seed_paper_outcomes("2026-01-02", T0, _rule_plan(), settings=SET)
        with store._conn() as c:
            assert c.execute("SELECT COUNT(*) FROM paper_outcome").fetchone()[0] == 1


class TestSettle:
    def _seed(self, store):
        _bars(store, "600000", open_px=10.0, closes=[10.0 + i * 0.1 for i in range(len(DAYS))])
        _index(store)
        store.seed_paper_outcomes("2026-01-02", T0, _rule_plan(), settings=SET)

    def test_only_matured_horizon_is_settled(self, store):
        """执行日当天只能算 T+1，不能提前用未来数据。"""
        self._seed(store)
        store.settle_paper_outcomes(T0)
        r = _row(store, "600000", "rule")
        assert r["settled_horizon"] == 1
        assert r["ret_1d"] == pytest.approx(-FEES, abs=0.01)   # 收盘=开盘 → 只亏费用
        assert r["ret_5d"] is None and r["ret_20d"] is None

    def test_later_settle_fills_more_horizons(self, store):
        self._seed(store)
        store.settle_paper_outcomes(T0)
        store.settle_paper_outcomes(DAYS[4])
        r = _row(store, "600000", "rule")
        assert r["settled_horizon"] == 5
        # 第 5 个交易日收盘 10.4，费用 0.3%
        assert r["ret_5d"] == pytest.approx((10.4 / 10.0 - 1) * 100 - FEES, abs=0.01)

    def test_excess_uses_benchmark_from_entry(self, store):
        self._seed(store)
        store.settle_paper_outcomes(DAYS[4])
        r = _row(store, "600000", "rule")
        bench = (104.0 / 100.0 - 1) * 100          # 指数第 5 日收盘 104 / 开盘 100
        assert r["excess_5d"] == pytest.approx(r["ret_5d"] - bench, abs=0.01)

    def test_mae_mfe_are_window_specific(self, store):
        self._seed(store)
        store.settle_paper_outcomes(DAYS[19])
        r = _row(store, "600000", "rule")
        assert r["settled_horizon"] == 20
        assert r["mae_5d"] is not None and r["mae"] is not None
        assert r["mae"] <= r["mae_5d"]           # 20 日窗口的不利波动只会更深
        assert r["mfe"] >= r["mfe_5d"]

    def test_settled_horizon_never_shrinks(self, store):
        self._seed(store)
        store.settle_paper_outcomes(DAYS[19])
        store.settle_paper_outcomes(T0)          # 回退 as_of 不能抹掉已结算结果
        assert _row(store, "600000", "rule")["settled_horizon"] == 20

    def test_unfilled_rows_are_marked_but_get_no_return(self, store):
        _bars(store, "600000", open_px=11.0)     # gap_up
        _index(store)
        store.seed_paper_outcomes("2026-01-02", T0, _rule_plan(), settings=SET)
        store.settle_paper_outcomes(DAYS[19])
        r = _row(store, "600000", "rule")
        assert r["entry_status"] == "gap_up"
        assert r["ret_5d"] is None and r["settled_horizon"] == 20


class TestStats:
    def _setup(self, store):
        _bars(store, "600000", open_px=10.0, closes=[10.0 + i * 0.1 for i in range(len(DAYS))])
        _index(store)
        store.seed_paper_outcomes("2026-01-02", T0, _rule_plan(), settings=SET)
        store.settle_paper_outcomes(DAYS[4])
        return store.paper_outcome_stats(horizon=5)

    def test_groups_and_fill_rate(self, store):
        st = self._setup(store)
        rule = [g for g in st["groups"] if g["source"] == "rule"][0]
        assert rule["n"] == 1 and rule["fill_rate"] == 100.0
        assert rule["win_rate"] == 100.0
        assert rule["avg_ret"] == pytest.approx((10.4 / 10.0 - 1) * 100 - FEES, abs=0.01)

    def test_horizon_must_be_supported(self, store):
        assert store.paper_outcome_stats(horizon=5)["horizon"] == 5

    def test_empty_stats_is_empty_list(self, store):
        assert store.paper_outcome_stats(horizon=5)["groups"] == []
