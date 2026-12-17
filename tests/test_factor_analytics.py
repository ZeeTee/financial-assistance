"""阶段 3：历史因子统计与 LLM 研究假设（方案 §8）。"""

from __future__ import annotations

import json
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sequoia_x.recommend import factor_analytics as fa
from sequoia_x.recommend import research
from sequoia_x.recommend.store import Store


def _weekdays(n, start="2026-01-05"):
    d = date.fromisoformat(start)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


DAYS = _weekdays(70)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = Store(str(tmp_path / "t.db"), boards_cfg={})
    with s._conn() as c:
        c.executemany("INSERT OR REPLACE INTO trade_calendar (date,is_open) VALUES (?,1)",
                      [(d,) for d in DAYS])
        c.commit()
    s._cal = None
    return s


def _scan_row(d, sym, mask, n, regime="bull", ret5=1.0, ret10=2.0, ret20=3.0,
              exc5=0.5, mae=-1.0, settled=20):
    return (d, sym, mask, json.dumps([s for s in fa.STRATEGIES if mask & fa.BIT[s]]),
            n, regime, 10.0, ret5, ret10, ret20, exc5, exc5, exc5, mae, settled)


def _insert(s, rows):
    with s._conn() as c:
        c.executemany(
            "INSERT OR REPLACE INTO signal_scan (signal_date, symbol, signal_mask, strategies, "
            "n_signals, regime, ref_close, ret_5d, ret_10d, ret_20d, excess_5d, excess_10d, "
            "excess_20d, mae_5d, settled_horizon) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        c.commit()


class TestFactorStats:
    def test_single_factor_grouping(self, store):
        rows = [_scan_row(DAYS[i], f"60000{i}", fa.BIT["turtle"], 1, ret5=1.0 + i) for i in range(6)]
        _insert(store, rows)
        stats = fa.calculate_factor_stats(store, DAYS[-1], windows=(100,), horizons=(5,))
        t = [x for x in stats if x["factor"] == "turtle"][0]
        assert t["sample_count"] == 6
        assert t["metrics"]["mean_ret"] == pytest.approx(np.mean([1.0 + i for i in range(6)]), abs=0.01)

    def test_pair_intersection_requires_both(self, store):
        both = fa.BIT["turtle"] | fa.BIT["rps"]
        _insert(store, [
            _scan_row(DAYS[0], "A", both, 2),
            _scan_row(DAYS[1], "B", fa.BIT["turtle"], 1),   # 只有 turtle，不算交集
        ])
        stats = fa.calculate_factor_stats(store, DAYS[-1], windows=(100,), horizons=(5,))
        pair = [x for x in stats if x["factor"] == "turtle+rps"]
        assert pair and pair[0]["sample_count"] == 1
        single = [x for x in stats if x["factor"] == "turtle"][0]
        assert single["sample_count"] == 2

    def test_count_buckets_and_regime(self, store):
        _insert(store, [
            _scan_row(DAYS[0], "A", fa.BIT["turtle"], 1, regime="bull"),
            _scan_row(DAYS[1], "B", fa.BIT["turtle"] | fa.BIT["rps"], 2, regime="bear"),
            _scan_row(DAYS[2], "C", fa.BIT["turtle"] | fa.BIT["rps"] | fa.BIT["htf"], 3, regime="bull"),
        ])
        stats = fa.calculate_factor_stats(store, DAYS[-1], windows=(100,), horizons=(5,))
        by = {x["factor"]: x for x in stats}
        assert by["count=1"]["sample_count"] == 1
        assert by["count=2"]["sample_count"] == 1
        assert by["count>=3"]["sample_count"] == 1
        assert by["regime:bull"]["sample_count"] == 2
        assert by["turtle@bull"]["sample_count"] == 2
        assert by["turtle@bear"]["sample_count"] == 1

    def test_immature_samples_excluded(self, store):
        """ret 为 NULL（未成熟）的行不能进统计。"""
        _insert(store, [
            _scan_row(DAYS[0], "A", fa.BIT["turtle"], 1, ret5=1.0),
            (DAYS[1], "B", fa.BIT["turtle"], json.dumps(["turtle"]), 1, "bull", 10.0,
             None, None, None, None, None, None, None, 0),
        ])
        stats = fa.calculate_factor_stats(store, DAYS[-1], windows=(100,), horizons=(5,))
        t = [x for x in stats if x["factor"] == "turtle"][0]
        assert t["sample_count"] == 1

    def test_window_filters_old_samples(self, store):
        _insert(store, [
            _scan_row(DAYS[0], "A", fa.BIT["turtle"], 1),     # 40 天前
            _scan_row(DAYS[-1], "B", fa.BIT["turtle"], 1),    # 今天
        ])
        stats = fa.calculate_factor_stats(store, DAYS[-1], windows=(5,), horizons=(5,))
        t = [x for x in stats if x["factor"] == "turtle"][0]
        assert t["sample_count"] == 1

    def test_min_sample_flag_and_ci(self, store):
        _insert(store, [_scan_row(DAYS[i], f"S{i}", fa.BIT["turtle"], 1, ret5=1.0) for i in range(10)])
        stats = fa.calculate_factor_stats(store, DAYS[-1], windows=(100,), horizons=(5,), min_samples=50)
        t = [x for x in stats if x["factor"] == "turtle"][0]
        assert t["metrics"]["low_sample"] is True
        assert t["metrics"]["ci95"][0] <= t["metrics"]["mean_ret"] <= t["metrics"]["ci95"][1]

    def test_snapshot_roundtrip_and_summary_filters_low_sample(self, store):
        _insert(store, [_scan_row(DAYS[i], f"S{i}", fa.BIT["turtle"], 1) for i in range(60)])
        stats = fa.calculate_factor_stats(store, DAYS[-1], windows=(100,), horizons=(5,), min_samples=50)
        fa.save_factor_snapshot(store, DAYS[-1], stats)
        summ = fa.latest_factor_summary(store, horizon=5, window=100)
        assert "turtle" in summ["factors"] and summ["factors"]["turtle"]["n"] == 60


class TestSettleMaturity:
    def test_settle_only_uses_matured_close(self, store):
        with store._conn() as c:
            for i, d in enumerate(DAYS):
                c.execute("INSERT OR REPLACE INTO stock_daily (symbol,date,open,high,low,close,volume,turnover) "
                          "VALUES ('600000',?,?,?, ?,?,?,?)", (d, 10, 11, 9, 10 + i * 0.1, 1, 1))
            c.commit()
        _insert(store, [(DAYS[0], "600000", fa.BIT["turtle"], json.dumps(["turtle"]), 1,
                         "bull", 10.0, None, None, None, None, None, None, None, 0)])
        # 只到第 5 个交易日：只能结算 5d，不能碰 10/20
        fa.settle_signal_scan(store, DAYS[5], lookback=80)
        with store._conn() as c:
            r = dict(c.execute("SELECT * FROM signal_scan").fetchone())
        assert r["ret_5d"] == pytest.approx((10.5 / 10.0 - 1) * 100, abs=0.01)
        assert r["ret_10d"] is None and r["ret_20d"] is None
        assert r["settled_horizon"] == 5


class TestScan:
    def _fake_engine(self):
        close = pd.DataFrame({s: [10.0 + i * 0.1 for i in range(len(DAYS))] for s in ("A", "B")},
                             index=DAYS)
        low = close * 0.99
        hits = pd.DataFrame({"symbol": ["A", "B"], "close": [10.0, 10.0],
                             "hit_turtle": [1, 1], "hit_rps": [0, 1]})
        return SimpleNamespace(bars={"close": close, "low": low},
                               snapshot=lambda d: SimpleNamespace(frame=hits))

    def test_scan_respects_maturity(self, store):
        eng = self._fake_engine()
        n = fa.scan_signal_outcomes(store, eng, [DAYS[0], DAYS[8]], as_of=DAYS[10])
        assert n == 4
        with store._conn() as c:
            early = dict(c.execute("SELECT * FROM signal_scan WHERE signal_date=? AND symbol='A'",
                                   (DAYS[0],)).fetchone())
            late = dict(c.execute("SELECT * FROM signal_scan WHERE signal_date=? AND symbol='A'",
                                  (DAYS[8],)).fetchone())
        assert early["ret_5d"] is not None and early["ret_10d"] is not None
        assert early["ret_20d"] is None            # 20 日还没到
        assert late["ret_5d"] is None              # 8+5=13 > 10，未成熟
        assert late["signal_mask"] == fa.BIT["turtle"]

    def test_scan_mask_encodes_combinations(self, store):
        eng = self._fake_engine()
        fa.scan_signal_outcomes(store, eng, [DAYS[0]], as_of=DAYS[30])
        with store._conn() as c:
            b = dict(c.execute("SELECT * FROM signal_scan WHERE symbol='B'").fetchone())
        assert b["signal_mask"] == (fa.BIT["turtle"] | fa.BIT["rps"])
        assert b["n_signals"] == 2


class TestResearchHypotheses:
    def test_validate_limits_to_three_and_numbers(self):
        raw = [{"statement": f"s{i}", "evidence": "e", "validation_plan": "v"} for i in range(5)]
        out = research.validate_hypotheses(raw, "2026-12-16")
        assert len(out) == 3
        assert out[0]["note_id"] == "HYP-20261216-001"

    def test_validate_drops_incomplete(self):
        raw = [{"statement": "only"}, {"statement": "s", "evidence": "e", "validation_plan": "v"}]
        out = research.validate_hypotheses(raw, "2026-12-16")
        assert len(out) == 1

    def test_save_and_latest(self, store):
        hs = research.validate_hypotheses(
            [{"statement": "s", "evidence": "e", "validation_plan": "v"}], "2026-12-16")
        assert research.save_research_notes(store, "2026-12-16", hs) == 1
        notes = research.latest_research_notes(store)
        assert notes[0]["note_id"] == "HYP-20261216-001" and notes[0]["status"] == "proposed"

    def test_llm_failure_degrades_to_empty(self):
        class Boom:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kw):
                        raise RuntimeError("down")
        assert research.analyze_factor_performance(Boom(), "m", {}, {}) == []
