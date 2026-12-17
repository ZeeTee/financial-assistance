"""阶段 4+5：假设验证生命周期 + 样本外评估与上线闸门。"""

from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

from sequoia_x.core.config import get_settings
from sequoia_x.recommend import factor_analytics as fa
from sequoia_x.recommend import oos, research
from sequoia_x.recommend.store import Store


def _weekdays(n, start="2026-01-05"):
    d = date.fromisoformat(start)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


DAYS = _weekdays(200)
AS_OF = DAYS[-1]
_CNT = [0]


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


def _scan(s, d, mask, n, regime="deep_bear", excess=1.0, ret=2.0):
    _CNT[0] += 1
    with s._conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO signal_scan (signal_date, symbol, signal_mask, strategies, "
            "n_signals, regime, ref_close, ret_5d, excess_5d, settled_horizon) "
            "VALUES (?,?,?,?,?,?,?,?,?,20)",
            (d, f"S{_CNT[0]}", mask, json.dumps(["x"]), n, regime,
             10.0, ret, excess))
        c.commit()


def _paper(s, d, src, dec, excess, ret=2.0, status="filled"):
    _CNT[0] += 1
    with s._conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO paper_outcome (signal_date, trade_date, source, symbol, "
            "decision, basis, entry_status, entry_price, ret_5d, excess_5d, settled_horizon) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,20)",
            (d, d, src, f"P{_CNT[0]}", dec,
             "executable" if src == "rule" else "signal", status, 10.0, ret, excess))
        c.commit()


class TestSplit:
    def test_is_before_oos_no_overlap(self, store):
        w = oos.split_windows(store, AS_OF)
        assert w["is_start"] < w["is_end"] < w["oos_start"] <= AS_OF

    def test_insufficient_days_returns_none(self, store):
        assert oos.split_windows(store, DAYS[5]) is None


class TestRegisteredTests:
    def test_count_monotonic_validated(self, store):
        oos_start = oos.split_windows(store, AS_OF)["oos_start"]
        for i in range(60):
            d = DAYS[-60 + i]
            _scan(store, d, fa.BIT["turtle"], 1, excess=1.0)
            _scan(store, d, fa.BIT["turtle"] | fa.BIT["rps"], 2, excess=0.0)
            _scan(store, d, fa.BIT["turtle"] | fa.BIT["rps"] | fa.BIT["htf"], 3, excess=-1.0)
        r = oos.test_signal_count_monotonic(store, AS_OF)
        assert r["verdict"] == "validated"

    def test_count_monotonic_rejected_when_increasing(self, store):
        for i in range(60):
            d = DAYS[-60 + i]
            _scan(store, d, fa.BIT["turtle"], 1, excess=-1.0)
            _scan(store, d, fa.BIT["turtle"] | fa.BIT["rps"], 2, excess=0.0)
            _scan(store, d, fa.BIT["turtle"] | fa.BIT["rps"] | fa.BIT["htf"], 3, excess=1.0)
        assert oos.test_signal_count_monotonic(store, AS_OF)["verdict"] == "rejected"

    def test_count_monotonic_inconclusive_small_n(self, store):
        _scan(store, DAYS[-1], fa.BIT["turtle"], 1, excess=1.0)
        assert oos.test_signal_count_monotonic(store, AS_OF)["verdict"] == "inconclusive"

    def test_regime_stability_validated(self, store):
        for i in range(220):
            _scan(store, DAYS[-60 + (i % 60)], fa.BIT["mean_revert"], 1,
                  regime="deep_bear", excess=1.5, ret=2.0)
        r = oos.test_factor_regime_stability(store, AS_OF)
        assert r["verdict"] == "validated"

    def test_regime_stability_rejected_when_deep_bear_negative(self, store):
        for i in range(220):
            _scan(store, DAYS[-60 + (i % 60)], fa.BIT["mean_revert"], 1,
                  regime="deep_bear", excess=-1.0, ret=-2.0)
        assert oos.test_factor_regime_stability(store, AS_OF)["verdict"] == "rejected"

    def test_event_vs_state_validated(self, store):
        for i in range(60):
            d = DAYS[-60 + i]
            _scan(store, d, fa.BIT["kdj_cross"], 1, excess=2.0)
            _scan(store, d, fa.BIT["turtle"], 1, excess=0.0)
        assert oos.test_event_vs_state(store, AS_OF)["verdict"] == "validated"


class TestLifecycle:
    def test_validate_pending_updates_status_not_config(self, store, monkeypatch):
        monkeypatch.setenv("FEISHU_WEBHOOK_URL", "http://example.invalid/hook")
        for i in range(60):
            d = DAYS[-60 + i]
            _scan(store, d, fa.BIT["turtle"], 1, excess=1.0)
            _scan(store, d, fa.BIT["turtle"] | fa.BIT["rps"], 2, excess=0.0)
            _scan(store, d, fa.BIT["turtle"] | fa.BIT["rps"] | fa.BIT["htf"], 3, excess=-1.0)
        hs = research.validate_hypotheses(
            [{"statement": "s", "evidence": "e", "validation_plan": "v",
              "test_key": "signal_count_monotonic"}], AS_OF)
        research.save_research_notes(store, AS_OF, hs)
        before = get_settings()
        gate_before, llm_before = before.market_gate_mode, before.llm_ranking_enabled
        done = oos.validate_pending(store, AS_OF)
        assert done[0]["verdict"] == "validated"
        note = research.latest_research_notes(store)[0]
        assert note["validation_status"] == "validated" and note["validation_json"]
        after = get_settings()
        assert after.market_gate_mode == gate_before          # 不改生产配置
        assert after.llm_ranking_enabled == llm_before

    def test_unknown_test_key_not_auto_validated(self, store):
        hs = research.validate_hypotheses(
            [{"statement": "s", "evidence": "e", "validation_plan": "v", "test_key": "bogus"}], AS_OF)
        assert hs[0]["test_key"] == ""
        research.save_research_notes(store, AS_OF, hs)
        assert oos.validate_pending(store, AS_OF) == []


class TestReport:
    def test_insufficient_when_no_paper(self, store):
        rep = oos.build_report(store, AS_OF)
        assert rep["recommendation"] == "insufficient_evidence"

    def test_enable_when_edge_and_discrimination_and_stability(self, store):
        a, b = DAYS[-45], DAYS[-15]
        for i in range(25):
            _paper(store, a, "llm", "keep", 3.0)
            _paper(store, b, "llm", "keep", 3.0)
        for i in range(20):
            _paper(store, a, "rule", "buy", 1.0)
        for i in range(10):
            _paper(store, a, "llm", "reject", -1.0)
        rep = oos.build_report(store, AS_OF)
        assert rep["recommendation"] == "enable_llm_enhanced"
        assert rep["edge_pp"] == pytest.approx(2.0, abs=0.01)
        assert rep["discrimination_pp"] == pytest.approx(4.0, abs=0.01)

    def test_disable_when_llm_worse(self, store):
        a, b = DAYS[-45], DAYS[-15]
        for i in range(25):
            _paper(store, a, "llm", "keep", -1.0)
            _paper(store, b, "llm", "keep", -1.0)
        for i in range(20):
            _paper(store, a, "rule", "buy", 1.0)
        rep = oos.build_report(store, AS_OF)
        assert rep["recommendation"] == "disable_llm_enhanced"

    def test_stress_deducts_extra_fee(self, store):
        for i in range(10):
            _paper(store, DAYS[-10], "rule", "buy", 1.0, ret=1.0)
        _paper(store, DAYS[-10], "rule", "buy", 1.0, ret=1.0, status="gap_up")
        st = oos.cost_fill_stress(store, AS_OF, oos.split_windows(store, AS_OF)["oos_start"])
        assert st["orders"] == 11 and st["filled"] == 10
        assert st["stressed_ret"] == pytest.approx(st["mean_ret"] - 0.2, abs=0.01)
        assert st["blocked"]["gap_up"] == 1

    def test_save_and_latest(self, store):
        rep = oos.build_report(store, AS_OF)
        oos.save_report(store, AS_OF, rep)
        assert oos.latest_report(store)["as_of"] == AS_OF
