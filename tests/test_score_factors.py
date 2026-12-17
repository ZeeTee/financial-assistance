"""评分加减分项验证 + 实验样本外接线（任务书 §9 / §10.2）。"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from sequoia_x.recommend.store import Store
from sequoia_x.strategy import score_factors as sf
from sequoia_x.strategy import validation


def _weekdays(n, start="2026-01-05"):
    d = date.fromisoformat(start)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


DAYS = _weekdays(40)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "http://example.invalid/hook")
    s = Store(str(tmp_path / "t.db"), boards_cfg={})
    with s._conn() as c:
        c.executemany("INSERT OR REPLACE INTO trade_calendar (date,is_open) VALUES (?,1)",
                      [(d,) for d in DAYS])
        c.commit()
    s._cal = None
    return s


def _seed(store, days=None):
    """构造：未来超额随 dist_high60 单调上升；低价股未来更差。"""
    with store._conn() as c:
        for d in (days or DAYS):
            for j in range(40):
                dist = -0.15 + j * 0.004
                excess = -1.0 + (dist + 0.15) * 20.0
                ret = excess + 1.0
                c.execute(
                    "INSERT OR REPLACE INTO signal_universe (signal_date, symbol, signal_mask, "
                    "ref_close, close, dist_high60, vol_ratio, turnover_amt, pct20, amp, atr_pct, "
                    "ret_5d, ret_10d, ret_20d, excess_5d, excess_10d, excess_20d) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (d, f"S{j}", 0, 10.0,
                     1.5 if j == 0 else 10.0 + j,          # 低价股
                     dist, 1.0 + (j % 3) * 1.0,            # 1.0/2.0/3.0
                     0.5e8 + j * 0.1e8, -0.2 + j * 0.01,
                     0.05 + (j % 5) * 0.03, 0.02 + (j % 6) * 0.01,
                     ret, ret, ret, excess, excess, excess))
        c.commit()


class TestFactorBuckets:
    def test_dist_high60_monotonic_and_verdict(self, store):
        _seed(store)
        stats = sf.compute_score_factor_stats(store, DAYS[-1], windows=(60,), horizon=5)
        rows = [r for r in stats if r["factor"] == "dist_high60"]
        assert len(rows) == 4 and sum(r["n"] for r in rows) > 0
        by = {r["bucket"]: r for r in rows}
        assert by["<-10%"]["mean_excess"] < by[">=0"]["mean_excess"]
        assert rows[0]["verdict"] == "有效（正向）"
        assert rows[0]["ic"] is not None and rows[0]["ic"] > 0.5

    def test_amp_reverse_direction(self, store):
        _seed(store)
        stats = sf.compute_score_factor_stats(store, DAYS[-1], windows=(60,), horizon=5)
        # 本合成数据里 amp 与收益无单调关系 → 不应判为有效
        verdict = [r["verdict"] for r in stats if r["factor"] == "amp"][0]
        assert verdict in ("无区分度", "方向不一致", "无单调性")

    def test_quantile_factor(self, store):
        _seed(store)
        stats = sf.compute_score_factor_stats(store, DAYS[-1], windows=(60,), horizon=5)
        buckets = {r["bucket"] for r in stats if r["factor"] == "atr_pct"}
        assert buckets == {f"Q{i}" for i in range(1, 6)}


class TestRuleStats:
    def test_near_high_rule_kept(self, store):
        _seed(store)
        stats = sf.compute_score_factor_stats(store, DAYS[-1], windows=(60,), horizon=5)
        r = [x for x in stats if x["factor"] == "rule:near_high"][0]
        assert r["verdict"] == "保留" and r["mean_excess"] > 0
        assert 0 < r["share"] < 100

    def test_low_price_rule_kept(self, store):
        """低价股（<2 元）未来更差 → 减分规则方向正确。"""
        _seed(store)
        stats = sf.compute_score_factor_stats(store, DAYS[-1], windows=(60,), horizon=5)
        r = [x for x in stats if x["factor"] == "rule:low_price"][0]
        assert r["mean_excess"] < 0 and r["verdict"] == "保留"

    def test_all_eight_rules_present(self, store):
        _seed(store)
        stats = sf.compute_score_factor_stats(store, DAYS[-1], windows=(60,), horizon=5)
        keys = {x["factor"] for x in stats if x["factor"].startswith("rule:")}
        assert len(keys) == len(sf.RULES) == 8


class TestPersistence:
    def test_save_and_latest_splits_rules(self, store):
        _seed(store)
        stats = sf.compute_score_factor_stats(store, DAYS[-1], windows=(60,), horizon=5)
        assert sf.save_score_factor_stats(store, DAYS[-1], stats) == len(stats)
        d = sf.latest_score_factor_stats(store, window=60, horizon=5)
        assert d["as_of"] == DAYS[-1]
        assert len(d["rules"]) == 8 and len(d["factors"]) >= 6
        assert all(r["key"] for r in d["rules"])


class _FakeRunner:
    calls: list = []

    def __init__(self, store, engine, settings, start, end, initial_cash=None):
        self.store, self.engine, self.settings = store, engine, settings
        self.start, self.end = start, end
        self.initial_cash = initial_cash
        self.__class__.calls.append((start, end, settings.slippage))

    def run_portfolio(self, strategies, weights=None, progress=None):
        return {"summary": {"total_return_pct": 1.0, "max_drawdown_pct": -2.0,
                            "sharpe": 0.5, "trades": 3}}


class TestValidationWiring:
    def test_runs_is_oos_rolling_and_stress(self, store):
        _FakeRunner.calls = []
        from sequoia_x.core.config import get_settings

        runner = _FakeRunner(store, object(), get_settings(), DAYS[0], DAYS[-1], 100000)
        _FakeRunner.calls = []            # 构造 runner 本身也会记录一次
        out = validation.run_validation(runner, ["rps"], rolling_n=3)
        assert set(out) >= {"is", "oos", "rolling", "cost_stress"}
        assert len(out["rolling"]) == 3
        assert len(_FakeRunner.calls) == 6           # IS + OOS + 3 滚动 + 成本压力
        assert out["cost_stress"]["stress_model"]["slippage_x"] == 2

    def test_manager_run_attaches_validation(self, store, monkeypatch, tmp_path):
        from sequoia_x.strategy import experiments as ex

        _FakeRunner.calls = []
        monkeypatch.setattr(ex, "ExperimentRunner", _FakeRunner)
        monkeypatch.setattr("sequoia_x.strategy.validation._run",
                            lambda runner, strategies, weights, start, end, settings=None:
                            {"total_return_pct": 1.0, "max_drawdown_pct": -1.0, "sharpe": 0.2})

        class _FakeRunner2(_FakeRunner):
            def run_single(self, sid):
                return {"type": "single", "strategy_id": sid, "standalone": {"n_days": 0},
                        "portfolio": {"total_return_pct": 1.0},
                        "equity": pd.DataFrame(), "trades": pd.DataFrame(), "plans": {}}

        monkeypatch.setattr(ex, "ExperimentRunner", _FakeRunner2)
        from types import SimpleNamespace

        from sequoia_x.strategy.builtin import BreakoutQualityStrategy

        eng = SimpleNamespace(strategy_params={}, extra_strategies=[BreakoutQualityStrategy()])
        mgr = ex.ExperimentManager(store)
        monkeypatch.setattr(mgr, "engine", lambda start, extra=None: eng)
        spec = ex.ExperimentSpec("t", "single", DAYS[0], DAYS[-1], strategy_id="breakout_quality",
                                 params={"breakout_period": 20, "validation": True, "rolling_n": 3})
        exp_id = mgr.create(spec)
        res = mgr.run(exp_id)
        assert res["status"] == "COMPLETED", res
        # 实验选项不能混进策略参数（否则 validate_params 报未知参数、命中被吞）
        assert eng.strategy_params["breakout_quality"] == {"breakout_period": 20}
        rows = mgr.metrics(exp_id)
        assert any(r["portfolio_name"] == "is" for r in rows)
        assert any(r["portfolio_name"] == "oos" for r in rows)


class TestSingleReportValidation:
    def test_single_report_includes_stability(self):
        from sequoia_x.strategy.report import build_markdown

        exp = {"experiment_id": "EXP-1", "experiment_name": "单策略", "initial_cash": 100000,
               "benchmark": "sh.000300", "code_commit": "abc", "data_snapshot": "2026-12-16",
               "cost_model_json": "{}", "portfolio_mode": "signal_enhance"}
        spec = type("S", (), {"start": DAYS[0], "end": DAYS[-1], "strategy_id": "breakout_quality"})()
        result = {"type": "single", "portfolio": {"total_return_pct": 3.2, "trades": 12},
                  "standalone": {"n_days": 0, "note": "研究策略暂无快照位"},
                  "validation": {"is": {"total_return_pct": 2.0, "max_drawdown_pct": -3.0, "sharpe": 0.8},
                                 "oos": {"total_return_pct": 1.2, "max_drawdown_pct": -2.0, "sharpe": 0.5},
                                 "cost_stress": {"total_return_pct": 0.9, "max_drawdown_pct": -2.2, "sharpe": 0.4},
                                 "rolling": [{"total_return_pct": 1.0}, {"total_return_pct": -0.5}]}}
        md = build_markdown(exp, spec, result)
        assert "稳定性与压力" in md
        assert "OOS（样本外）" in md and "成本×2" in md and "滚动2" in md
        assert "+2.00%" in md
