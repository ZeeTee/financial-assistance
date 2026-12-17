"""实验/指标/报告单元测试（任务书 §18.3/§18.4/§18.5）。不跑真实回测。"""

from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

from sequoia_x.recommend import factor_analytics as fa
from sequoia_x.recommend.store import Store
from sequoia_x.strategy import analytics, validation
from sequoia_x.strategy.experiments import ExperimentManager, ExperimentSpec
from sequoia_x.strategy.parameter_search import generate_grid
from sequoia_x.strategy.report import build_markdown, write_report


def _weekdays(n, start="2026-01-05"):
    d = date.fromisoformat(start)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


DAYS = _weekdays(30)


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


def _seed_signals(store):
    both = fa.BIT["turtle"] | fa.BIT["rps"]
    with store._conn() as c:
        for i, d in enumerate(DAYS[:6]):
            c.execute("INSERT OR REPLACE INTO signal_scan (signal_date, symbol, signal_mask, "
                      "strategies, n_signals, regime, ref_close, ret_5d, excess_5d, settled_horizon) "
                      "VALUES (?,?,?,?,?,?,?,?,?,20)",
                      (d, f"A{i}", fa.BIT["turtle"], '["turtle"]', 1, "bull", 10, 1.0, 0.5))
            c.execute("INSERT OR REPLACE INTO signal_scan (signal_date, symbol, signal_mask, "
                      "strategies, n_signals, regime, ref_close, ret_5d, excess_5d, settled_horizon) "
                      "VALUES (?,?,?,?,?,?,?,?,?,20)",
                      (d, f"B{i}", both, '["turtle","rps"]', 2, "bull", 10, 2.0, 1.0))
        # 全市场快照：每天 20 只，前 5 只命中 turtle
        for d in DAYS[:6]:
            for j in range(20):
                mask = fa.BIT["turtle"] if j < 5 else 0
                c.execute("INSERT OR REPLACE INTO signal_universe (signal_date, symbol, "
                          "signal_mask, ref_close, ret_5d, ret_10d, ret_20d) VALUES (?,?,?,?,?,?,?)",
                          (d, f"S{j}", mask, 10.0, 1.0 + j * 0.1, 2.0, 3.0))
        c.commit()


class TestAnalytics:
    def test_overlap_jaccard(self, store):
        _seed_signals(store)
        ov = analytics.overlap_metrics(store, ["turtle", "rps"], DAYS[0], DAYS[-1])
        pair = ov["pairs"][0]
        # turtle 命中 6(A)+6(B)=12，rps 命中 6(B)，交集 6
        assert pair["a_n"] == 12 and pair["b_n"] == 6 and pair["both"] == 6
        assert pair["jaccard"] == pytest.approx(6 / 12, abs=0.001)

    def test_standalone_ic_and_lift(self, store):
        _seed_signals(store)
        m = analytics.standalone_signal_metrics(store, "turtle", DAYS[0], DAYS[-1], min_obs=10)
        assert m["n_days"] == 6 and m["hit_count_5d"] == 30
        assert m["hit_mean_ret_5d"] is not None and m["nonhit_mean_ret_5d"] is not None
        assert m["lift_5d"] == pytest.approx(m["hit_mean_ret_5d"] - m["nonhit_mean_ret_5d"], abs=0.01)
        assert m["ic_5d"] is not None and -1 <= m["ic_5d"] <= 1

    def test_unknown_signal(self, store):
        m = analytics.standalone_signal_metrics(store, "nope", DAYS[0], DAYS[-1])
        assert m["n_days"] == 0 and m.get("note")

    def test_compare_metrics_drawdown_improvement(self):
        base = {"total_return_pct": 5.0, "max_drawdown_pct": -10.0, "sharpe": 1.0}
        exp = {"total_return_pct": 8.0, "max_drawdown_pct": -7.0, "sharpe": 1.3}
        c = analytics.compare_metrics(base, exp, keys=["total_return_pct", "max_drawdown_pct", "sharpe"])
        assert c["incremental_return_pp"] == pytest.approx(3.0)
        assert c["drawdown_improvement_pp"] == pytest.approx(3.0)
        assert c["incremental_sharpe"] == pytest.approx(0.3)
        assert c["metrics"]["max_drawdown_pct"]["delta"] == pytest.approx(3.0)


class TestParameterGrid:
    def test_cartesian(self):
        combos = generate_grid({"a": [1, 2], "b": [3, 4]}, max_combos=10)
        assert len(combos) == 4 and {"a": 1, "b": 3} in combos

    def test_limit_enforced(self):
        with pytest.raises(ValueError):
            generate_grid({"a": [1, 2, 3], "b": [4, 5, 6]}, max_combos=5)

    def test_empty(self):
        assert generate_grid({}) == []


class TestValidation:
    def test_time_split_ordered_no_overlap(self, store):
        (is_s, is_e), (oos_s, oos_e) = validation.time_split(store, DAYS[0], DAYS[-1])
        assert is_s == DAYS[0] and is_e < oos_s and oos_e == DAYS[-1]

    def test_rolling_windows_cover_range(self, store):
        ws = validation.rolling_windows(store, DAYS[0], DAYS[-1], 3)
        assert len(ws) == 3 and ws[0][0] == DAYS[0] and ws[-1][1] == DAYS[-1]


class TestReport:
    def _result(self):
        return {
            "type": "incremental", "added": "breakout_quality",
            "baseline_summary": {"total_return_pct": 5.0, "max_drawdown_pct": -10.0, "sharpe": 1.0},
            "experiment_summary": {"total_return_pct": 8.0, "max_drawdown_pct": -7.0, "sharpe": 1.3},
            "comparison": analytics.compare_metrics(
                {"total_return_pct": 5.0, "max_drawdown_pct": -10.0, "sharpe": 1.0},
                {"total_return_pct": 8.0, "max_drawdown_pct": -7.0, "sharpe": 1.3}),
            "selection_value": {"days_compared": 20, "added_n": 3, "removed_n": 2,
                                "added_mean_ret": 2.0, "removed_mean_ret": -1.0,
                                "replacement_alpha": 3.0, "both_mean_ret": 1.0, "horizon": 5},
            "overlap": {"pairs": [{"a": "turtle", "b": "rps", "a_n": 10, "b_n": 5,
                                   "both": 3, "jaccard": 0.25, "p_b_given_a": 0.3}]},
        }

    def test_markdown_sections(self):
        exp = {"experiment_id": "EXP-1", "experiment_name": "测试", "initial_cash": 100000,
               "benchmark": "sh.000300", "code_commit": "abc", "data_snapshot": "2026-12-16",
               "cost_model_json": "{}", "portfolio_mode": "signal_enhance"}
        spec = type("S", (), {"start": DAYS[0], "end": DAYS[-1], "strategy_id": "x"})()
        md = build_markdown(exp, spec, self._result())
        for section in ("实验基本信息", "组合增量表现", "增量选股价值", "策略互补性", "结论"):
            assert section in md
        assert "替换 alpha" in md and "不修改生产配置" in md

    def test_write_report_files(self, store, tmp_path):
        spec = ExperimentSpec("t", "incremental", DAYS[0], DAYS[-1], strategy_id="breakout_quality")
        mgr = ExperimentManager(store)
        exp_id = mgr.create(spec)
        path = write_report(store, exp_id, spec, self._result())
        assert path.endswith("summary.md")
        assert (tmp_path / "reports" / "experiments" / "breakout_quality" / exp_id / "metrics.json").exists()


class TestManagerPersistence:
    def _spec(self):
        return ExperimentSpec("测试实验", "incremental", DAYS[0], DAYS[-1],
                              strategy_id="breakout_quality",
                              baseline_strategies=["rps", "turtle"])

    def test_create_list_get(self, store):
        mgr = ExperimentManager(store)
        exp_id = mgr.create(self._spec())
        assert mgr.get(exp_id)["status"] == "PENDING"
        assert exp_id in [e["experiment_id"] for e in mgr.list()]

    def test_invalid_type(self, store):
        spec = self._spec()
        spec.experiment_type = "bogus"
        with pytest.raises(ValueError):
            ExperimentManager(store).create(spec)

    def test_persist_metrics_and_contribution(self, store):
        mgr = ExperimentManager(store)
        spec = self._spec()
        exp_id = mgr.create(spec)
        result = {
            "type": "incremental", "added": "breakout_quality",
            "baseline_summary": {"total_return_pct": 5.0, "sharpe": 1.0},
            "experiment_summary": {"total_return_pct": 8.0, "sharpe": 1.3},
            "comparison": analytics.compare_metrics({"total_return_pct": 5.0, "sharpe": 1.0},
                                                    {"total_return_pct": 8.0, "sharpe": 1.3}),
            "selection_value": {"replacement_alpha": 2.5, "added_n": 3},
            "overlap": {"pairs": []},
        }
        mgr._persist(exp_id, spec, result)
        metrics = mgr.metrics(exp_id)
        assert any(m["portfolio_name"] == "baseline" and m["metric_name"] == "total_return_pct"
                   for m in metrics)
        assert any(m["portfolio_name"] == "delta" and m["metric_name"] == "sharpe" for m in metrics)
        c = mgr.contribution(exp_id)
        assert c["selection_value"]["replacement_alpha"] == pytest.approx(2.5)
        assert "收益差" in c["contribution_summary"]

    def test_missing_experiment_raises(self, store):
        with pytest.raises(KeyError):
            ExperimentManager(store).run("EXP-NOPE")
