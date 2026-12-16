"""优化方案（阶段 0 + 阶段 1）：统一候选池、LLM 二次筛选、Python 风控、失败降级。

对应方案 §13.1 单元测试清单：
- 候选池硬过滤 / 一致性（规则与 LLM 同源）
- LLM 输出校验：未知代码、重复代码、非法枚举、漏项、非法 JSON
- 风控不变量：单票上限、总仓位、行业集中度、持仓数量
- 降级行为：LLM 失败不破坏规则策略
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd
import pytest

from sequoia_x.recommend import planner
from sequoia_x.recommend.llm_ranker import (
    CandidateDecision,
    LLMRanker,
    LLMRanking,
    LLMRankingError,
    RISK_FLAGS,
)


# ── 测试用的轻量依赖 ──


@dataclass
class _S:
    """最小 Settings 替身。"""
    disabled_strategies: str = ""
    config_version: str = "test-v1"
    llm_candidate_limit: int = 25
    llm_keep_limit: int = 3
    max_positions: int = 4
    max_single_weight: float = 0.15
    risk_per_trade: float = 0.005
    entry_min_score: float = 1.0
    reentry_cooldown_days: int = 0
    min_profit_cost_ratio: float = 0.0
    commission: float = 0.00025
    stamp_tax: float = 0.0005
    slippage: float = 0.001


class _Store:
    def __init__(self):
        self.saved = []

    def meta(self):
        return pd.DataFrame({"is_st": [0] * 4, "ipo_date": ["2000-01-01"] * 4},
                            index=["A", "B", "C", "D"])

    def load_index(self, start=None):
        # 稳步上行的指数：close > ma20 > ma60 → regime=bull，仓位上限 80%
        dates = pd.date_range("2098-01-01", periods=120, freq="D").strftime("%Y-%m-%d")
        return pd.DataFrame({"date": list(dates), "close": [100 + i for i in range(120)]})

    def next_trading_day(self, d):
        return "2099-01-02"

    def save_candidate_pool(self, *a, **k):
        self.saved.append((a, k))
        return 1


class _Engine:
    def __init__(self, frame):
        self._frame = frame
        self.meta = None

    def snapshot(self, as_of):
        return type("S", (), {"frame": self._frame, "meta": None})()


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "close": [10, 20, 30, 40], "open": [10, 20, 30, 40],
        "high": [10.5, 20.5, 30.5, 40.5], "low": [9.5, 19.5, 29.5, 39.5],
        "volume": [1000] * 4, "turnover": [2e8] * 4, "pct1d": [1.0] * 4,
        "score": [3.0, 2.5, 0.2, 1.5],
        "strategies": [["rps"], ["turtle"], [], ["ma_volume"]],
        "rps": [95, 90, 10, 80], "industry": ["X", "X", "X", "Y"],
        "name": ["a", "b", "c", "d"], "atr14_pct": [0.03] * 4,
        "atr14": [0.3, 0.6, 0.9, 1.2],   # 绝对 ATR（sizing.build_orders 读这一列）
        "vol_ma20": [10.0] * 4,             # 均量（vol_ratio = volume / vol_ma20）
        "dist_high60": [-0.01] * 4, "vol_ratio": [1.5] * 4,
        "ma5": [10] * 4, "ma20": [10] * 4, "ma60": [10] * 4,
        # 信号命中列（score_frame 要求至少有一列 hit_* 与权重表对齐）
        "hit_rps": [True, False, False, False],
        "hit_turtle": [False, True, False, False],
        "hit_ma_volume": [False, False, False, True],
    }, index=["A", "B", "C", "D"])


def _ranking(kept: list[str], as_of: str = "2099-01-01") -> LLMRanking:
    decs = {s: CandidateDecision(s, "keep", i + 1, "medium", [], [], "") for i, s in enumerate(kept)}
    return LLMRanking(as_of=as_of, decisions=decs, kept=list(kept), market_view="",
                      summary="", model_used="fake", tokens_used=0, prompt_version="t", raw_response="")


# ── 候选池 ──


class TestCandidatePool:
    def test_shared_hard_filter_excludes_low_score(self):
        pool = planner.build_candidate_pool(_Store(), _Engine(_frame()), "2099-01-01", _S())
        assert set(pool.candidates.index) == {"A", "B", "D"}   # C 得分 0.2 < 1.0 被排除
        assert pool.filters["below_min_score"] == 1
        assert list(pool.candidates.index) == ["A", "B", "D"]  # 按分数降序

    def test_limit_zero_means_no_truncation(self):
        """规则路径必须看到完整合格集合，不能被 LLM 的 25 只上限悄悄截断。"""
        frame = _frame()
        big = pd.concat([frame] * 10, ignore_index=True)
        big.index = [f"S{i}" for i in range(len(big))]
        pool = planner.build_candidate_pool(_Store(), _Engine(big), "2099-01-01", _S(), limit=0)
        assert len(pool.candidates) == 30 and pool.truncated == 0

    def test_payload_only_contains_whitelisted_fields(self):
        pool = planner.build_candidate_pool(_Store(), _Engine(_frame()), "2099-01-01", _S())
        p = pool.to_payload()[0]
        assert set(p) <= set(planner.CANDIDATE_FIELDS) | {"symbol", "data_quality_flags"}
        assert "open" not in p and "low" not in p

    def test_payload_derives_atr_vol_turnover_from_snapshot(self):
        """快照里没有 atr14_pct/vol_ratio/turnover_amt，必须现算，不能给 LLM 发 None。"""
        pool = planner.build_candidate_pool(_Store(), _Engine(_frame()), "2099-01-01", _S())
        p = pool.to_payload()[0]
        assert p["atr14_pct"] == pytest.approx(0.3 / 10)
        assert p["vol_ratio"] == pytest.approx(1.5)   # fixture 已有该列则直接用
        assert p["turnover_amt"] == pytest.approx(2e8)
        assert all(p[k] is not None for k in ("atr14_pct", "vol_ratio", "turnover_amt"))

    def test_rule_and_llm_paths_share_the_same_pool(self):
        """§2.2：两条路径的基础合格集合必须一致。"""
        eng, st = _Engine(_frame()), _S()
        pool = planner.build_candidate_pool(_Store(), eng, "2099-01-01", st, limit=0)
        rule = planner.generate_plan(_Store(), eng, "2099-01-01", st)
        assert set(o["symbol"] for o in rule["orders"]) <= pool.symbols()
        assert rule["config_version"] == "test-v1"


# ── LLM 输出校验（§5.5）──


class _Validator(LLMRanker):
    def __init__(self):  # 不调用 OpenAI
        pass


def _validate(parsed, syms):
    return _Validator()._validate(parsed, syms, as_of="2099-01-01")


class TestLLMValidation:
    def test_unknown_symbol_is_dropped(self):
        r = _validate({"decisions": [
            {"symbol": "A", "decision": "keep", "rank": 1, "confidence": "high", "evidence": [], "reason": ""},
            {"symbol": "ZZZ", "decision": "keep", "rank": 2, "confidence": "high", "evidence": [], "reason": ""},
        ]}, ["A", "B"])
        assert r.kept == ["A"] and any("ZZZ" in w for w in r.warnings)

    def test_duplicate_keeps_first(self):
        r = _validate({"decisions": [
            {"symbol": "A", "decision": "keep", "rank": 1, "confidence": "high", "evidence": [], "reason": "first"},
            {"symbol": "A", "decision": "reject", "rank": 2, "confidence": "high", "evidence": [], "reason": "dup"},
        ]}, ["A"])
        assert r.decisions["A"].decision == "keep"
        assert any("重复" in w for w in r.warnings)

    def test_illegal_enum_downgrades_to_watch_not_keep(self):
        r = _validate({"decisions": [
            {"symbol": "A", "decision": "MAYBE", "rank": 1, "confidence": "high", "evidence": [], "reason": ""},
        ]}, ["A"])
        assert r.decisions["A"].decision == "watch" and r.kept == []

    def test_missing_candidates_default_to_watch(self):
        r = _validate({"decisions": [
            {"symbol": "A", "decision": "keep", "rank": 1, "confidence": "high", "evidence": [], "reason": ""},
        ]}, ["A", "B", "C"])
        assert r.decisions["B"].decision == "watch" and r.decisions["C"].decision == "watch"
        assert len(r.decisions) == 3

    def test_uncontrolled_risk_flag_is_kept_as_free_text(self):
        r = _validate({"decisions": [
            {"symbol": "A", "decision": "keep", "rank": 1, "confidence": "high", "evidence": [],
             "risk_flags": ["short_term_extended", "编造的标签"], "reason": ""},
        ]}, ["A"])
        assert r.decisions["A"].risk_flags == ["short_term_extended"]
        assert r.decisions["A"].free_text_flags == ["编造的标签"]

    def test_chinese_risk_flag_is_normalized_to_controlled_tag(self):
        """模型常写中文同义语，应映射回受控词表而不是丢掉真实风险信号。"""
        r = _validate({"decisions": [
            {"symbol": "A", "decision": "watch", "rank": 1, "confidence": "medium", "evidence": [],
             "risk_flags": ["信号同源，独立证据单一", "20日涨幅已累积"], "reason": ""},
        ]}, ["A"])
        assert set(r.decisions["A"].risk_flags) == {"correlated_signals", "short_term_extended"}

    @pytest.mark.parametrize("raw", ["not json", "```json\n{broken\n```", ""])
    def test_invalid_json_raises(self, raw):
        with pytest.raises(LLMRankingError):
            _Validator._parse_json(raw)

    def test_valid_json_without_decisions_key_raises(self):
        """合法 JSON 但结构不对（如数组）也要被拦住。"""
        with pytest.raises(LLMRankingError):
            _validate(_Validator._parse_json("[]"), ["A"])

    def test_empty_decisions_raises(self):
        with pytest.raises(LLMRankingError):
            _validate({"decisions": []}, ["A"])

    def test_risk_flags_are_a_closed_set(self):
        assert "short_term_extended" in RISK_FLAGS and "buy_now" not in RISK_FLAGS

    def test_rank_candidates_empty_pool_raises_without_calling_api(self):
        class Boom:
            def __getattr__(self, n):
                raise AssertionError("不应调用 API")
        rk = _Validator(); rk.client = Boom()
        with pytest.raises(LLMRankingError):
            rk.rank_candidates([], {})


# ── Python 风控不变量（§6.3）──


class TestRiskInvariants:
    def _pool(self):
        return planner.build_candidate_pool(_Store(), _Engine(_frame()), "2099-01-01", _S(), limit=0)

    def test_llm_cannot_exceed_keep_limit(self):
        pool = self._pool()
        plan = planner.generate_llm_enhanced_plan(pool, _ranking(["A", "B", "D"]), _Store(), _S())
        assert len(plan["orders"]) <= _S().llm_keep_limit

    def test_order_never_outside_pool(self):
        pool = self._pool()
        rogue = _ranking(["A", "B", "NOT_IN_POOL"])
        plan = planner.generate_llm_enhanced_plan(pool, rogue, _Store(), _S())
        assert {o["symbol"] for o in plan["orders"]} <= pool.symbols()

    def test_zero_market_gate_means_zero_orders_even_if_llm_keeps(self):
        """block 模式 deep_bear 闸门 0%：LLM 说 keep 也不能下单。"""
        pool = self._pool()
        pool.market_state["max_exposure_pct"] = 0.0
        pool.market_state["effective_max_exposure_pct"] = 0.0   # block 语义
        plan = planner.generate_llm_enhanced_plan(pool, _ranking(["A", "B"]), _Store(), _S())
        assert plan["orders"] == []

    def test_warn_gate_allows_orders(self):
        """warn 模式：闸门建议 0% 但只提示，订单照常生成（受风险预算约束）。"""
        pool = self._pool()
        pool.market_state["max_exposure_pct"] = 0.0        # 闸门建议空仓
        pool.market_state["effective_max_exposure_pct"] = 100.0   # 但不拦截
        pool.market_state["gate_note"] = "闸门只提示不拦截"
        plan = planner.generate_llm_enhanced_plan(pool, _ranking(["A", "B"]), _Store(), _S())
        assert len(plan["orders"]) >= 1
        assert plan["market"]["max_exposure_pct"] == 0.0        # 建议值仍保留供展示
        assert plan["market"]["effective_max_exposure_pct"] == 100.0

    def test_single_weight_and_total_exposure_capped(self):
        pool = self._pool()
        pool.market_state["max_exposure_pct"] = 30.0
        plan = planner.generate_llm_enhanced_plan(pool, _ranking(["A", "B", "D"]), _Store(), _S())
        assert sum(o["weight"] for o in plan["orders"]) <= 0.30 + 1e-9
        assert all(o["weight"] <= _S().max_single_weight + 1e-9 for o in plan["orders"])

    def test_industry_cap_applied(self):
        frame = _frame(); frame["industry"] = ["X"] * 4; frame["score"] = [3.0] * 4
        pool = planner.build_candidate_pool(_Store(), _Engine(frame), "2099-01-01", _S(), limit=0)
        plan = planner.generate_llm_enhanced_plan(pool, _ranking(["A", "B", "C", "D"]), _Store(), _S())
        assert len(plan["orders"]) <= planner.MAX_PER_INDUSTRY

    def test_prices_come_from_python_not_llm(self):
        """LLM 不输出价格；订单的止损/目标必须由 ATR 公式生成。"""
        pool = self._pool()
        plan = planner.generate_llm_enhanced_plan(pool, _ranking(["A"]), _Store(), _S())
        o = plan["orders"][0]
        assert o["stop"] < o["ref_close"] < o["target1"]
        assert "entry_low" in o and "entry_high" in o


# ── 降级 ──


class TestDegradation:
    def test_api_failure_falls_back_to_rule(self, monkeypatch):
        """LLMRanker 抛错 → 调用方拿到 None，规则计划不受影响。"""
        pool = planner.build_candidate_pool(_Store(), _Engine(_frame()), "2099-01-01", _S())
        rk = _Validator()

        def boom(*a, **k):
            raise LLMRankingError("timeout")

        class _Completions:
            create = staticmethod(boom)

        class _Chat:
            completions = _Completions()

        class _Client:
            chat = _Chat()

        rk.client = _Client()
        with pytest.raises(LLMRankingError):
            rk.rank_candidates(pool.to_payload(), pool.market_state)

        # 规则策略仍然可以独立运行
        rule = planner.generate_plan(_Store(), _Engine(_frame()), "2099-01-01", _S())
        assert "orders" in rule

    def test_none_ranking_yields_empty_llm_plan(self):
        pool = planner.build_candidate_pool(_Store(), _Engine(_frame()), "2099-01-01", _S())
        plan = planner.generate_llm_enhanced_plan(pool, None, _Store(), _S())
        assert plan["orders"] == [] and plan["llm"]["kept"] == 0


def test_baseline_signals_match_validated_backtest():
    """阶段 0：线上默认启用集合 = 3 年回测验证过的 6 个信号。"""
    from sequoia_x.core.config import get_settings
    from sequoia_x.recommend.signal_base import get_enabled_signals, SIGNAL_REGISTRY

    s = get_settings()
    enabled = {x.name for x in get_enabled_signals(s.disabled_strategies.split(","))}
    assert enabled == {"rps", "turtle", "ma_volume", "htf", "shakeout", "uptrend_ld"}
    assert len(SIGNAL_REGISTRY) == 16          # 其余信号保留注册，供研究
    assert s.config_version.startswith("baseline-v")  # 配置可追溯


def test_to_rows_serializes_decisions():
    r = _ranking(["A"])
    r.decisions["A"].evidence = [{"field": "rps", "value": 95, "reason": "强"}]
    row = r.to_rows(7)[0]
    assert row[0] == 7 and row[1] == "A" and row[2] == "keep"
    assert json.loads(row[5]) == [{"field": "rps", "value": 95, "reason": "强"}]


def test_save_candidate_pool_audit_counts(tmp_path):
    """候选池快照的审计数字必须自洽：universe=过滤前，qualified=硬过滤后。"""
    import sqlite3
    from sequoia_x.recommend.store import Store

    st = Store(str(tmp_path / "t.db"), boards_cfg={})
    pool = planner.build_candidate_pool(_Store(), _Engine(_frame()), "2099-01-01", _S())
    run_id = st.save_candidate_pool(pool, "2099-01-02", "2099-01-01", llm_status="ok")
    with sqlite3.connect(st.db_path) as c:
        row = c.execute("SELECT universe, qualified, candidate_count, config_version, llm_status "
                        "FROM candidate_pool_run WHERE run_id=?", (run_id,)).fetchone()
    universe, qualified, n_cand, ver, status = row
    assert universe == pool.filters["before"] == 4
    assert qualified == pool.filters["after"]          # 硬过滤后
    assert n_cand == len(pool.candidates) == 3
    assert universe >= qualified >= n_cand             # 漏斗单调
    assert ver == "test-v1" and status == "ok"
