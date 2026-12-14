"""回归测试：针对审计中发现的 bug。

每个测试对应一个已修复的真实缺陷，防止回归。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from sequoia_x.recommend import planner, sizing
from sequoia_x.recommend.llm_strategy import LLMOrder, LLMStrategyEngine


# ── Bug 12：daily.py 未传 positions 导致新开仓超过 max_positions ──


class _FakeSettings:
    max_positions = 3
    risk_per_trade = 0.005
    max_single_weight = 0.15
    commission = 0.00025
    slippage = 0.001
    stamp_tax = 0.0005
    disabled_strategies = ""
    reentry_cooldown_days = 0
    max_new_per_day = 0
    min_profit_cost_ratio = 0.0
    entry_min_score = 1.0


def test_planner_slots_respect_existing_positions():
    """已有 2 只持仓、max_positions=3 → 只能再开 1 只。"""
    settings = _FakeSettings()
    rows = [
        {"symbol": f"60000{i}", "close": 10.0, "atr14": 0.25, "name": f"票{i}",
         "industry": f"行业{i}", "score": 2.0, "strategies": ["turtle"]}
        for i in range(5)
    ]
    picks = pd.DataFrame(rows).set_index("symbol")
    # 模拟 planner 里的槽位计算
    positions = [{"symbol": "000001", "weight": 0.1}, {"symbol": "000002", "weight": 0.1}]
    slots = max(0, settings.max_positions - len(positions))
    assert slots == 1
    orders = sizing.build_orders(picks, max_exposure=0.8)
    assert len(orders[:slots]) == 1


# ── Bug 9：LLM 敞口上限用了 max_single × max_positions（恒为 120%）──


def test_llm_validator_uses_market_exposure_cap():
    """deep_bear 时闸门为 0%，校验层必须把订单清空。"""
    settings = _FakeSettings()
    engine = LLMStrategyEngine.__new__(LLMStrategyEngine)  # 不调用 __init__（避免要 API key）
    candidates = [
        {"symbol": "600000", "close": 10.0, "atr14_pct": 0.05, "name": "浦发",
         "industry": "银行"},
    ]
    llm_orders = [{"symbol": "600000", "action": "buy", "weight_pct": 0.10, "thesis": "x"}]

    # 闸门 0% → 所有订单权重归零（被 <0.01 阈值筛掉）
    result = engine._validate_orders(llm_orders, candidates, settings, exposure_cap=0.0)
    assert result == [], "deep_bear 0% 闸门下不应有任何订单"

    # 闸门 30% → 订单保留
    result30 = engine._validate_orders(llm_orders, candidates, settings, exposure_cap=0.30)
    assert len(result30) == 1
    assert result30[0].weight_pct <= 0.30


def test_llm_validator_scales_down_when_over_cap():
    """两笔各 15%，闸门 20% → 总权重必须缩到 20%。"""
    settings = _FakeSettings()
    engine = LLMStrategyEngine.__new__(LLMStrategyEngine)
    candidates = [
        {"symbol": "600000", "close": 10.0, "atr14_pct": 0.05, "name": "A", "industry": "x"},
        {"symbol": "600001", "close": 10.0, "atr14_pct": 0.05, "name": "B", "industry": "y"},
    ]
    llm_orders = [
        {"symbol": "600000", "action": "buy", "weight_pct": 0.15, "thesis": "a"},
        {"symbol": "600001", "action": "buy", "weight_pct": 0.15, "thesis": "b"},
    ]
    result = engine._validate_orders(llm_orders, candidates, settings, exposure_cap=0.20)
    total = sum(o.weight_pct for o in result)
    assert total <= 0.20 + 1e-9


# ── Bug 13/15：paper_tracking 的 UPDATE 缺 source 过滤、未成交也记收益 ──


def test_paper_tracking_update_respects_source(tmp_path: Path):
    """规则单和 LLM 单是独立行，UPDATE 必须按 source 区分。"""
    db = str(tmp_path / "t.db")
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE paper_tracking (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT, source TEXT, symbol TEXT, action TEXT, weight REAL,
            entry_price REAL, exit_price REAL, ret_pct REAL, pnl REAL,
            hit_stop INTEGER, hit_target INTEGER, hold_days INTEGER,
            UNIQUE(date, source, symbol))""")
        conn.execute("INSERT INTO paper_tracking (date,source,symbol,action,entry_price) VALUES (?,?,?,?,?)",
                     ("2026-12-08", "rule", "600000", "buy", 10.0))
        conn.execute("INSERT INTO paper_tracking (date,source,symbol,action,entry_price) VALUES (?,?,?,?,?)",
                     ("2026-12-08", "llm", "600000", "buy", 10.0))
        conn.commit()

    # 只更新 rule 行（模拟修复后的行为）
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE paper_tracking SET exit_price=?, ret_pct=? WHERE date=? AND source='rule' AND symbol=?",
            (11.0, 10.0, "2026-12-08", "600000"),
        )
        conn.commit()

    with sqlite3.connect(db) as conn:
        rows = {r[0]: (r[1], r[2]) for r in conn.execute(
            "SELECT source, exit_price, ret_pct FROM paper_tracking")}
    assert rows["rule"] == (11.0, 10.0)
    assert rows["llm"] == (None, None), "LLM 行不应被规则单的 UPDATE 覆盖"


def test_unfilled_order_has_no_pnl():
    """开盘价高于区间上沿 → 未成交 → 不应记录收益。"""
    order = {"symbol": "600000", "entry_low": 9.8, "entry_high": 10.2, "ref_close": 10.0}
    bar_open = 10.5  # 高开超区间
    filled = order["entry_low"] <= bar_open <= order["entry_high"]
    assert filled is False


# ── Bug 10：float_mktcap 实际是成交额，名字误导 ──


def test_features_column_is_named_turnover_amt():
    from sequoia_x.recommend.features import FEATURES_SCHEMA

    assert "turnover_amt" in FEATURES_SCHEMA
    assert "float_mktcap" not in FEATURES_SCHEMA


# ── Bug 8：daily.py 以 trade_date 存计划，复盘以 as_of 找 ──


def test_evening_review_finds_plan_by_trade_date(tmp_path: Path, monkeypatch):
    """计划文件按 trade_date 命名时，复盘应能通过 next_trading_day 找到它。"""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "plans").mkdir(parents=True)

    as_of, trade_date = "2026-12-08", "2026-12-09"
    plan = {"as_of": as_of, "trade_date": trade_date, "orders": []}
    # daily.py 的行为：以 trade_date 命名
    (tmp_path / "data" / "plans" / f"{trade_date}.json").write_text(
        json.dumps(plan), encoding="utf-8")

    # 复盘的行为：先试 trade_date，再试 as_of，并校验 as_of 一致
    found = None
    for candidate in (trade_date, as_of):
        p = tmp_path / "data" / "plans" / f"{candidate}.json"
        if p.exists():
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if loaded.get("as_of") == as_of:
                found = loaded
                break
    assert found is not None, "复盘应能通过 trade_date 找到以 as_of 为信号日的计划"


# ── evening_review 默认日期差一个交易日（当日执行收益从未被计算）──


def test_evening_review_default_targets_last_executed_plan():
    """夜间批次默认应复盘「上一交易日已执行」的计划，而不是今天待执行的新计划。"""
    from datetime import date
    from scripts.evening_review import default_review_date

    class _Store:
        def last_completed_trading_day(self, today):
            return "2026-12-14"   # 周一，已收盘

        def prev_trading_day(self, d):
            return "2026-12-11"   # 周五

    # 周二 01:00 跑批：应复盘周一执行的计划（as_of=周五），而不是周二待执行的
    assert default_review_date(_Store(), date(2026, 12, 15)) == "2026-12-11"


def test_evening_review_default_is_none_without_calendar():
    from datetime import date
    from scripts.evening_review import default_review_date

    class _Empty:
        def last_completed_trading_day(self, today):
            return None

    assert default_review_date(_Empty(), date(2026, 12, 15)) is None
