#!/usr/bin/env python3
"""晚间复盘：对比当日计划 vs 实际行情，LLM 归因分析。

用法：
    .venv/bin/python scripts/evening_review.py                    # 复盘最近交易日
    .venv/bin/python scripts/evening_review.py --date 2026-12-08  # 指定日期
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv()

from sequoia_x.core.config import get_settings  # noqa: E402
from sequoia_x.recommend.store import Store  # noqa: E402


def _load_api_key() -> None:
    creds_path = Path.home() / ".dsh" / ".credentials.yaml"
    if creds_path.exists():
        for line in creds_path.read_text().splitlines():
            if "QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY" in line:
                os.environ["QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY"] = line.split(":", 1)[1].strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="晚间复盘")
    ap.add_argument("--date", default=None, help="复盘日期（默认最近交易日）")
    args = ap.parse_args()

    settings = get_settings()
    store = Store(settings.db_path, boards_cfg=settings.boards)

    review_date = args.date or store.last_completed_trading_day(date.today())
    if not review_date:
        print("无法确定复盘日期")
        return 1

    print(f"[review] 复盘日期: {review_date}", flush=True)

    # 1. 获取当日规则计划
    # 注意：daily.py 以 trade_date（T+1）命名计划文件，而复盘以 as_of（T）为键，
    # 两者不同，需要按 trade_date 去找。
    rule_plan = {}
    plan_trade_date = store.next_trading_day(review_date) or review_date
    for candidate in (plan_trade_date, review_date):
        plan_path = Path(f"data/plans/{candidate}.json")
        if plan_path.exists():
            loaded = json.loads(plan_path.read_text(encoding="utf-8"))
            # 确认是同一个信号日（避免拿到别的日期的计划）
            if loaded.get("as_of") == review_date:
                rule_plan = loaded
                break
    if not rule_plan:
        # 尝试从 bt_plan 获取
        with store._conn() as conn:
            row = conn.execute(
                "SELECT json FROM bt_plan WHERE as_of=? ORDER BY run_id DESC LIMIT 1",
                (review_date,),
            ).fetchone()
            if row:
                rule_plan = json.loads(row["json"])

    if not rule_plan:
        print(f"[review] 未找到 {review_date} 的计划，跳过")
        return 0

    # 2. 获取 LLM 计划
    llm_plan = None
    with store._conn() as conn:
        row = conn.execute(
            "SELECT * FROM llm_plan WHERE as_of=?", (review_date,)
        ).fetchone()
        if row:
            llm_plan = dict(row)

    # 3. 获取当日实际行情
    trade_date = rule_plan.get("trade_date", review_date)
    next_day = store.next_trading_day(review_date) or trade_date

    with store._conn() as conn:
        actual_bars = conn.execute(
            "SELECT symbol, open, high, low, close, volume, turnover "
            "FROM stock_daily WHERE date=?",
            (next_day,),
        ).fetchall()
    actual_map = {r["symbol"]: dict(r) for r in actual_bars}

    # 4. 构建执行摘要
    execution = {"date": next_day, "orders_executed": [], "orders_missed": []}
    pnl_items = []

    for order in rule_plan.get("orders", []):
        sym = order["symbol"]
        bar = actual_map.get(sym)
        if not bar:
            execution["orders_missed"].append({"symbol": sym, "reason": "无行情数据"})
            continue

        entry_low = order.get("entry_low", 0)
        entry_high = order.get("entry_high", 0)
        stop = order.get("stop", 0)
        target1 = order.get("target1", 0)
        ref_close = order.get("ref_close", 0)

        # 成交判定：T+1 开盘价落在买入区间内才算买入
        filled = entry_low <= bar["open"] <= entry_high if entry_high > 0 else False

        exec_record = {
            "symbol": sym,
            "name": order.get("name", ""),
            "filled": filled,
            "open": bar["open"],
            "close": bar["close"],
        }
        if not filled:
            # 未成交（高开超区间 / 低开太多）：没有持仓，不应记收益
            exec_record["reason"] = (
                f"开盘 {bar['open']} 高于区间上沿 {entry_high}，放弃" if bar["open"] > entry_high
                else f"开盘 {bar['open']} 不在区间 [{entry_low}, {entry_high}]"
            )
            execution["orders_missed"].append(exec_record)
            continue

        # 已成交：以 T+1 开盘价为入场价计算真实收益
        entry_price = bar["open"]
        ret_pct = (bar["close"] / entry_price - 1) * 100 if entry_price > 0 else 0
        exec_record["hit_stop"] = bar["low"] <= stop if stop > 0 else False
        exec_record["hit_target"] = bar["high"] >= target1 if target1 > 0 else False
        exec_record["ret_pct"] = round(ret_pct, 2)
        execution["orders_executed"].append(exec_record)
        pnl_items.append(exec_record)

    # 5. 更新 paper_tracking 表的实际结果
    # 必须按 source 区分：规则单和 LLM 单是两套独立决策，不能互相覆盖。
    # LLM 单的成交判定用 LLM 自己的 entry 区间（规则单用规则的）。
    with store._conn() as conn:
        # 5a. 规则单：用上面基于规则计划算出的结果
        for item in pnl_items:
            conn.execute(
                "UPDATE paper_tracking SET exit_price=?, ret_pct=?, "
                "hit_stop=?, hit_target=?, hold_days=1 "
                "WHERE date=? AND source='rule' AND symbol=?",
                (item["close"], item["ret_pct"],
                 int(item["hit_stop"]), int(item["hit_target"]),
                 review_date, item["symbol"]),
            )

        # 5b. LLM 单：用 LLM 计划里的 entry 区间独立判定
        if llm_plan:
            llm_orders = []
            try:
                llm_orders = json.loads(llm_plan.get("validated_orders_json") or "[]")
            except (json.JSONDecodeError, TypeError):
                pass
            for o in llm_orders:
                sym = o.get("symbol", "")
                bar = actual_map.get(sym)
                if not bar:
                    continue
                lo, hi = float(o.get("entry_low", 0)), float(o.get("entry_high", 0))
                if not (lo <= bar["open"] <= hi):
                    continue  # 未成交
                entry_price = bar["open"]
                ret_pct = (bar["close"] / entry_price - 1) * 100 if entry_price > 0 else 0
                conn.execute(
                    "UPDATE paper_tracking SET exit_price=?, ret_pct=?, "
                    "hit_stop=?, hit_target=?, hold_days=1 "
                    "WHERE date=? AND source='llm' AND symbol=?",
                    (bar["close"], round(ret_pct, 2),
                     int(bar["low"] <= float(o.get("stop", 0) or 0)),
                     int(bar["high"] >= float(o.get("target1", 0) or 0)),
                     review_date, sym),
                )
        conn.commit()

    # 5.5 持仓审查（规则 + LLM）
    try:
        from sequoia_x.recommend.planner import review_positions
        open_recs_raw = store.open_recs(limit=20)
        if open_recs_raw:
            pos_reviews = review_positions(store, store, review_date, open_recs_raw, settings)
            execution["position_reviews"] = pos_reviews
    except Exception as exc:  # noqa: BLE001
        print(f"[review] 持仓审查跳过：{exc}")

    # 6. 构建盈亏摘要
    pnl_summary = {
        "total_orders": len(pnl_items),
        "filled": sum(1 for p in pnl_items if p["filled"]),
        "hit_stop": sum(1 for p in pnl_items if p["hit_stop"]),
        "hit_target": sum(1 for p in pnl_items if p["hit_target"]),
        "avg_ret": round(sum(p["ret_pct"] for p in pnl_items) / max(len(pnl_items), 1), 2),
        "win_rate": round(
            sum(1 for p in pnl_items if p["ret_pct"] > 0) / max(len(pnl_items), 1) * 100, 1
        ),
    }

    print(f"[review] 执行摘要: {pnl_summary}", flush=True)

    # 7. 调用 LLM 复盘
    try:
        _load_api_key()
        from sequoia_x.recommend.llm_strategy import LLMStrategyEngine

        llm = LLMStrategyEngine()
        review = llm.generate_review(rule_plan, execution, pnl_summary)

        # 保存到 DB
        with store._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_review "
                "(date, plan_as_of, review_text, adjustments_json, execution_summary, "
                "pnl_summary, model_used, tokens_used, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    review_date, review_date, review.review_text,
                    json.dumps(review.adjustments, ensure_ascii=False),
                    json.dumps(execution, ensure_ascii=False, default=str),
                    json.dumps(pnl_summary, ensure_ascii=False),
                    review.model_used, review.tokens_used, review.created_at,
                ),
            )
            conn.commit()

        print(f"\n[review] === LLM 复盘 ({review.model_used}, {review.tokens_used} tokens) ===")
        print(review.review_text)
        if review.adjustments:
            print("\n明日调整建议:")
            for adj in review.adjustments:
                print(f"  • {adj}")

    except Exception as exc:  # noqa: BLE001
        print(f"[review] LLM 复盘失败: {exc}")
        # 仍然保存执行摘要
        with store._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_review "
                "(date, plan_as_of, review_text, execution_summary, pnl_summary, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (review_date, review_date, f"LLM 调用失败: {exc}",
                 json.dumps(execution, ensure_ascii=False, default=str),
                 json.dumps(pnl_summary, ensure_ascii=False),
                 datetime.now().isoformat(timespec="seconds")),
            )
            conn.commit()

    print(f"\n[review] 完成", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
