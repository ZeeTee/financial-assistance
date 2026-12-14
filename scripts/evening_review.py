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


def default_review_date(store, today: date) -> str | None:
    """夜间批次的默认复盘信号日（as_of）。

    nightly 在 T+1 凌晨 01:00 运行，此时「最近已收盘交易日」是 T。
    要复盘的是 T 日**已经执行完**的那份计划，它的 as_of 是 T 的前一个交易日。

    不能直接把 T 当 as_of：那会取到「今天刚生成、今天开盘才执行」的新计划，
    而今天的行情在 01:00 还不存在。
    """
    last_done = store.last_completed_trading_day(today)
    if not last_done:
        return None
    return store.prev_trading_day(last_done)


def main() -> int:
    ap = argparse.ArgumentParser(description="晚间复盘")
    ap.add_argument("--date", default=None, help="复盘信号日 as_of（默认：上一交易日所执行计划的信号日）")
    args = ap.parse_args()

    settings = get_settings()
    store = Store(settings.db_path, boards_cfg=settings.boards)

    if args.date:
        review_date = args.date
        last_done = None
    else:
        # 非交易日 daily.py 会直接退出、不同步行情，这里也没有新数据可复盘
        if not store.is_trading_day(date.today()):
            print("[review] 非交易日，无新行情，跳过复盘", flush=True)
            return 0
        last_done = store.last_completed_trading_day(date.today())
        review_date = default_review_date(store, date.today())
    if not review_date:
        print("无法确定复盘日期")
        return 1

    # 1. 获取规则计划
    # 注意：daily.py 以 trade_date（执行日）命名计划文件，而台账/LLM 计划以 as_of（信号日）为键。
    rule_plan = {}
    if last_done:
        # 默认路径：直接按「最近已收盘交易日」= 执行日 找计划
        plan_path = Path(f"data/plans/{last_done}.json")
        if plan_path.exists():
            rule_plan = json.loads(plan_path.read_text(encoding="utf-8"))
            # paper_tracking / llm_plan / llm_review 都以计划的 as_of 为键，回填真实 as_of
            review_date = rule_plan.get("as_of") or review_date
    if not rule_plan:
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

    print(f"[review] 复盘信号日: {review_date}，执行日: {rule_plan.get('trade_date', review_date)}",
          flush=True)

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
    if not actual_bars:
        # 整个执行日都没有行情 = 数据尚未同步。不能写一条「全部未成交」的空复盘，
        # 否则会覆盖上一次的正确结果，也会让 LLM 基于空数据做归因。
        print(f"[review] {next_day} 行情尚未同步，跳过复盘", flush=True)
        return 0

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
