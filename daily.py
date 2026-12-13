"""每日 01:00 任务入口：同步 → 校验 → 出策略 → 落盘 → 推送 → 结算。

用法：
    python daily.py                 # 交易日 01:00 由 cron 调起
    python daily.py --force         # 非交易日也跑（只出观察名单）
    python daily.py --dry-run       # 不落库、不推送
    python daily.py --as-of 2026-12-04   # 指定信号日（补跑）

设计要点：
- 信号日 = "今天之前最近一个已收盘交易日"，绝不用 date.today() 直接当日线结束日；
- 数据不完备（最新日期 < 信号日）时重试三次，仍失败则用降级标注；
- 唯一键 (trade_date, symbol) 保证重跑幂等。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from sequoia_x.core.config import get_settings  # noqa: E402
from sequoia_x.recommend import planner, report, regime  # noqa: E402

RETRY_DELAYS = (0, 300, 300, 300)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sync_data(store, settings, as_of: str) -> tuple[bool, str]:
    """把日线补到 ``as_of`` 并校验完备性。返回 (ok, 说明)。"""
    for attempt, delay in enumerate(RETRY_DELAYS):
        if delay:
            log(f"数据未就绪，{delay}s 后重试（第 {attempt} 次）")
            time.sleep(delay)
        try:
            store.sync_calendar()
            store.sync_index(as_of)
            store.sync_bars_sina(as_of, sleep=0.15)
        except Exception as exc:  # noqa: BLE001
            log(f"同步异常：{exc}")
            continue
        d, n = store.coverage("stock_daily")
        log(f"数据覆盖：max_date={d} symbols={n}")
        if d and d >= as_of:
            return True, f"{d} / {n} 只"
    d, n = store.coverage("stock_daily")
    return False, f"最新仅到 {d}（{n} 只）"


def settle_ledger(store, as_of: str) -> None:
    """按 5/10/20 个交易日结算历史推荐（纸上跟踪）。"""
    try:
        r = store.settle(as_of)
        log(f"台账结算：新增 {r['settled']} 条结算，{r['closed']} 条平仓")
    except Exception as exc:  # noqa: BLE001
        log(f"结算失败：{exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None, help="信号日，默认最近已收盘交易日")
    ap.add_argument("--force", action="store_true", help="非交易日也执行")
    ap.add_argument("--dry-run", action="store_true", help="不落库不推送")
    ap.add_argument("--no-push", action="store_true", help="跳过飞书推送")
    ap.add_argument("--skip-sync", action="store_true", help="跳过数据同步（数据已就绪时）")
    args = ap.parse_args()

    settings = get_settings()
    if not Path(settings.db_path).exists():
        log(f"数据库不存在：{settings.db_path}，先跑 scripts/seed_data.py")
        return 2

    from sequoia_x.recommend.signals import SignalEngine
    from sequoia_x.recommend.store import Store

    store = Store(settings.db_path, boards_cfg=settings.boards)
    today = date.today().isoformat()

    if not store.is_trading_day(today) and not args.force:
        log(f"{today} 非交易日，退出")
        return 0

    as_of = args.as_of or store.last_completed_trading_day(today)
    if not as_of:
        log("无法确定信号日（交易日历缺失）")
        return 2
    trade_date = store.next_trading_day(as_of)
    log(f"信号日 as_of={as_of} 执行日 trade_date={trade_date}")

    if args.dry_run or args.skip_sync:
        d, n = store.coverage("stock_daily")
        ok, detail = (bool(d and d >= as_of), f"{d} / {n} 只（跳过同步）")
        log(f"跳过同步：{detail}")
    else:
        ok, detail = sync_data(store, settings, as_of)
    if not ok:
        log(f"⚠️ 数据不完备：{detail}，将用现有数据出'降级策略'")

    engine = SignalEngine(
        store, load_start=(date.fromisoformat(as_of) - timedelta(days=400)).isoformat()
    ).prepare()
    log(f"载入 {engine.bars['close'].shape[1]} 只 / {len(engine.dates)} 根 K 线")

    # 计算并保存当日特征（供 LLM 消费）——只算一次，后续复用
    from sequoia_x.recommend.features import FeatureEngine
    feat_engine = FeatureEngine(store, engine, settings)
    feat_df = feat_engine.compute(as_of)
    n_feat = feat_engine.save(as_of, feat_df)
    log(f"特征表已更新：{n_feat} 只股票")

    # ── 规则策略 ──
    # 取当前未平仓推荐作为已有持仓，避免新开仓时超过 max_positions
    open_recs = store.open_recs(limit=settings.max_positions)
    existing_positions = [
        {"symbol": r["symbol"], "weight": r.get("weight", 0.0)} for r in open_recs
    ]
    rule_plan = planner.generate_plan(
        store, engine, as_of, settings, positions=existing_positions
    )
    rule_plan["data_ready"] = ok
    rule_plan["data_detail"] = detail
    if not ok:
        rule_plan["market"]["note"] += "（⚠️ 数据滞后，降级策略）"

    plan_dir = Path("data/plans")
    plan_dir.mkdir(parents=True, exist_ok=True)
    plan_path = plan_dir / f"{trade_date or as_of}.json"
    if not args.dry_run:
        plan_path.write_text(json.dumps(rule_plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        report.write_report(rule_plan)
        n_rec = store.save_recommendations(rule_plan)
        log(f"规则策略已写入 {plan_path}，台账新增 {n_rec} 条")

    # ── LLM 增强策略 ──
    llm_plan_obj = None
    try:
        import os as _os
        # 从 DSH credentials 注入 API key
        creds_path = Path.home() / ".dsh" / ".credentials.yaml"
        if creds_path.exists():
            for line in creds_path.read_text().splitlines():
                if "QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY" in line:
                    _os.environ["QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY"] = line.split(":", 1)[1].strip()

        from sequoia_x.recommend.llm_strategy import LLMStrategyEngine

        # 准备候选池（Top 15 by score）——复用上面已算好的特征，不重复计算
        top_candidates = feat_df.nlargest(15, "score").to_dict("records")

        # 因子统计（简化版，后续可从 paper_tracking 表计算）
        factor_stats = {}

        llm_engine = LLMStrategyEngine()
        market_state = rule_plan.get("market", {})
        positions = rule_plan.get("positions", [])

        log("调用 LLM 生成增强策略...")
        llm_plan_obj = llm_engine.generate_plan(
            top_candidates, market_state, positions, factor_stats, settings
        )
        # 保存 LLM 计划到 DB
        if not args.dry_run:
            with store._conn() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO llm_plan "
                    "(as_of, trade_date, market_comment, orders_json, validated_orders_json, "
                    "risk_warning, model_used, tokens_used, raw_response, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        as_of, trade_date, llm_plan_obj.market_comment,
                        json.dumps([{"symbol": o.symbol, "action": o.action, "weight_pct": o.weight_pct,
                                     "thesis": o.thesis, "risks": o.risks, "invalidation": o.invalidation}
                                    for o in llm_plan_obj.orders], ensure_ascii=False),
                        json.dumps([o.__dict__ for o in llm_plan_obj.orders], ensure_ascii=False, default=str),
                        llm_plan_obj.risk_warning, llm_plan_obj.model_used,
                        llm_plan_obj.tokens_used, llm_plan_obj.raw_response,
                        llm_plan_obj.created_at,
                    ),
                )
                conn.commit()
            log(f"LLM 策略已保存：{len(llm_plan_obj.orders)} 笔订单，"
                f"模型 {llm_plan_obj.model_used}，{llm_plan_obj.tokens_used} tokens")

            # 纸上跟踪：记录规则 vs LLM 的决策差异
            _record_paper_tracking(store, as_of, rule_plan, llm_plan_obj)

            # 推送 LLM 策略到飞书
            if not args.no_push:
                try:
                    from sequoia_x.notify.feishu import FeishuNotifier
                    llm_orders = [
                        {"symbol": o.symbol, "name": o.name,
                         "weight_pct": o.weight_pct, "thesis": o.thesis,
                         "risks": o.risks}
                        for o in llm_plan_obj.orders
                        if str(o.action).lower() == "buy"
                    ]
                    FeishuNotifier(settings).send_llm_plan(
                        orders=llm_orders,
                        market_comment=llm_plan_obj.market_comment or "",
                        risk_warning=llm_plan_obj.risk_warning or "",
                        model_used=llm_plan_obj.model_used,
                        trade_date=trade_date,
                    )
                    log(f"LLM 策略已推送：{len(llm_orders)} 只标的")
                except Exception as exc:  # noqa: BLE001
                    log(f"LLM 推送失败（不影响策略）：{exc}")

            # ── 持仓审查：对每只未平仓持仓给出持有/减仓/清仓建议 ──
            try:
                from sequoia_x.recommend.planner import review_positions
                open_recs_raw = store.open_recs(limit=settings.max_positions)
                if open_recs_raw:
                    log(f"审查 {len(open_recs_raw)} 只持仓...")
                    pos_reviews = review_positions(store, engine, as_of, open_recs_raw, settings)

                    # LLM 增强持仓审查
                    llm_hold_review = None
                    try:
                        llm_hold_review = llm_engine.generate_hold_review(
                            pos_reviews, rule_plan.get("market", {})
                        )
                        log(f"持仓审查完成：{llm_hold_review.model_used}，{llm_hold_review.tokens_used} tokens")
                    except Exception as exc:  # noqa: BLE001
                        log(f"LLM 持仓审查失败（使用规则判定）：{exc}")

                    # 推送持仓审查到飞书
                    if not args.no_push:
                        try:
                            reviews_to_push = (
                                llm_hold_review.reviews if llm_hold_review else pos_reviews
                            )
                            summary = (
                                llm_hold_review.summary if llm_hold_review
                                else "{} 只持仓已审查".format(len(pos_reviews))
                            )
                            FeishuNotifier(settings).send_hold_review(
                                reviews=reviews_to_push,
                                summary=summary,
                                trade_date=trade_date,
                            )
                            log(f"持仓审查已推送：{len(reviews_to_push)} 只")
                        except Exception as exc:  # noqa: BLE001
                            log(f"持仓审查推送失败：{exc}")
                else:
                    log("无持仓，跳过审查")
            except Exception as exc:  # noqa: BLE001
                log(f"持仓审查异常（不影响策略）：{exc}")

    except Exception as exc:  # noqa: BLE001
        log(f"LLM 策略生成失败（不影响规则策略）：{exc}")

    # ── 输出与推送（使用规则策略作为主输出）──
    active_plan = rule_plan  # 默认用规则策略；未来可切换为 LLM
    md = report.render_markdown(active_plan)
    print("\n" + md + "\n", flush=True)

    if not args.dry_run:
        settle_ledger(store, as_of)

    if not args.no_push and not args.dry_run:
        try:
            from sequoia_x.notify.feishu import FeishuNotifier
            symbols = [o["symbol"] for o in active_plan["orders"]]
            if symbols:
                FeishuNotifier(settings).send(
                    symbols=symbols, strategy_name="Sequoia-X 今日策略", webhook_key="recommend"
                )
                log(f"已推送 {len(symbols)} 只标的")
            else:
                log("今日无买入标的，跳过推送")
        except Exception as exc:  # noqa: BLE001
            log(f"推送失败（不影响策略生成）：{exc}")

    log("完成")
    return 0


def _record_paper_tracking(store, as_of: str, rule_plan: dict, llm_plan) -> None:
    """记录规则和 LLM 的决策，供后续对比。

    只记录可执行的买入决策（action=buy）。sell/hold 是持仓管理动作，
    没有"入场价"语义，混进来会污染规则 vs LLM 的收益对比。
    """
    rows = []
    # 规则策略的订单（规则引擎只产生 buy）
    for o in rule_plan.get("orders", []):
        rows.append((as_of, "rule", o["symbol"], "buy", o.get("weight", 0),
                      o.get("ref_close", 0), None, None, None, 0, 0, 0))
    # LLM 策略的订单——只取 buy
    for o in llm_plan.orders:
        if str(o.action).lower() != "buy":
            continue
        rows.append((as_of, "llm", o.symbol, "buy", o.weight_pct,
                      o.entry_low, None, None, None, 0, 0, 0))
    if rows:
        with store._conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO paper_tracking "
                "(date, source, symbol, action, weight, entry_price, exit_price, "
                "ret_pct, pnl, hit_stop, hit_target, hold_days) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
            conn.commit()


if __name__ == "__main__":
    sys.exit(main())
