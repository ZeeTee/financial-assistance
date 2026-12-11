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

    # 计算并保存当日特征（供 LLM 消费）
    from sequoia_x.recommend.features import FeatureEngine
    feat_engine = FeatureEngine(store, engine, settings)
    n_feat = feat_engine.save(as_of)
    log(f"特征表已更新：{n_feat} 只股票")

    plan = planner.generate_plan(store, engine, as_of, settings)
    plan["data_ready"] = ok
    plan["data_detail"] = detail
    if not ok:
        plan["market"]["note"] += "（⚠️ 数据滞后，降级策略）"

    plan_dir = Path("data/plans")
    plan_dir.mkdir(parents=True, exist_ok=True)
    plan_path = plan_dir / f"{trade_date or as_of}.json"
    if not args.dry_run:
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        report.write_report(plan)
        n_rec = store.save_recommendations(plan)
        log(f"已写入 {plan_path}，台账新增 {n_rec} 条")

    md = report.render_markdown(plan)
    print("\n" + md + "\n", flush=True)

    if not args.dry_run:
        settle_ledger(store, as_of)

    if not args.no_push and not args.dry_run:
        try:
            from sequoia_x.notify.feishu import FeishuNotifier
            symbols = [o["symbol"] for o in plan["orders"]]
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


if __name__ == "__main__":
    sys.exit(main())
