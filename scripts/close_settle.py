#!/usr/bin/env python3
"""收盘结算：交易日 15:30 运行，当天就能看到收益。

夜间批次（01:00）要等到次日才有上一交易日的数据；这个任务在收盘后先同步
当天行情，把「算数」部分提前做完：

  1. 同步当天日线（新浪）
  2. 台账结算：推荐 5/10/20 日收益 + 止损/止盈状态
  3. 复盘当天执行的计划：成交判定 → paper_tracking 当日收益（不调 LLM）
  4. 纸上组合逐日盈亏 → daily_pnl
  5. 飞书推送「收盘播报」

LLM 归因仍然留在 01:00 的夜间批次（那时数据完整），避免同一天重复花 token。
所有写库操作都是幂等的：15:30 用部分数据算一遍，01:00 用完整数据覆盖。

用法：
    .venv/bin/python scripts/close_settle.py              # 今天
    .venv/bin/python scripts/close_settle.py --date 2026-12-15 --no-push
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv()

from sequoia_x.core.config import get_settings  # noqa: E402
from sequoia_x.recommend.store import Store  # noqa: E402

# 当天行情覆盖率达到这个比例才算「数据就绪」，否则只告警不中止
MIN_COVERAGE = 0.90


def _coverage(store: Store, d: str) -> tuple[int, int]:
    """(有当日 K 线的股票数, 股票池总数)。"""
    universe = store.universe()
    with store._conn() as conn:
        have = conn.execute(
            f"SELECT COUNT(DISTINCT symbol) AS n FROM stock_daily "
            f"WHERE date=? AND symbol IN ({','.join('?' * len(universe))})",
            (d, *universe),
        ).fetchone()["n"]
    return int(have), len(universe)


def main() -> int:
    ap = argparse.ArgumentParser(description="收盘结算")
    ap.add_argument("--date", default=None, help="结算日期（默认今天）")
    ap.add_argument("--no-push", action="store_true", help="不推送飞书")
    ap.add_argument("--skip-sync", action="store_true", help="跳过行情同步（已同步时用）")
    args = ap.parse_args()

    settings = get_settings()
    store = Store(settings.db_path, boards_cfg=settings.boards)
    d = args.date or date.today().isoformat()

    if not store.is_trading_day(d):
        print(f"[close] {d} 非交易日，退出", flush=True)
        return 0

    # 1. 同步当天行情
    if not args.skip_sync:
        # 先用 3 只票探一下数据源有没有发布当天 K 线。
        # 新浪的日线通常收盘后要等一段时间才出来；没出来就别白跑 20 多分钟的同步。
        probe_syms = store.universe()[:3]
        published = 0
        for sym in probe_syms:
            try:
                import akshare as ak
                df = ak.stock_zh_a_hist_sina(symbol=store._sina_code(sym), adjust="hfq")
                if df is not None and not df.empty and str(df["date"].iloc[-1])[:10] == d:
                    published += 1
            except Exception:  # noqa: BLE001
                pass
        if published == 0:
            print(f"[close] {d} 的日 K 线尚未发布（探测 3 只均为空），"
                  f"退出不空跑；稍后重试或等 01:00 同步", flush=True)
            return 0
        print(f"[close] 数据源已发布 {d} 行情（探测 {published}/3），开始同步…", flush=True)
        try:
            store.sync_bars_sina(d, sleep=0.15)
        except Exception as exc:  # noqa: BLE001
            print(f"[close] 同步异常：{exc}", flush=True)
    have, total = _coverage(store, d)
    ratio = have / total if total else 0
    print(f"[close] {d} 行情覆盖：{have}/{total}（{ratio:.1%}）", flush=True)
    if have == 0:
        print("[close] 当天还没有任何 K 线（数据源未更新），退出；01:00 会再同步", flush=True)
        return 0
    partial = ratio < MIN_COVERAGE
    if partial:
        print(f"[close] ⚠️ 覆盖率不足 {MIN_COVERAGE:.0%}，按现有数据结算；"
              f"01:00 会用完整数据重算", flush=True)

    # 2. 台账结算（5/10/20 日 + 止损止盈状态）
    try:
        r = store.settle(d)
        print(f"[close] 台账结算：新增 {r['settled']} 条，平仓 {r['closed']} 条", flush=True)
        settled = r["settled"]
    except Exception as exc:  # noqa: BLE001
        print(f"[close] 台账结算失败：{exc}", flush=True)
        settled = 0

    # 3+4. 复盘当天执行的计划（成交判定 + paper_tracking）+ 逐日盈亏
    daily = None
    try:
        from scripts.evening_review import run_review

        res = run_review(store, exec_date=d, no_llm=True)
        daily = res.get("daily_pnl")
        if res.get("skipped"):
            print(f"[close] 复盘跳过：{res['skipped']}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[close] 复盘失败：{exc}", flush=True)

    # 5. 飞书收盘播报：每个交易日都推，空仓也推（作为「系统在跑」的确认）
    plan_market, plan_orders = {}, 0
    plan_path = Path(f"data/plans/{d}.json")
    if plan_path.exists():
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            plan_market = plan.get("market") or {}
            plan_orders = len(plan.get("orders") or [])
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[close] 读取计划失败（不影响播报）：{exc}", flush=True)

    if not args.no_push:
        try:
            from sequoia_x.notify.feishu import FeishuNotifier

            FeishuNotifier(settings).send_close_summary(
                d, daily=daily, settled=settled, partial=partial,
                market=plan_market, orders=plan_orders,
            )
            print("[close] 收盘播报已推送", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[close] 推送失败：{exc}", flush=True)

    print(f"[close] 完成 {d}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
