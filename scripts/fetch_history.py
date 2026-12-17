"""全量历史回填（新浪通道）：沪深主板，后复权日线，断点续跑。

为什么不用 baostock：本机 IP 因并发拉取长历史被拉黑（错误 10001011），
而项目自带的 8 进程回填正好会触发风控。新浪单连接、串行、每只一次请求，
速度约 0.5s/只，3054 只约 25 分钟，且支持断点续跑。

用法：
    .venv/bin/python scripts/fetch_history.py                # 回填到最近交易日
    .venv/bin/python scripts/fetch_history.py --end 2026-12-07
    .venv/bin/python scripts/fetch_history.py --limit 50     # 先试 50 只
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv()

from sequoia_x.core.config import get_settings  # noqa: E402
from sequoia_x.recommend.store import Store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default=None, help="回填截止日，默认最近一个交易日")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 只（调试用）")
    ap.add_argument("--sleep", type=float, default=0.2, help="每只之间的间隔秒数")
    ap.add_argument("--force", action="store_true", help="忽略已有数据，全部重新拉取（统一复权基准）")
    args = ap.parse_args()

    settings = get_settings()
    store = Store(settings.db_path, boards_cfg=settings.boards)

    end = args.end or store.last_completed_trading_day(date.today())
    if not end:
        raise SystemExit("无法确定最近交易日，先跑 scripts/seed_data.py 同步日历")
    if not store.is_trading_day(end):
        end = store.prev_trading_day(end) or end

    universe = store.universe()
    if args.limit:
        universe = universe[: args.limit]
    print(f"[fetch] end={end} universe={len(universe)}", flush=True)

    t0 = time.time()

    def progress(n: int, total: int, written: int, symbol: str) -> None:
        if n % 25 and n != total:
            return
        elapsed = time.time() - t0
        rate = n / elapsed if elapsed else 0
        eta = (total - n) / rate if rate else 0
        print(
            f"[fetch] {n}/{total} ({symbol}) rows+={written} "
            f"{rate:.2f} sym/s ETA={eta/60:.1f}min",
            flush=True,
        )

    written = store.sync_bars_sina(end, universe, sleep=args.sleep, progress=progress, force=args.force)
    d, n = store.coverage("stock_daily")
    print(f"[fetch] done +{written} rows in {(time.time()-t0)/60:.1f}min; coverage={d}, {n} symbols", flush=True)


if __name__ == "__main__":
    main()
