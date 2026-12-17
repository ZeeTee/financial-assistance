"""一次性初始化 / 日常增量：元数据 + 交易日历 + 指数 + 沪深主板日线。

用法：
    .venv/bin/python scripts/seed_data.py              # 全量（可重复执行，自动续传）
    .venv/bin/python scripts/seed_data.py --bars-only  # 只补日线（日常 01:00 用）
    .venv/bin/python scripts/seed_data.py --start 2024-01-01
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
    ap.add_argument("--start", default="2024-01-01", help="后复权日线起始日期")
    ap.add_argument("--bars-only", action="store_true", help="只补日线，不动元数据/日历")
    ap.add_argument("--no-raw", action="store_true", help="跳过不复权日线")
    args = ap.parse_args()

    settings = get_settings()
    store = Store(settings.db_path, boards_cfg=settings.boards)
    today = date.today()
    end = today.isoformat()
    t0 = time.time()

    print(f"[seed] db={settings.db_path} end={end}", flush=True)

    if not args.bars_only:
        store.sync_calendar(
            start=(date.fromisoformat(args.start) - timedelta(days=400)).isoformat(),
            end=(today + timedelta(days=60)).isoformat(),
        )
        print(f"[seed] calendar {time.time()-t0:.0f}s", flush=True)

        n = store.sync_meta(with_industry=True)
        print(f"[seed] meta={n} {time.time()-t0:.0f}s", flush=True)

        store.sync_index(end, start=args.start)
        print(f"[seed] index {time.time()-t0:.0f}s", flush=True)

    universe = store.universe()
    print(f"[seed] universe={len(universe)} (boards={settings.boards}, 非 ST, 未退市)", flush=True)
    if not universe:
        print("[seed] 股票池为空，检查 sync_meta 是否成功", flush=True)
        return

    t = time.time()
    n = store.sync_through(
        end, universe, bars_start=args.start, raw_days=120 if not args.no_raw else 0
    )
    print(f"[seed] bars +{n['hfq']} hfq, +{n['raw']} raw in {time.time()-t:.0f}s", flush=True)

    for table in ("stock_daily", "stock_daily_raw"):
        d, c = store.coverage(table)
        print(f"[seed] {table}: max_date={d} symbols={c}", flush=True)
    print(f"[seed] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
