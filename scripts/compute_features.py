#!/usr/bin/env python3
"""批量计算特征表。

用法：
    .venv/bin/python scripts/compute_features.py --start 2026-12-01 --end 2026-12-08
    .venv/bin/python scripts/compute_features.py --days 5   # 最近 N 个交易日
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta

sys.path.insert(0, ".")

from sequoia_x.core.config import get_settings
from sequoia_x.recommend.features import FeatureEngine
from sequoia_x.recommend.signals import SignalEngine
from sequoia_x.recommend.store import Store


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--days", type=int, default=0, help="最近 N 个交易日（与 start/end 互斥）")
    args = ap.parse_args()

    settings = get_settings()
    store = Store(settings.db_path, boards_cfg=settings.boards)

    if args.days > 0:
        end = store.last_completed_trading_day(date.today())
        days = store.trading_days(
            (date.fromisoformat(end) - timedelta(days=args.days * 2)).isoformat(), end
        )[-args.days:]
    else:
        start = args.start or "2026-12-01"
        end = args.end or date.today().isoformat()
        days = store.trading_days(start, end)

    if not days:
        print("无交易日")
        return 1

    load_start = (date.fromisoformat(days[0]) - timedelta(days=400)).isoformat()
    sig = SignalEngine(store, load_start=load_start).prepare()
    fe = FeatureEngine(store, sig, settings)

    t0 = time.time()
    total = 0
    for i, d in enumerate(days):
        t1 = time.time()
        df = fe.compute(d)
        n = fe.save(d, df)
        total += n
        elapsed = time.time() - t0
        rate = (i + 1) / elapsed if elapsed > 0 else 0
        eta = (len(days) - i - 1) / rate if rate > 0 else 0
        print(
            f"[{i+1}/{len(days)}] {d}: {n} stocks, "
            f"{time.time()-t1:.1f}s, ETA {eta/60:.1f}min",
            flush=True,
        )

    print(f"\nDone: {total} rows in {time.time()-t0:.0f}s ({len(days)} days)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
