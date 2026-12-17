"""评分加减分项逐项验证（任务书 §9 / 优化方案 §9.1）。

用法：
    .venv/bin/python scripts/score_factor_check.py --window 120 --horizon 5
    输出各特征分桶的未来收益、Rank IC，以及 8 条加减分规则的应用/未应用差额。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sequoia_x.core.config import get_settings  # noqa: E402
from sequoia_x.recommend.store import Store  # noqa: E402
from sequoia_x.strategy import score_factors as sf  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--horizon", type=int, default=5)
    args = ap.parse_args()
    st = get_settings()
    store = Store(st.db_path, boards_cfg=st.boards)
    as_of = args.as_of or store.last_completed_trading_day()
    stats = sf.compute_score_factor_stats(store, as_of, windows=(args.window,),
                                          horizon=args.horizon)
    sf.save_score_factor_stats(store, as_of, stats)
    d = sf.latest_score_factor_stats(store, window=args.window, horizon=args.horizon)
    print(f"[score] as_of={as_of} window={args.window} T+{args.horizon} 行数={len(stats)}")
    cur = None
    for r in d["factors"]:
        if r["factor"] != cur:
            cur = r["factor"]
            print(f"\n{r['factor']:14} IC={r['ic']} 判定={r['verdict']}")
            print("  分桶            n       均值超额   胜率")
        print(f"  {r['bucket']:14} {r['n']:>7} {r['mean_excess']:+8.2f}% {r['win_rate']:5.1f}%")
    print("\n加减分规则（应用 vs 未应用的 T+5 超额差）")
    print(f"{'规则':22} {'权重':>5} {'占比':>6} {'差额':>8}  判定")
    for r in d["rules"]:
        lift = r["mean_excess"] if r["mean_excess"] is not None else 0.0
        print(f"{r['key']:22} {r.get('weight', 0):+5.1f} {r.get('share') or 0:5.1f}% "
              f"{lift:+8.2f}  {r['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
