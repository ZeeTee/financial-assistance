"""策略实验 CLI：创建并运行（任务书 §21 验收流程）。

示例：
  # 单策略（研究策略，带参数）
  .venv/bin/python scripts/strategy_experiment.py --type single \
      --strategy breakout_quality --start 2026-09-01 --end 2026-12-16 \
      --params '{"breakout_period":20,"volume_ratio":1.5,"min_rps":85,"max_atr_pct":0.08}'
  # 增量：加入 breakout_quality（基线=当前 ACTIVE）
  ... --type incremental --strategy breakout_quality
  # 剔除
  ... --type ablation --strategy rps --baseline rps,turtle,ma_volume,htf
  # 参数网格
  ... --type parameter --strategy breakout_quality \
      --ranges '{"breakout_period":[10,20,30],"min_rps":[75,85]}' --max-combos 6
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sequoia_x.core.config import get_settings  # noqa: E402
from sequoia_x.recommend.store import Store  # noqa: E402
from sequoia_x.strategy.core import ACTIVE, bootstrap_registry  # noqa: E402
from sequoia_x.strategy.experiments import ExperimentManager, ExperimentSpec  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True,
                    choices=["single", "incremental", "ablation", "weight", "parameter"])
    ap.add_argument("--strategy", default=None)
    ap.add_argument("--baseline", default=None, help="逗号分隔；默认用 ACTIVE 集合")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--params", default=None, help="JSON 参数字典")
    ap.add_argument("--weight", action="append", default=None,
                    help="权重覆盖 name=value，可重复")
    ap.add_argument("--ranges", default=None, help="参数网格 JSON")
    ap.add_argument("--max-combos", type=int, default=6)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-run", action="store_true", help="只创建不执行（配合 run_experiment.py）")
    args = ap.parse_args()

    st = get_settings()
    store = Store(st.db_path, boards_cfg=st.boards)
    reg = bootstrap_registry(store, st)
    end = args.end or store.last_completed_trading_day()
    start = args.start or (date.fromisoformat(end) - timedelta(days=92)).isoformat()
    baseline = ([x.strip() for x in args.baseline.split(",") if x.strip()]
                if args.baseline else [r["strategy_id"] for r in reg.list_all()
                                       if r["status"] == ACTIVE])
    params = json.loads(args.params) if args.params else {}
    if args.ranges:
        params = {"ranges": json.loads(args.ranges), "max_combos": args.max_combos}
    weights = {}
    for w in args.weight or []:
        k, _, v = w.partition("=")
        weights[k.strip()] = float(v)

    spec = ExperimentSpec(
        experiment_name=args.name or f"{args.type} {args.strategy or ''}".strip(),
        experiment_type=args.type, start=start, end=end,
        strategy_id=args.strategy, params=params,
        baseline_strategies=baseline,
        experiment_strategies=([s for s in baseline if s != args.strategy]
                               if args.type == "ablation" else
                               (baseline + [args.strategy] if args.strategy and
                                args.type == "incremental" else [])),
        weights=weights,
    )
    mgr = ExperimentManager(store, st)
    exp_id = mgr.create(spec)
    print(f"[exp] created {exp_id} ({args.type}) {start}~{end}", flush=True)
    if args.no_run:
        return 0
    res = mgr.run(exp_id)
    print(f"[exp] {res.get('status')} report={res.get('report')} err={res.get('error')}",
          flush=True)
    return 0 if res.get("status") == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
