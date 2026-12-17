"""执行已创建的实验（由 API 或 CLI 触发）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sequoia_x.core.config import get_settings  # noqa: E402
from sequoia_x.recommend.store import Store  # noqa: E402
from sequoia_x.strategy.experiments import ExperimentManager  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-id", required=True)
    args = ap.parse_args()
    st = get_settings()
    store = Store(st.db_path, boards_cfg=st.boards)
    res = ExperimentManager(store, st).run(args.experiment_id)
    print(f"[exp] {res.get('status')} {args.experiment_id} report={res.get('report')} "
          f"err={res.get('error')}", flush=True)
    return 0 if res.get("status") == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
