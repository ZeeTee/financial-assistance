"""月度样本外评估（方案 §13.2 / 阶段5）：A/B + 稳定性 + 费用成交压力 + 上线建议。

只产出建议，不修改生产配置。建议 cron：每月 1 日 09:00。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sequoia_x.core.config import get_settings  # noqa: E402
from sequoia_x.recommend import oos  # noqa: E402
from sequoia_x.recommend.store import Store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    settings = get_settings()
    store = Store(settings.db_path, boards_cfg=settings.boards)
    as_of = args.as_of or store.last_completed_trading_day()
    if not as_of:
        print("[oos] 无已收盘交易日", flush=True)
        return 0
    validated = oos.validate_pending(store, as_of)
    for v in validated:
        print(f"[oos] 假设 {v['note_id']} ({v['test_key']}) → {v['verdict']}", flush=True)
    report = oos.build_report(store, as_of)
    oos.save_report(store, as_of, report)
    print(f"[oos] 建议: {report['recommendation']} | edge={report.get('edge_pp')} "
          f"discrim={report.get('discrimination_pp')}", flush=True)
    for k, t in report.get("tests", {}).items():
        print(f"  test {k}: {t['verdict']}", flush=True)
    if not args.no_push:
        try:
            from sequoia_x.notify.feishu import FeishuNotifier
            FeishuNotifier(settings).send_oos_report(as_of, report)
            print("[oos] 已推送", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[oos] 推送失败：{exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
