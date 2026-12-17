"""每周策略研究（方案 §8.5）：回扫历史信号 → 因子统计 → LLM 提假设 → 落库 + 推送。

- 回扫是**增量**的：只扫 signal_scan 里还没有的交易日（首次约 250 天 ≈ 17 分钟）；
- 统计只用已成熟样本；LLM 失败时统计仍落库（降级不阻塞）；
- 建议 cron：每周六 10:00（非交易日，研究已结算数据）。
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from sequoia_x.core.config import get_settings  # noqa: E402
from sequoia_x.recommend import factor_analytics as fa  # noqa: E402
from sequoia_x.recommend import oos, regime, research  # noqa: E402
from sequoia_x.recommend.signals import SignalEngine  # noqa: E402
from sequoia_x.recommend.store import Store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--rescan", action="store_true", help="强制重扫全部窗口（默认增量）")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--scan-days", type=int, default=250)
    args = ap.parse_args()

    settings = get_settings()
    store = Store(settings.db_path, boards_cfg=settings.boards)
    as_of = args.as_of or store.last_completed_trading_day()
    if not as_of:
        print("[research] 无已收盘交易日", flush=True)
        return 0

    days = store.trading_days("2000-01-01", as_of)
    scan_dates = days[-args.scan_days:]
    with store._conn() as conn:
        have = {r[0] for r in conn.execute("SELECT DISTINCT signal_date FROM signal_scan")}
    new_dates = scan_dates if args.rescan else [d for d in scan_dates if d not in have]
    print(f"[research] as_of={as_of} 窗口{len(scan_dates)}天 待扫{len(new_dates)}天", flush=True)

    if new_dates:
        load_start = (date.fromisoformat(new_dates[0]) - timedelta(days=500)).isoformat()
        engine = SignalEngine(store, load_start=load_start).prepare()
        n = fa.scan_signal_outcomes(store, engine, new_dates, as_of)
        print(f"[research] 回扫写入 {n} 行信号样本", flush=True)
    settled = fa.settle_signal_scan(store, as_of)
    print(f"[research] 补结算 {settled['settled']} 行", flush=True)

    stats = fa.calculate_factor_stats(store, as_of)
    saved = fa.save_factor_snapshot(store, as_of, stats)
    print(f"[research] 因子统计 {saved} 组已落库", flush=True)

    # 评分加减分项验证（优化方案 §9.1）：每周刷新一次
    try:
        from sequoia_x.strategy import score_factors as sf

        srows = sf.compute_score_factor_stats(store, as_of)
        sf.save_score_factor_stats(store, as_of, srows)
        print(f"[research] 评分项验证 {len(srows)} 行已落库", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[research] 评分项验证失败：{exc}", flush=True)

    summary = fa.latest_factor_summary(store, horizon=5, window=120)
    idx = store.load_index(start=(date.fromisoformat(as_of) - timedelta(days=200)).isoformat())
    market = regime.market_state(idx, pd.DataFrame(), as_of,
                                 gate_mode=settings.market_gate_mode,
                                 warn_exposure=settings.market_gate_warn_exposure_pct / 100)

    hypotheses: list[dict] = []
    if not args.no_llm:
        try:
            from openai import OpenAI

            client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                            api_key=os.environ["QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY"],
                            timeout=settings.llm_timeout_seconds)
            raw = research.analyze_factor_performance(
                client, os.environ.get("LLM_MODEL", "qwen3.7-plus"), summary, market)
            hypotheses = research.validate_hypotheses(raw, as_of)
            research.save_research_notes(store, as_of, hypotheses)
            print(f"[research] LLM 假设 {len(hypotheses)} 条已落库", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[research] LLM 研究降级（统计已保存）：{exc}", flush=True)

    # 阶段4：对带 test_key 的假设跑预注册 IS/OOS 验证，更新状态（不改生产配置）
    validated = oos.validate_pending(store, as_of)
    if validated:
        print("[research] 假设验证: " + ", ".join(
            f"{v['note_id']}={v['verdict']}" for v in validated), flush=True)
    report = oos.build_report(store, as_of)
    oos.save_report(store, as_of, report)
    print(f"[research] OOS 上线建议: {report['recommendation']}", flush=True)

    # 头条：样本达标的单因子，按超额排序
    headline = []
    for k, v in sorted(summary.get("factors", {}).items(),
                       key=lambda kv: -(kv[1].get("mean_excess") or 0)):
        if "@" in k or "+" in k or k.startswith(("count=", "regime:")):
            continue
        headline.append((k, v))
        if len(headline) >= 6:
            break

    if not args.no_push:
        try:
            from sequoia_x.notify.feishu import FeishuNotifier

            FeishuNotifier(settings).send_research_notes(
                as_of, research.latest_research_notes(store, limit=3), headline, market,
                recommendation=report["recommendation"])
            print("[research] 研究周报已推送", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[research] 推送失败：{exc}", flush=True)

    for k, v in headline:
        print(f"  {k:16} n={v['n']:4} 均值{v['mean_ret']:+6.2f}% 超额{v['mean_excess']:+6.2f}% 胜率{v['win_rate']:5.1f}%",
              flush=True)
    print("[research] 完成", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
