"""回测 CLI：三个月逐日重放，落库并打印报告。

用法：
    .venv/bin/python -m sequoia_x.backtest.run --start 2026-09-07 --end 2026-12-07
    .venv/bin/python -m sequoia_x.backtest.run --start 2026-09-07 --end 2026-12-07 --name v2
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta

from sequoia_x.core.config import get_settings
from sequoia_x.recommend.signals import SignalEngine
from sequoia_x.recommend.store import Store

from . import metrics
from .simulator import Simulator
from .store import BacktestStore


def _fmt_pct(v) -> str:
    return "—" if v is None else f"{v:+.2f}%"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="三个月逐日回测（沪深主板）")
    ap.add_argument("--start", required=True, help="回测起始交易日 YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="回测结束交易日 YYYY-MM-DD")
    ap.add_argument("--name", default=None, help="本次运行名称")
    ap.add_argument("--initial-cash", type=float, default=None)
    ap.add_argument("--load-start", default=None, help="预热数据起始日，默认 start-400 天")
    ap.add_argument("--exposure", type=float, default=None,
                    help="忽略市场闸门，固定仓位上限（0-1），用于对照实验")
    ap.add_argument("--min-weight", type=float, default=0.05, help="最小单票仓位")
    ap.add_argument("--legacy", action="store_true",
                    help="关闭 v2 迭代特性（2R减半/移动止损/冷却/成本闸门/策略开关），复现旧口径")
    ap.add_argument("--trail-atr", type=float, default=None, help="移动止损 ATR 倍数（0=关闭）")
    ap.add_argument("--partial", type=float, default=None, help="2R 减半比例（0=不减半）")
    ap.add_argument("--no-breakeven", action="store_true", help="减半后不把剩余仓位止损上移到成本")
    ap.add_argument("--disabled", default=None, help="逗号分隔的禁用策略；传空字符串表示全部启用")
    ap.add_argument("--min-score", type=float, default=None, help="入选最低分")
    ap.add_argument("--top", type=int, default=None, help="最多持仓数")
    ap.add_argument("--max-new", type=int, default=None, help="每交易日最多新开仓数（0=不限）")
    ap.add_argument("--cooldown", type=int, default=None, help="清仓后冷却交易日")
    ap.add_argument("--slippage", type=float, default=None, help="单边滑点，覆盖配置（敏感性测试用）")
    ap.add_argument("--commission", type=float, default=None, help="单边佣金，覆盖配置")
    args = ap.parse_args(argv)

    settings = get_settings()
    if args.slippage is not None or args.commission is not None:
        settings = settings.model_copy(update={
            **({"slippage": args.slippage} if args.slippage is not None else {}),
            **({"commission": args.commission} if args.commission is not None else {}),
        })
    overrides = {}
    if args.trail_atr is not None:
        overrides["trailing_atr_mult"] = args.trail_atr
    if args.partial is not None:
        overrides["partial_exit_fraction"] = args.partial
    if args.no_breakeven:
        overrides["partial_breakeven"] = False
    if args.disabled is not None:
        overrides["disabled_strategies"] = args.disabled
    if args.min_score is not None:
        overrides["entry_min_score"] = args.min_score
    if args.top is not None:
        overrides["max_positions"] = args.top
    if args.max_new is not None:
        overrides["max_new_per_day"] = args.max_new
    if args.cooldown is not None:
        overrides["reentry_cooldown_days"] = args.cooldown
    if overrides:
        settings = settings.model_copy(update=overrides)

    if args.legacy:
        settings = settings.model_copy(update={
            "partial_exit_fraction": 0.0,
            "reentry_cooldown_days": 0,
            "max_new_per_day": 0,
            "disabled_strategies": "",
            "min_profit_cost_ratio": 0.0,
            "trailing_atr_mult": 0.0,
        })
    store = Store(settings.db_path, boards_cfg=settings.boards)
    init_cash = args.initial_cash or settings.initial_cash

    load_start = args.load_start or (
        date.fromisoformat(args.start) - timedelta(days=400)
    ).isoformat()

    t0 = time.time()
    print(f"[bt] data={settings.db_path} start={args.start} end={args.end}", flush=True)
    engine = SignalEngine(store, load_start=load_start).prepare()
    n_sym = engine.bars["close"].shape[1]
    print(f"[bt] loaded {n_sym} symbols, {len(engine.dates)} bars in {time.time()-t0:.1f}s", flush=True)

    days = store.trading_days(args.start, args.end)
    print(f"[bt] {len(days)} trading days", flush=True)

    def progress(n: int, total: int, equity: float) -> None:
        print(f"[bt] day {n}/{total} equity={equity:,.0f}", flush=True)

    sim = Simulator(store, engine, settings, args.start, args.end, init_cash,
                    exposure_cap=args.exposure)
    result = sim.run(progress=progress)

    equity, trades = result["equity"], result["trades"]
    summary = metrics.summarize(equity, trades, init_cash)
    summary["monthly"] = metrics.monthly(equity)
    summary["coverage"] = {
        "symbols_loaded": n_sym,
        "bars_loaded": len(engine.dates),
        "universe_last_day": summary.get("universe_size"),
    }

    bt_store = BacktestStore(settings.db_path)
    name = args.name or f"{args.start}_{args.end}"
    run_id = bt_store.create_run(
        name=name, start=args.start, end=args.end, initial_cash=init_cash,
        params={
            "risk_per_trade": settings.risk_per_trade,
            "max_single_weight": settings.max_single_weight,
            "max_positions": settings.max_positions,
            "commission": settings.commission,
            "slippage": settings.slippage,
            "stamp_tax": settings.stamp_tax,
            "exposure_cap": args.exposure,
            "min_weight": args.min_weight,
            "legacy": args.legacy,
            "disabled_strategies": settings.disabled_strategies,
            "max_new_per_day": settings.max_new_per_day,
            "reentry_cooldown_days": settings.reentry_cooldown_days,
            "partial_exit_fraction": settings.partial_exit_fraction,
            "trailing_atr_mult": settings.trailing_atr_mult,
            "partial_breakeven": settings.partial_breakeven,
            "entry_min_score": settings.entry_min_score,
            "min_profit_cost_ratio": settings.min_profit_cost_ratio,
            "slippage_used": settings.slippage,
            "commission_used": settings.commission,
        },
    )
    try:
        bt_store.save_result(run_id, equity, trades, result["plans"], summary)
    except Exception as exc:  # noqa: BLE001
        bt_store.mark_failed(run_id, f"save failed: {exc}")
        raise

    print("\n=== 回测结果 ===", flush=True)
    print(f"run_id        {run_id}  ({name})")
    print(f"区间          {summary['start']} ~ {summary['end']}  ({summary['days']} 天)")
    print(f"初始 / 期末   {summary['initial_cash']:,.0f} → {summary['final_equity']:,.0f}")
    print(f"总收益        {_fmt_pct(summary['total_return_pct'])}")
    days = summary.get("days", 0)
    note = "（样本不足，仅供参考）" if days < 200 else ""
    print(f"年化          {_fmt_pct(summary.get('annualized_pct'))}{note}")
    print(f"最大回撤      {_fmt_pct(summary['max_drawdown_pct'])}  持续 {summary.get('max_drawdown_days')} 天")
    print(f"夏普          {summary.get('sharpe')}")
    print(f"成交笔数      {summary.get('trades')}   胜率 {summary.get('win_rate_pct')}%  "
          f"盈亏比 {summary.get('profit_factor')}  平均R {summary.get('avg_r')}")
    print(f"平均仓位      {summary.get('avg_exposure_pct')}%   交易成本 {summary.get('total_cost', 0):,.0f}")
    if "benchmark_return_pct" in summary:
        print(f"沪深300       {_fmt_pct(summary['benchmark_return_pct'])}   "
              f"超额 {_fmt_pct(summary['excess_return_pct'])}  Beta {summary.get('beta')}")
    if summary.get("monthly"):
        print("分月收益      " + "  ".join(
            f"{m['month']}: {_fmt_pct(m['ret_pct'])}" for m in summary["monthly"]
        ))
    if summary.get("by_strategy"):
        print("策略归因      " + "  ".join(
            f"{s['name']}:{s['pnl']:+.0f}({s['trades']}笔)" for s in summary["by_strategy"]
        ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
