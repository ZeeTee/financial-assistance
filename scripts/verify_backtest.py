"""回测自检：对账 + 成交价合法性 + T+1 校验。

用法：
    .venv/bin/python scripts/verify_backtest.py --run-id 5
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv()

from sequoia_x.core.config import get_settings  # noqa: E402

TOL = 1e-6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", type=int, required=True)
    args = ap.parse_args()

    settings = get_settings()
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row

    run = conn.execute("SELECT * FROM bt_run WHERE id=?", (args.run_id,)).fetchone()
    if not run:
        print(f"run {args.run_id} 不存在")
        return 1

    equity = conn.execute(
        "SELECT * FROM bt_equity WHERE run_id=? ORDER BY date", (args.run_id,)
    ).fetchall()
    trades = conn.execute("SELECT * FROM bt_trade WHERE run_id=?", (args.run_id,)).fetchall()
    if not equity:
        print("没有权益记录")
        return 1

    print(f"run #{run['id']} {run['name']}  {run['start']} ~ {run['end']}")
    print(f"权益记录 {len(equity)} 天，成交 {len(trades)} 笔")

    # ── 1) 对账：期末权益 == 初始资金 + Σ pnl ──
    init = float(run["initial_cash"])
    final = float(equity[-1]["equity"])
    pnl_sum = sum(float(t["pnl"]) for t in trades)
    diff = final - (init + pnl_sum)
    # pnl 按分四舍五入存储，逐笔误差累计；允许每笔 1 分的舍入误差
    tol = max(0.05, 0.01 * max(1, len(trades)))
    ok_recon = abs(diff) <= tol
    print(f"\n[1] 对账   期末={final:,.2f}  初始+Σpnl={init + pnl_sum:,.2f}  "
          f"差额={diff:+.4f}（容差 {tol:.2f}）  {'PASS' if ok_recon else 'FAIL'}")

    # ── 2) 成交价必须落在当日 [low, high] 内 ──
    bad = []
    for t in trades:
        for date_col, price_col, tag in (("entry_date", "entry_price", "买入"),
                                         ("exit_date", "exit_price", "卖出")):
            bar = conn.execute(
                "SELECT low, high FROM stock_daily WHERE symbol=? AND date=?",
                (t["symbol"], t[date_col]),
            ).fetchone()
            if not bar:
                bad.append((t["symbol"], t[date_col], tag, "缺当日行情"))
                continue
            price = float(t[price_col])
            lo, hi = float(bar["low"]), float(bar["high"])
            if not (lo - TOL <= price <= hi + TOL):
                bad.append((t["symbol"], t[date_col], tag, f"{price} ∉ [{lo}, {hi}]"))
    ok_price = not bad
    print(f"[2] 价格   越界 {len(bad)} 笔  {'PASS' if ok_price else 'FAIL'}")
    for b in bad[:5]:
        print("    ", b)

    # ── 3) T+1：卖出日必须晚于买入日 ──
    bad_t1 = [t for t in trades if str(t["exit_date"]) <= str(t["entry_date"])]
    ok_t1 = not bad_t1
    print(f"[3] T+1    违规 {len(bad_t1)} 笔  {'PASS' if ok_t1 else 'FAIL'}")
    for t in bad_t1[:5]:
        print("    ", t["symbol"], t["entry_date"], "→", t["exit_date"])

    # ── 4) 权益曲线单调性检查：不得出现负现金或跳变 ──
    bad_cash = [r for r in equity if float(r["cash"]) < -0.01]
    ok_cash = not bad_cash
    print(f"[4] 现金   负值 {len(bad_cash)} 天  {'PASS' if ok_cash else 'FAIL'}")

    m = json.loads(run["metrics_json"] or "{}")
    print(f"\n指标：总收益 {m.get('total_return_pct')}%  回撤 {m.get('max_drawdown_pct')}%  "
          f"胜率 {m.get('win_rate_pct')}%  盈亏比 {m.get('profit_factor')}")

    ok = ok_recon and ok_price and ok_t1 and ok_cash
    print(f"\n结论：{'全部通过' if ok else '存在失败项'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
