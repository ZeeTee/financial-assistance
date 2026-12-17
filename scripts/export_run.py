#!/usr/bin/env python3
"""把一次回测的完整记录导出成文件（CSV / JSON / Markdown）。

用法：
    .venv/bin/python scripts/export_run.py --run-id 17 --out records/v1_3y

产物：
    summary.md      人类可读报告（参数、指标、分月、归因、最好/最差交易）
    trades.csv      每一笔成交（含减半/余仓多条腿）
    equity.csv      每日权益、现金、持仓市值、仓位、基准、回撤
    monthly.csv     分月收益
    attribution.csv 策略与行业归因
    meta.json       运行参数与数据口径
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from sequoia_x.core.config import get_settings


def _fmt(v, suffix="") -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:+.2f}{suffix}" if suffix == "%" else f"{v:,.2f}{suffix}"
    return f"{v}{suffix}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--db", default=None)
    args = ap.parse_args()

    db = args.db or get_settings().db_path
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    run = conn.execute("SELECT * FROM bt_run WHERE id=?", (args.run_id,)).fetchone()
    if not run:
        print(f"run {args.run_id} 不存在")
        return 1

    params = json.loads(run["params"] or "{}")
    metrics = json.loads(run["metrics_json"] or "{}")
    equity = pd.read_sql(
        "SELECT date,equity,cash,position_value,positions,exposure,csi300,drawdown "
        "FROM bt_equity WHERE run_id=? ORDER BY date", conn, params=(args.run_id,))
    trades = pd.read_sql(
        "SELECT symbol,name,industry,strategies,entry_date,entry_price,qty,exit_date,"
        "exit_price,exit_reason,pnl,ret_pct,r_multiple,cost,hold_days "
        "FROM bt_trade WHERE run_id=? ORDER BY entry_date, exit_date", conn, params=(args.run_id,))
    n_plans = conn.execute(
        "SELECT COUNT(*) FROM bt_plan WHERE run_id=?", (args.run_id,)).fetchone()[0]

    equity.to_csv(out / "equity.csv", index=False, encoding="utf-8-sig")
    trades.to_csv(out / "trades.csv", index=False, encoding="utf-8-sig")

    monthly = pd.DataFrame(metrics.get("monthly", []))
    monthly.to_csv(out / "monthly.csv", index=False, encoding="utf-8-sig")

    rows = []
    for s in metrics.get("by_strategy", []):
        rows.append({"dim": "strategy", **s})
    for s in metrics.get("by_industry", []):
        rows.append({"dim": "industry", **s})
    pd.DataFrame(rows).to_csv(out / "attribution.csv", index=False, encoding="utf-8-sig")

    meta = {
        "run_id": run["id"], "name": run["name"],
        "start": run["start"], "end": run["end"],
        "initial_cash": run["initial_cash"],
        "status": run["status"], "created_at": run["created_at"],
        "params": params,
        "data": {
            "db": db,
            "first_date": equity["date"].min() if not equity.empty else None,
            "last_date": equity["date"].max() if not equity.empty else None,
            "trading_days": int(len(equity)),
            "plans_recorded": int(n_plans),
        },
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "notes": [
            "后复权口径；股票池为当前沪深主板（存在幸存者偏差）",
            "成交价按 T+1 开盘/止损/目标/到期模型；含佣金、印花税、滑点、最低佣金 5 元",
            "回测为样本内，不能代表未来收益",
        ],
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── summary.md ──
    lines = [
        f"# 回测记录 · {run['name']}（run #{run['id']}）",
        "",
        f"- 区间：**{metrics.get('start')} ~ {metrics.get('end')}**（{metrics.get('days')} 个交易日）",
        f"- 初始资金：**{run['initial_cash']:,.0f}** → 期末 **{metrics.get('final_equity', 0):,.0f}**",
        f"- 总收益：**{_fmt(metrics.get('total_return_pct'), '%')}**　年化：{_fmt(metrics.get('annualized_pct'), '%')}",
        f"- 最大回撤：{_fmt(metrics.get('max_drawdown_pct'), '%')}（持续 {metrics.get('max_drawdown_days')} 天）"
        f"　夏普：{metrics.get('sharpe')}",
        f"- 成交：**{metrics.get('trades')} 笔腿**，胜率 {metrics.get('win_rate_pct')}%，"
        f"盈亏比 {metrics.get('profit_factor')}，平均R {metrics.get('avg_r')}",
        f"- 平均仓位：{metrics.get('avg_exposure_pct')}%　累计交易成本：{metrics.get('total_cost', 0):,.0f}",
    ]
    if "benchmark_return_pct" in metrics:
        lines.append(
            f"- 沪深300：{_fmt(metrics.get('benchmark_return_pct'), '%')}"
            f"　超额：{_fmt(metrics.get('excess_return_pct'), '%')}"
            f"　Beta：{metrics.get('beta')}"
            + (f"（基准自 {metrics['benchmark_from']} 起，指数数据起点不同）"
               if metrics.get("benchmark_from") and metrics["benchmark_from"] > str(metrics.get("start")) else "")
        )
    lines += ["", "## 参数", "", "```json", json.dumps(params, ensure_ascii=False, indent=2), "```", ""]

    if not equity.empty:
        eq = equity.copy()
        eq["year"] = pd.to_datetime(eq["date"]).dt.year
        lines += ["## 年度拆分", "", "| 年份 | 期初 | 期末 | 收益 |", "|---|---|---|---|"]
        for year, g in eq.groupby("year"):
            a, b = float(g["equity"].iloc[0]), float(g["equity"].iloc[-1])
            lines.append(f"| {year} | {a:,.0f} | {b:,.0f} | {(b/a-1)*100:+.2f}% |")
        lines.append("")

    if not monthly.empty:
        lines += ["## 分月收益", "", "| 月份 | 收益 | 交易日 | 期末权益 |", "|---|---|---|---|"]
        for _, m in monthly.iterrows():
            lines.append(f"| {m['month']} | {_fmt(m['ret_pct'], '%')} | {m['days']} | {m['equity'] if 'equity' in m else m.get('end_equity', 0):,.0f} |")
        lines.append("")

    if metrics.get("by_strategy"):
        lines += ["## 策略归因", "", "| 策略 | 盈亏 | 笔数 | 胜率 |", "|---|---|---|---|"]
        for s in metrics["by_strategy"]:
            lines.append(f"| {s['name']} | {s['pnl']:+,.0f} | {s['trades']} | {s['win_rate_pct']}% |")
        lines.append("")

    if metrics.get("by_industry"):
        lines += ["## 行业归因（前 10）", "", "| 行业 | 盈亏 | 笔数 | 胜率 |", "|---|---|---|---|"]
        for s in metrics["by_industry"][:10]:
            lines.append(f"| {s['name']} | {s['pnl']:+,.0f} | {s['trades']} | {s['win_rate_pct']}% |")
        lines.append("")

    if not trades.empty:
        best = trades.nlargest(5, "pnl")
        worst = trades.nsmallest(5, "pnl")
        lines += ["## 最赚的 5 笔", "", "| 代码 | 名称 | 买入 | 卖出 | 收益 | 盈亏 | 原因 |", "|---|---|---|---|---|---|---|"]
        for _, t in best.iterrows():
            lines.append(f"| {t['symbol']} | {t['name']} | {t['entry_date']} | {t['exit_date']} | "
                         f"{_fmt(t['ret_pct'], '%')} | {t['pnl']:+,.0f} | {t['exit_reason']} |")
        lines += ["", "## 最亏的 5 笔", "", "| 代码 | 名称 | 买入 | 卖出 | 收益 | 盈亏 | 原因 |", "|---|---|---|---|---|---|---|"]
        for _, t in worst.iterrows():
            lines.append(f"| {t['symbol']} | {t['name']} | {t['entry_date']} | {t['exit_date']} | "
                         f"{_fmt(t['ret_pct'], '%')} | {t['pnl']:+,.0f} | {t['exit_reason']} |")
        lines.append("")

    lines += [
        "## 数据口径与免责",
        "",
        "- 后复权日线（新浪），股票池为当前沪深主板 3000+ 只，**存在幸存者偏差**（不含退市股历史）。",
        "- 成交模型：T 日收盘出信号、T+1 开盘限价成交；一字板不成交；T+1 规则；含佣金/印花税/滑点/最低佣金 5 元。",
        "- 本记录为样本内回测，**不构成投资建议**。",
        "",
        f"文件：`trades.csv`（{len(trades)} 行）、`equity.csv`（{len(equity)} 行）、"
        f"`monthly.csv`、`attribution.csv`、`meta.json`（计划快照 {n_plans} 天在 SQLite `bt_plan`）。",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"已导出到 {out}/")
    for f in sorted(out.iterdir()):
        print(f"  {f.name:16s} {f.stat().st_size/1024:8.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
