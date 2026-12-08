"""把日度计划渲染成 Markdown 日报（与飞书卡片共用同一份数据）。"""

from __future__ import annotations

from datetime import date


def _pct(v) -> str:
    return "—" if v is None else f"{v:.2f}%"


def render_markdown(plan: dict) -> str:
    m = plan.get("market") or {}
    b = m.get("breadth") or {}
    lines = [
        f"# 交易策略 · {plan.get('trade_date')}",
        "",
        f"> 信号日 {plan.get('as_of')} 收盘 · 生成于 {plan.get('generated_at')} · "
        f"股票池 {plan.get('universe')} 只（沪深主板）",
        "",
        "## 市场状态",
        "",
        f"- 沪深300：{m.get('csi300_close')}（MA20 {m.get('ma20')} / MA60 {m.get('ma60')}）",
        f"- 判定：**{m.get('regime')}** — {m.get('note')}",
        f"- 宽度：涨 {b.get('up')} / 跌 {b.get('down')}，涨停 {b.get('limit_up')}，"
        f"跌停 {b.get('limit_down')}，60 日新高 {b.get('new_high_60')}",
        f"- 总仓位上限：**{m.get('max_exposure_pct')}%** · 计划持仓 "
        f"{len(plan.get('orders') or [])} 只 · 现金目标 {plan.get('cash_target_pct')}%",
        "",
    ]

    orders = plan.get("orders") or []
    if orders:
        lines += [
            "## 今日买入",
            "",
            "| 代码 | 名称 | 行业 | 评分 | 权重 | 买入区间 | 止损 | 目标1 | 目标2 | 持有 | 策略 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for o in orders:
            lines.append(
                f"| {o['symbol']} | {o['name']} | {o['industry']} | {o['score']:.2f} | "
                f"{o['weight']*100:.1f}% | {o['entry_low']:.2f}–{o['entry_high']:.2f} | "
                f"{o['stop']:.2f} | {o['target1']:.2f} | {o['target2']:.2f} | "
                f"{o['horizon_days']}d | {','.join(o['strategies'])} |"
            )
        lines += [
            "",
            "> 执行规则：开盘价高于买入区间上沿则放弃；涨停开盘买不到；T+1 当日不可卖出。",
            "",
        ]
    else:
        lines += ["## 今日买入", "", "无符合条件的标的（空仓或市场闸门压制）。", ""]

    positions = plan.get("positions") or []
    if positions:
        lines += ["## 持仓处理", "", "| 代码 | 当前权重 |", "|---|---|"]
        lines += [f"| {p['symbol']} | {p.get('weight', 0)*100:.1f}% |" for p in positions]
        lines.append("")

    watch = plan.get("watchlist") or []
    if watch:
        lines += ["## 观察名单", ""]
        lines += [f"- {w['symbol']} {w['name']}（{w['score']:.2f}）" for w in watch]
        lines.append("")

    f = plan.get("filters") or {}
    if f:
        lines += [
            "## 过滤统计",
            "",
            f"快照 {f.get('before')} 只 → 剔除 ST {f.get('st')}、次新 {f.get('new_stock')}、"
            f"低流动性 {f.get('low_liquidity')}、一字板 {f.get('one_word')} → 保留 {f.get('after')} 只",
            "",
        ]

    lines += [
        "---",
        "",
        "> 本报告由规则引擎生成，非投资建议。样本内回测与实盘表现可能显著不同，"
        "请先纸上跟踪足够长的周期再考虑真实资金。",
    ]
    return "\n".join(lines)


def write_report(plan: dict, out_dir: str = "data/reports") -> str:
    from pathlib import Path

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    day = plan.get("trade_date") or date.today().isoformat()
    path = Path(out_dir) / f"{day}.md"
    path.write_text(render_markdown(plan), encoding="utf-8")
    return str(path)
