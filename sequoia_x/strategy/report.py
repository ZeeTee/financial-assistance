"""Markdown 实验报告（任务书 §14）：落盘 summary.md / metrics.json / config.json / equity.csv。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

REPORT_ROOT = Path("reports/experiments")


def _fmt(v, pct: bool = False) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, (int, float)):
        return f"{v:+.2f}%" if pct else f"{v:,.2f}"
    return str(v)


def _metric_table(rows: list[tuple[str, object, object, object]]) -> str:
    out = ["| 指标 | 基线 | 实验 | 变化 |", "|---|---:|---:|---:|"]
    for name, a, b, d in rows:
        out.append(f"| {name} | {_fmt(a)} | {_fmt(b)} | {_fmt(d)} |")
    return "\n".join(out)


def _standalone_section(s: dict) -> str:
    if not s or s.get("error") or not s.get("n_days"):
        note = (s or {}).get("note") or "无全市场快照（先运行回扫），本节约缺。"
        return f"### 单策略表现\n\n{note}\n"
    lines = ["### 单策略独立预测能力", "",
             f"- 样本：{s.get('n_days')} 个交易日 / {s.get('n_symbols')} 条记录",
             "",
             "| 周期 | IC | Rank IC | IC_IR | 命中均值 | 未命中均值 | 提升 | 命中胜率 | 命中数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for h in (5, 10, 20):
        lines.append(
            f"| T+{h} | {_fmt(s.get(f'ic_{h}d'))} | {_fmt(s.get(f'rank_ic_{h}d'))} | "
            f"{_fmt(s.get(f'ic_ir_{h}d'))} | {_fmt(s.get(f'hit_mean_ret_{h}d'), True)} | "
            f"{_fmt(s.get(f'nonhit_mean_ret_{h}d'), True)} | {_fmt(s.get(f'lift_{h}d'), True)} | "
            f"{_fmt(s.get(f'hit_win_rate_{h}d'))}% | {s.get(f'hit_count_{h}d')} |")
    reg = s.get("by_regime") or {}
    if reg:
        lines += ["", "**分市场状态（T+5 命中均值）**", "", "| 状态 | 样本 | 均值收益 |", "|---|---:|---:|"]
        for k, v in reg.items():
            lines.append(f"| {k} | {v['n']} | {_fmt(v['mean_ret'], True)} |")
    return "\n".join(lines) + "\n"


def _validation_section(val: dict | None) -> str:
    if not val:
        return ""
    if val.get("error"):
        return f"## 稳定性与压力\n\n生成失败：{val['error']}\n"
    lines = ["## 稳定性与压力", "",
             "| 区间 | 收益 | 回撤 | 夏普 |", "|---|---:|---:|---:|"]
    for name, s in (("IS（样本内）", val.get("is")), ("OOS（样本外）", val.get("oos")),
                    ("成本×2", val.get("cost_stress"))):
        if s:
            lines.append(f"| {name} | {_fmt(s.get('total_return_pct'), True)} | "
                         f"{_fmt(s.get('max_drawdown_pct'), True)} | {_fmt(s.get('sharpe'))} |")
    for i, s in enumerate(val.get("rolling") or [], 1):
        if s:
            lines.append(f"| 滚动{i} | {_fmt(s.get('total_return_pct'), True)} | "
                         f"{_fmt(s.get('max_drawdown_pct'), True)} | {_fmt(s.get('sharpe'))} |")
    return "\n".join(lines) + "\n"


def build_markdown(exp: dict, spec, result: dict) -> str:
    t = result.get("type")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    head = [
        f"# 策略实验报告 · {exp.get('experiment_name') or exp['experiment_id']}", "",
        "## 1. 实验基本信息", "",
        "| 项 | 值 |", "|---|---|",
        f"| 实验 ID | `{exp['experiment_id']}` |",
        f"| 类型 | {t} |",
        f"| 组合模式 | {result.get('portfolio_mode', exp.get('portfolio_mode'))} |",
        f"| 区间 | {spec.start} ~ {spec.end} |",
        f"| 初始资金 | {exp.get('initial_cash')} |",
        f"| 基准 | {exp.get('benchmark')} |",
        f"| 代码版本 | {exp.get('code_commit') or '—'} |",
        f"| 数据快照 | {exp.get('data_snapshot') or '—'} |",
        f"| 成本模型 | {exp.get('cost_model_json')} |",
        f"| 生成时间 | {now} |", "",
    ]
    body = []
    if t == "single":
        body.append(_standalone_section(result.get("standalone") or {}))
        p = result.get("portfolio") or {}
        body.append("\n### 单策略组合表现（同资金/同成交模型）\n")
        body.append("| 指标 | 值 |\n|---|---:|\n" + "\n".join(
            f"| {k} | {_fmt(v, k.endswith('_pct'))} |"
            for k, v in p.items() if isinstance(v, (int, float))))
        body.append("")
        body.append(_validation_section(result.get("validation")))
    else:
        cmp_ = result.get("comparison") or {}
        rows = [(k, v.get("baseline"), v.get("experiment"), v.get("delta"))
                for k, v in (cmp_.get("metrics") or {}).items()]
        body.append("## 2. 组合增量表现\n")
        body.append(_metric_table(rows))
        body.append(f"\n- 增量收益：{_fmt(cmp_.get('incremental_return_pp'), True)}"
                    f"\n- 增量夏普：{_fmt(cmp_.get('incremental_sharpe'))}"
                    f"\n- 回撤改善（绝对值）：{_fmt(cmp_.get('drawdown_improvement_pp'), True)}\n")
        sv = result.get("selection_value") or {}
        if sv:
            body.append("## 3. 增量选股价值\n")
            body.append("| 项 | 值 |\n|---|---:|\n" + "\n".join([
                f"| 对比交易日 | {sv.get('days_compared')} |",
                f"| 新增股票数 | {sv.get('added_n')} |",
                f"| 被替换股票数 | {sv.get('removed_n')} |",
                f"| 新增股票 T+{sv.get('horizon')} 均值 | {_fmt(sv.get('added_mean_ret'), True)} |",
                f"| 被替换股票 T+{sv.get('horizon')} 均值 | {_fmt(sv.get('removed_mean_ret'), True)} |",
                f"| **替换 alpha** | **{_fmt(sv.get('replacement_alpha'), True)}** |",
                f"| 共同持有均值 | {_fmt(sv.get('both_mean_ret'), True)} |"]))
            body.append("")
        ov = result.get("overlap") or {}
        if ov.get("pairs"):
            body.append("## 4. 策略互补性（信号重叠）\n")
            body.append("| A | B | A 命中 | B 命中 | 同时命中 | Jaccard | P(B|A) |\n"
                        "|---|---|---:|---:|---:|---:|---:|")
            for p in ov["pairs"][:15]:
                body.append(f"| {p['a']} | {p['b']} | {p['a_n']} | {p['b_n']} | {p['both']} | "
                            f"{_fmt(p['jaccard'])} | {_fmt(p['p_b_given_a'])} |")
            body.append("")
        body.append(_validation_section(result.get("validation")))
        if t == "parameter":
            body.append("## 6. 参数实验\n")
            body.append("| 参数 | 全区间收益 | IS | OOS | OOS 回撤 | OOS 夏普 | 邻域差 |\n"
                        "|---|---:|---:|---:|---:|---:|---:|")
            for r in (result.get("combos") or [])[:20]:
                body.append(f"| {r.get('params')} | {_fmt(r.get('full_return_pct'), True)} | "
                            f"{_fmt(r.get('is_return_pct'), True)} | {_fmt(r.get('oos_return_pct'), True)} | "
                            f"{_fmt(r.get('oos_max_drawdown_pct'), True)} | {_fmt(r.get('oos_sharpe'))} | "
                            f"{_fmt(r.get('neighbor_gap_pp'), True)} |")
            body.append(f"\n> {result.get('note') or ''}\n")
    body.append("## 结论\n")
    body.append("自动结论（仅供人工决策，不修改生产配置）：\n")
    body.append(f"- {result.get('contribution_summary') or _auto_conclusion(result)}")
    body.append("\n- 最终决定：☐ 保留（进 PAPER）  ☐ 继续观察  ☐ 拒绝\n")
    return "\n".join(head + body)


def _auto_conclusion(result: dict) -> str:
    if result.get("type") == "single":
        return "单策略实验，请结合 IC/RankIC 与组合表现判断。"
    cmp_ = result.get("comparison") or {}
    ret = cmp_.get("incremental_return_pp")
    dd = cmp_.get("drawdown_improvement_pp")
    return (f"增量收益 {_fmt(ret, True)}，回撤改善 {_fmt(dd, True)}；"
            "需同时满足样本外为正、参数邻域稳定、成本压力可接受才建议进入 PAPER。")


def write_report(store, exp_id: str, spec, result: dict) -> str:
    exp = None
    with store._conn() as conn:
        r = conn.execute("SELECT * FROM strategy_experiments WHERE experiment_id=?",
                         (exp_id,)).fetchone()
        exp = dict(r) if r else {"experiment_id": exp_id}
    sid = result.get("added") or result.get("removed") or spec.strategy_id or "portfolio"
    outdir = REPORT_ROOT / str(sid) / exp_id
    outdir.mkdir(parents=True, exist_ok=True)
    md = build_markdown(exp, spec, result)
    (outdir / "summary.md").write_text(md, encoding="utf-8")
    (outdir / "metrics.json").write_text(json.dumps(
        {k: v for k, v in result.items() if not isinstance(v, pd.DataFrame)},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (outdir / "config.json").write_text(json.dumps({
        "baseline_config": exp.get("baseline_config_json"),
        "experiment_config": exp.get("experiment_config_json"),
        "backtest_config": exp.get("backtest_config_json"),
        "cost_model": exp.get("cost_model_json"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for key, name in (("equity", "equity.csv"), ("equity_a", "equity_baseline.csv"),
                      ("equity_b", "equity_experiment.csv")):
        df = result.get(key)
        if isinstance(df, pd.DataFrame) and not df.empty:
            df.to_csv(outdir / name, index=False)
    trades = result.get("trades")
    if isinstance(trades, pd.DataFrame) and not trades.empty:
        trades.to_csv(outdir / "trades.csv", index=False)
    return str(outdir / "summary.md")
