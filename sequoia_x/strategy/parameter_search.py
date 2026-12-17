"""参数实验（任务书 §9）：网格 + 邻域稳定性 + IS/OOS，不只报最优。"""

from __future__ import annotations

import itertools
from datetime import date, timedelta

import numpy as np

from . import analytics


def generate_grid(ranges: dict[str, list], max_combos: int = 6) -> list[dict]:
    """生成参数组合；超过上限直接报错（禁止无上限生成，§9.3）。"""
    if not ranges:
        return []
    names = list(ranges)
    combos = [dict(zip(names, vals)) for vals in itertools.product(*[ranges[n] for n in names])]
    if len(combos) > max_combos:
        raise ValueError(f"组合数 {len(combos)} 超过上限 {max_combos}，请缩小范围")
    return combos


def _split(start: str, end: str, ratio: float = 0.6) -> tuple[str, str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    mid = d0 + timedelta(days=int((d1 - d0).days * ratio))
    return mid.isoformat(), mid.isoformat()


def _neighbors(combo: dict, ranges: dict[str, list]) -> list[dict]:
    """邻域：单参数取相邻档位，其余不变。"""
    out = []
    for k, vals in ranges.items():
        if combo.get(k) not in vals:
            continue
        i = vals.index(combo[k])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                n = dict(combo)
                n[k] = vals[j]
                out.append(n)
    return out


def run_parameter_search(runner, spec) -> dict:
    """对带参数的研究策略做网格实验，并给出 IS/OOS 与邻域稳定性。"""
    cfg = spec.params or {}
    ranges = cfg.get("ranges") or {}
    max_combos = int(cfg.get("max_combos") or 6)
    combos = generate_grid(ranges, max_combos)
    if not combos:
        raise ValueError("缺少参数范围 ranges")
    split, _ = _split(spec.start, spec.end)
    strat = spec.strategy_id
    engine = runner.engine

    rows = []
    for combo in combos:
        engine.strategy_params[strat] = combo
        try:
            full_runner = type(runner)(runner.store, engine, runner.settings,
                                       spec.start, spec.end, runner.initial_cash)
            full = full_runner.run_portfolio([strat])["summary"]
            is_runner = type(runner)(runner.store, engine, runner.settings,
                                     spec.start, split, runner.initial_cash)
            oos_runner = type(runner)(runner.store, engine, runner.settings,
                                      split, spec.end, runner.initial_cash)
            is_sum = is_runner.run_portfolio([strat])["summary"]
            oos_sum = oos_runner.run_portfolio([strat])["summary"]
        except Exception as exc:  # noqa: BLE001
            rows.append({"params": combo, "error": str(exc)})
            continue
        rows.append({
            "params": combo,
            "full_return_pct": full.get("total_return_pct"),
            "full_max_drawdown_pct": full.get("max_drawdown_pct"),
            "full_sharpe": full.get("sharpe"),
            "full_trades": full.get("trades"),
            "is_return_pct": is_sum.get("total_return_pct"),
            "oos_return_pct": oos_sum.get("total_return_pct"),
            "oos_max_drawdown_pct": oos_sum.get("max_drawdown_pct"),
            "oos_sharpe": oos_sum.get("sharpe"),
        })

    ok = [r for r in rows if "error" not in r and r.get("oos_return_pct") is not None]
    # 邻域稳定性：|本组合 IS 收益 − 邻居 IS 收益均值| 越小越稳
    by_key = {tuple(sorted(r["params"].items())): r for r in ok}
    for r in ok:
        nb = [by_key.get(tuple(sorted(n.items()))) for n in _neighbors(r["params"], ranges)]
        vals = [x["is_return_pct"] for x in nb if x and x.get("is_return_pct") is not None]
        r["neighbor_is_mean"] = round(float(np.mean(vals)), 3) if vals else None
        r["neighbor_gap_pp"] = (round(abs(r["is_return_pct"] - float(np.mean(vals))), 3)
                               if vals and r.get("is_return_pct") is not None else None)
    ok.sort(key=lambda r: -(r.get("oos_return_pct") or -999))
    return {
        "type": "parameter", "strategy_id": strat, "split_date": split,
        "ranges": ranges, "combos": rows,
        "best_oos": ok[0] if ok else None,
        "top3_oos": ok[:3],
        "note": "排序依据样本外收益；邻域稳定性见 neighbor_gap_pp（越小越稳）。",
    }
