"""回测指标：收益、回撤、夏普、胜率、盈亏比、归因、基准对比。"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 244
RISK_FREE = 0.02


def _pct(a: float, b: float) -> float:
    return (a / b - 1.0) * 100 if b else 0.0


def summarize(
    equity: pd.DataFrame,
    trades: pd.DataFrame,
    initial_cash: float,
    rf: float = RISK_FREE,
) -> dict:
    if equity is None or equity.empty:
        return {"ok": False, "reason": "empty equity"}

    eq = equity.copy()
    eq["ret"] = eq["equity"].pct_change().fillna(0.0)
    final = float(eq["equity"].iloc[-1])
    n_days = len(eq)
    total_return = final / initial_cash - 1.0
    years = n_days / TRADING_DAYS_PER_YEAR
    annualized = (1 + total_return) ** (1 / years) - 1 if years > 0 and total_return > -1 else 0.0

    # 回撤
    cummax = eq["equity"].cummax()
    dd = eq["equity"] / cummax - 1.0
    max_dd = float(dd.min()) if len(dd) else 0.0
    dd_days = 0
    longest = 0
    peak = eq["equity"].iloc[0]
    for v in eq["equity"]:
        if v >= peak:
            peak = v
            longest = max(longest, dd_days)
            dd_days = 0
        else:
            dd_days += 1
    longest = max(longest, dd_days)

    # 夏普
    excess = eq["ret"] - rf / TRADING_DAYS_PER_YEAR
    vol = float(eq["ret"].std(ddof=0))
    sharpe = float(excess.mean() / vol * math.sqrt(TRADING_DAYS_PER_YEAR)) if vol > 0 else 0.0

    out: dict = {
        "ok": True,
        "start": str(eq["date"].iloc[0]),
        "end": str(eq["date"].iloc[-1]),
        "days": n_days,
        "initial_cash": round(initial_cash, 2),
        "final_equity": round(final, 2),
        "total_return_pct": round(total_return * 100, 2),
        "annualized_pct": round(annualized * 100, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "max_drawdown_days": longest,
        "sharpe": round(sharpe, 2),
        "avg_exposure_pct": round(float(eq["exposure"].mean()) * 100, 1) if "exposure" in eq else 0.0,
        "trading_days": n_days,
    }

    # 基准
    if "csi300" in eq and eq["csi300"].notna().any():
        bench = eq["csi300"].astype(float)
        # 指数历史可能晚于回测起点（前几行为 NaN）→ 从首个有效值开始算基准
        first_valid = bench.first_valid_index()
        bench = bench.loc[first_valid:]
        b0, b1 = bench.iloc[0], bench.iloc[-1]
        bret = bench.pct_change().fillna(0.0)
        out["benchmark_from"] = str(eq.loc[first_valid, "date"]) if first_valid is not None else None
        out["benchmark_return_pct"] = round(_pct(b1, b0), 2)
        out["excess_return_pct"] = round(out["total_return_pct"] - out["benchmark_return_pct"], 2)
        var = float(bret.var(ddof=0))
        if var > 0:
            beta = float(np.cov(eq["ret"], bret)[0, 1] / var)
            alpha_daily = float(eq["ret"].mean() - beta * bret.mean())
            out["beta"] = round(beta, 2)
            out["alpha_annual_pct"] = round(alpha_daily * TRADING_DAYS_PER_YEAR * 100, 2)

    # 交易统计
    if trades is None or trades.empty:
        out.update({
            "trades": 0, "win_rate_pct": 0.0, "avg_win_pct": 0.0, "avg_loss_pct": 0.0,
            "profit_factor": 0.0, "avg_r": 0.0, "best_pct": 0.0, "worst_pct": 0.0,
            "by_strategy": [], "by_industry": [],
        })
        return out

    t = trades.copy()
    wins = t[t["pnl"] > 0]
    losses = t[t["pnl"] <= 0]
    gross_win = float(wins["pnl"].sum())
    gross_loss = float(-losses["pnl"].sum())
    out.update({
        "trades": int(len(t)),
        "win_rate_pct": round(len(wins) / len(t) * 100, 1),
        "avg_win_pct": round(float(wins["ret_pct"].mean()), 2) if len(wins) else 0.0,
        "avg_loss_pct": round(float(losses["ret_pct"].mean()), 2) if len(losses) else 0.0,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else 0.0,
        "avg_r": round(float(t["r_multiple"].mean()), 2),
        "best_pct": round(float(t["ret_pct"].max()), 2),
        "worst_pct": round(float(t["ret_pct"].min()), 2),
        "avg_hold_days": round(float(t["hold_days"].mean()), 1),
        "total_cost": round(float(t["cost"].sum()), 2),
    })

    # 归因
    def _group(key: str) -> list[dict]:
        if key not in t.columns:
            return []
        g = t.groupby(key).agg(
            pnl=("pnl", "sum"), trades=("pnl", "size"),
            win=("pnl", lambda s: int((s > 0).sum())),
        ).sort_values("pnl", ascending=False)
        return [
            {
                "name": str(k),
                "pnl": round(float(r["pnl"]), 2),
                "trades": int(r["trades"]),
                "win_rate_pct": round(float(r["win"]) / int(r["trades"]) * 100, 1) if r["trades"] else 0.0,
            }
            for k, r in g.iterrows()
        ]

    out["by_industry"] = _group("industry")

    # 策略归因：一笔交易可能命中多个策略，按策略拆开累计
    rows: dict[str, dict] = {}
    for _, r in t.iterrows():
        for s in str(r.get("strategies", "")).split(","):
            s = s.strip()
            if not s:
                continue
            d = rows.setdefault(s, {"name": s, "pnl": 0.0, "trades": 0, "wins": 0})
            d["pnl"] += float(r["pnl"])
            d["trades"] += 1
            d["wins"] += 1 if float(r["pnl"]) > 0 else 0
    out["by_strategy"] = [
        {
            "name": d["name"],
            "pnl": round(d["pnl"], 2),
            "trades": d["trades"],
            "win_rate_pct": round(d["wins"] / d["trades"] * 100, 1) if d["trades"] else 0.0,
        }
        for d in sorted(rows.values(), key=lambda x: -x["pnl"])
    ]
    return out


def monthly(equity: pd.DataFrame) -> list[dict]:
    """按自然月统计收益，用于识别"只有某一个月赚钱"。"""
    if equity is None or equity.empty:
        return []
    eq = equity.copy()
    eq["dt"] = pd.to_datetime(eq["date"])
    eq["month"] = eq["dt"].dt.to_period("M").astype(str)
    out = []
    for month, g in eq.groupby("month"):
        start, end = float(g["equity"].iloc[0]), float(g["equity"].iloc[-1])
        out.append({
            "month": month,
            "ret_pct": round((end / start - 1) * 100, 2) if start else 0.0,
            "days": int(len(g)),
            "end_equity": round(end, 2),
        })
    return out
