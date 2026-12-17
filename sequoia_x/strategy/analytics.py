"""策略评估指标（任务书 §7.1/§7.4/§15）。

全部基于已落库的样本与回测结果，纯计算、可复现：
- 单策略：IC / Rank IC / 五分位 / 命中vs未命中 / 分 regime / 分月；
- 互补性：Jaccard 重叠、条件命中、联合收益；
- 组合：复用 backtest.metrics.summarize，补 Sortino 与换手率。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sequoia_x.backtest import metrics as bt_metrics
from sequoia_x.recommend import factor_analytics as fa

TRADING_DAYS = 244
HORIZONS = (5, 10, 20)


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4)


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def _load_universe(store, start: str, end: str) -> pd.DataFrame:
    with store._conn() as conn:
        df = pd.read_sql(
            "SELECT signal_date, symbol, signal_mask, ret_5d, ret_10d, ret_20d "
            "FROM signal_universe WHERE signal_date>=? AND signal_date<=?",
            conn, params=(start, end))
    return df


def standalone_signal_metrics(store, strategy_id: str, start: str, end: str,
                              min_obs: int = 30) -> dict:
    """单策略独立预测能力：IC/RankIC/分位/命中对比/分 regime/分月。"""
    bit = fa.BIT.get(strategy_id)
    if bit is None:
        return {"strategy_id": strategy_id, "n_days": 0,
                "note": "研究策略暂无全市场快照位（IC/分位需注册为信号或回填 signal_history）；"
                        "组合指标仍有效"}
    df = _load_universe(store, start, end)
    if df.empty:
        return {"strategy_id": strategy_id, "n_days": 0, "note": "无全市场快照（先跑回扫）"}
    df["hit"] = (df["signal_mask"].astype(np.int64) & bit) != 0
    out: dict = {"strategy_id": strategy_id, "start": start, "end": end,
                 "n_days": int(df["signal_date"].nunique()),
                 "n_symbols": int(len(df))}
    regimes = fa._regime_by_date(store, start=start)
    by_regime: dict[str, list] = {}
    by_month: dict[str, list] = {}
    for h in HORIZONS:
        col = f"ret_{h}d"
        ics, rics, hits_ret, non_ret = [], [], [], []
        for d, g in df.groupby("signal_date"):
            g = g.dropna(subset=[col])
            if len(g) < min_obs:
                continue
            s = g["hit"].astype(float).to_numpy()
            r = g[col].to_numpy(dtype=float)
            ic, ric = _pearson(s, r), _spearman(s, r)
            if ic is not None:
                ics.append(ic)
            if ric is not None:
                rics.append(ric)
            hits_ret.extend(r[s > 0])
            non_ret.extend(r[s == 0])
        out[f"ic_{h}d"] = round(float(np.mean(ics)), 4) if ics else None
        out[f"rank_ic_{h}d"] = round(float(np.mean(rics)), 4) if rics else None
        out[f"ic_ir_{h}d"] = (round(float(np.mean(ics) / np.std(ics)), 3)
                             if len(ics) > 1 and np.std(ics) > 0 else None)
        out[f"hit_mean_ret_{h}d"] = round(float(np.mean(hits_ret)), 3) if hits_ret else None
        out[f"nonhit_mean_ret_{h}d"] = round(float(np.mean(non_ret)), 3) if non_ret else None
        out[f"lift_{h}d"] = (round(out[f"hit_mean_ret_{h}d"] - out[f"nonhit_mean_ret_{h}d"], 3)
                            if hits_ret and non_ret else None)
        out[f"hit_win_rate_{h}d"] = (round(float((np.array(hits_ret) > 0).mean() * 100), 1)
                                     if hits_ret else None)
        out[f"hit_count_{h}d"] = len(hits_ret)
        # 分位数（按强度=命中/未命中排序，二值信号实际是两组）
        if hits_ret and non_ret:
            out[f"q_spread_{h}d"] = out[f"lift_{h}d"]
        if h == 5:
            sub = df.dropna(subset=[col]).copy()
            sub["regime"] = sub["signal_date"].map(regimes)
            for reg, g in sub.groupby("regime"):
                by_regime[reg] = by_regime.get(reg, [])
                by_regime[reg].extend(g.loc[g["hit"], col].tolist())
            for m, g in sub.groupby(sub["signal_date"].str[:7]):
                by_month[m] = by_month.get(m, [])
                by_month[m].extend(g.loc[g["hit"], col].tolist())
    out["by_regime"] = {
        k: {"n": len(v), "mean_ret": round(float(np.mean(v)), 3) if v else None}
        for k, v in by_regime.items() if v}
    out["by_month"] = {
        k: {"n": len(v), "mean_ret": round(float(np.mean(v)), 3) if v else None}
        for k, v in sorted(by_month.items()) if v}
    return out


def overlap_metrics(store, strategy_ids: list[str], start: str, end: str) -> dict:
    """信号重叠：Jaccard、条件命中率（§7.4）。"""
    with store._conn() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT signal_date, symbol, signal_mask FROM signal_scan "
            "WHERE signal_date>=? AND signal_date<=?", (start, end))]
    if not rows:
        return {"strategies": strategy_ids, "pairs": [], "note": "无命中样本"}
    df = pd.DataFrame(rows)
    masks = df["signal_mask"].to_numpy(dtype=np.int64)
    pairs = []
    for i, a in enumerate(strategy_ids):
        for b in strategy_ids[i + 1:]:
            ba, bb = fa.BIT.get(a), fa.BIT.get(b)
            if not ba or not bb:
                continue
            sa = (masks & ba) != 0
            sb = (masks & bb) != 0
            inter = int((sa & sb).sum())
            union = int((sa | sb).sum())
            pairs.append({
                "a": a, "b": b, "a_n": int(sa.sum()), "b_n": int(sb.sum()),
                "both": inter, "jaccard": round(inter / union, 4) if union else None,
                "p_b_given_a": round(inter / int(sa.sum()), 4) if sa.sum() else None,
                "p_a_given_b": round(inter / int(sb.sum()), 4) if sb.sum() else None,
            })
    return {"start": start, "end": end, "strategies": strategy_ids, "pairs": pairs}


def portfolio_metrics(equity: pd.DataFrame, trades: pd.DataFrame, initial_cash: float) -> dict:
    """组合指标：复用回测 summarize，补 Sortino 与换手率。"""
    s = bt_metrics.summarize(equity, trades, initial_cash)
    if not s.get("ok"):
        return s
    if equity is not None and not equity.empty and "equity" in equity:
        rets = equity["equity"].pct_change().dropna()
        downside = rets[rets < 0]
        if len(downside) > 1 and downside.std(ddof=0) > 0:
            s["sortino"] = round(float(rets.mean() / downside.std(ddof=0) * np.sqrt(TRADING_DAYS)), 2)
        else:
            s["sortino"] = None
        if "turnover" in equity:
            s["avg_turnover_pct"] = round(float(equity["turnover"].mean()) * 100, 1)
    if trades is not None and not trades.empty and "notional" in trades:
        s["turnover_amt"] = round(float(trades["notional"].sum()), 2)
    return s


def compare_metrics(base: dict, exp: dict, keys: list[str] | None = None) -> dict:
    """A/B 对比：差值 + 回撤改善用绝对值（§7.2）。"""
    keys = keys or ["total_return_pct", "annualized_pct", "max_drawdown_pct", "sharpe",
                    "sortino", "win_rate_pct", "profit_factor", "excess_return_pct",
                    "trades", "avg_exposure_pct", "avg_turnover_pct"]
    table = {}
    for k in keys:
        a, b = base.get(k), exp.get(k)
        delta = round(float(b) - float(a), 3) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        table[k] = {"baseline": a, "experiment": b, "delta": delta}
    dd_improve = None
    if isinstance(base.get("max_drawdown_pct"), (int, float)) and isinstance(exp.get("max_drawdown_pct"), (int, float)):
        dd_improve = round(abs(base["max_drawdown_pct"]) - abs(exp["max_drawdown_pct"]), 2)
    return {"metrics": table, "drawdown_improvement_pp": dd_improve,
            "incremental_return_pp": table.get("total_return_pct", {}).get("delta"),
            "incremental_sharpe": table.get("sharpe", {}).get("delta")}
