"""评分加减分项逐项验证（任务书 §9 / 优化方案 §9.1）。

`score_frame` 里有 8 条加减分规则。这里在**全市场样本**上逐条检验：
- 分桶收益：把特征分箱，看未来超额是否随分箱单调变化；
- 规则效果：命中该规则的股票 vs 未命中的股票，T+5 超额差（lift）；
- 判定：方向与权重一致且 lift 足够大 → 保留；方向相反或几乎无差 → 建议复核/删除。

口径与 `scoring.score_frame` 完全一致（同一个特征定义），按**交易日等权**聚合，
避免某些交易日股票多而主导结果。
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

WINDOWS = (60, 120, 250)
HORIZON = 5
MIN_N = 30

# 特征分桶（与打分口径对齐）
FACTORS: list[dict] = [
    {"key": "dist_high60", "label": "距60日高点", "direction": 1,
     "buckets": [(None, -0.10, "<-10%"), (-0.10, -0.03, "-10%~-3%"),
                 (-0.03, 0.0, "-3%~0"), (0.0, None, ">=0")]},
    {"key": "vol_ratio", "label": "量比", "direction": 1,
     "buckets": [(None, 1.0, "<1.0"), (1.0, 1.5, "1.0~1.5"),
                 (1.5, 4.0, "1.5~4.0"), (4.0, None, ">=4.0")]},
    {"key": "turnover_amt", "label": "成交额", "direction": 1,
     "buckets": [(None, 1e8, "<1亿"), (1e8, 2e8, "1~2亿"),
                 (2e8, 5e8, "2~5亿"), (5e8, None, ">=5亿")]},
    {"key": "pct20", "label": "20日涨幅", "direction": 1,
     "buckets": [(None, -0.10, "<-10%"), (-0.10, 0.0, "-10%~0"),
                 (0.0, 0.20, "0~20%"), (0.20, 0.40, "20%~40%"), (0.40, None, ">=40%")]},
    {"key": "amp", "label": "10日振幅", "direction": -1,
     "buckets": [(None, 0.08, "<8%"), (0.08, 0.15, "8%~15%"),
                 (0.15, 0.25, "15%~25%"), (0.25, None, ">=25%")]},
    {"key": "atr_pct", "label": "ATR占比", "direction": -1, "quantiles": 5},
]

# 与 scoring.score_frame 一一对应的加减分规则
RULES: list[dict] = [
    {"key": "near_high", "label": "贴近60日高点", "weight": 0.3,
     "cond": lambda df: df["dist_high60"] > -0.03},
    {"key": "near_high_soft", "label": "靠近60日高点", "weight": 0.1,
     "cond": lambda df: (df["dist_high60"] > -0.10) & (df["dist_high60"] <= -0.03)},
    {"key": "vol_mild", "label": "温和放量", "weight": 0.2,
     "cond": lambda df: (df["vol_ratio"] > 1.5) & (df["vol_ratio"] < 4.0)},
    {"key": "turnover_big", "label": "成交额>=2亿", "weight": 0.2,
     "cond": lambda df: df["turnover_amt"] >= 2e8},
    {"key": "pct20_pos", "label": "20日上涨", "weight": 0.1,
     "cond": lambda df: df["pct20"] > 0},
    {"key": "pct20_hot", "label": "20日涨>40%", "weight": -0.3,
     "cond": lambda df: df["pct20"] > 0.40},
    {"key": "amp_big", "label": "10日振幅>15%", "weight": -0.2,
     "cond": lambda df: df["amp"] > 0.15},
    {"key": "low_price", "label": "股价<2元", "weight": -0.5,
     "cond": lambda df: df["close"] < 2.0},
]

KEEP_LIFT = 0.15      # 加权方向的 lift 达到 0.15pp 才认为有正贡献
DROP_LIFT = 0.05      # 低于 5 个百分点的差异视为无信息


def _load(store, start: str, end: str, horizon: int) -> pd.DataFrame:
    cols = ("signal_date,symbol,close,dist_high60,vol_ratio,turnover_amt,pct20,amp,atr_pct,"
            f"ret_{horizon}d,excess_{horizon}d")
    with store._conn() as conn:
        df = pd.read_sql(
            f"SELECT {cols} FROM signal_universe WHERE signal_date>=? AND signal_date<=? "
            f"AND ret_{horizon}d IS NOT NULL", conn, params=(start, end))
    return df


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def _bucket_stats(sub: pd.DataFrame, factor: dict, horizon: int) -> tuple[list[dict], float | None]:
    """按交易日等权聚合各分桶的未来收益，并算日度 Rank IC。"""
    rows, ics = [], []
    if "quantiles" in factor:
        sub = sub.dropna(subset=[factor["key"]]).copy()
        if sub.empty:
            return [], None
        sub["bucket"] = sub.groupby("signal_date")[factor["key"]].transform(
            lambda s: pd.qcut(s.rank(method="first"), factor["quantiles"],
                              labels=[f"Q{i+1}" for i in range(factor["quantiles"])]))
    else:
        def label(v):
            for lo, hi, name in factor["buckets"]:
                if (lo is None or v >= lo) and (hi is None or v < hi):
                    return name
            return None

        sub = sub.dropna(subset=[factor["key"]]).copy()
        if sub.empty:
            return [], None
        sub["bucket"] = sub[factor["key"]].map(label)

    for d, g in sub.groupby("signal_date"):
        g = g.dropna(subset=["bucket"])
        if len(g) < MIN_N:
            continue
        ic = _spearman(g[factor["key"]].to_numpy(dtype=float),
                       g[f"excess_{horizon}d"].to_numpy(dtype=float))
        if ic is not None:
            ics.append(ic)
        for b, gb in g.groupby("bucket", observed=True):
            rows.append({"signal_date": d, "bucket": str(b),
                         "ret": float(gb[f"ret_{horizon}d"].mean()),
                         "excess": float(gb[f"excess_{horizon}d"].mean()),
                         "win": float((gb[f"ret_{horizon}d"] > 0).mean() * 100),
                         "n": len(gb)})
    if not rows:
        return [], None
    if "quantiles" in factor:
        order = [f"Q{i+1}" for i in range(factor["quantiles"])]
    else:
        order = [name for _, _, name in factor["buckets"]]
    pdf = pd.DataFrame(rows)
    pdf["bucket"] = pd.Categorical(pdf["bucket"], categories=order, ordered=True)
    out = (pdf.groupby("bucket", observed=True)
           .agg(n=("n", "sum"), mean_ret=("ret", "mean"),
                mean_excess=("excess", "mean"), win_rate=("win", "mean"),
                days=("signal_date", "nunique"))
           .reset_index()
           .sort_values("bucket"))
    return out.to_dict("records"), (round(float(np.mean(ics)), 4) if ics else None)


def _factor_verdict(records: list[dict], direction: int) -> str:
    if len(records) < 3:
        return "样本不足"
    means = [r["mean_excess"] for r in records]
    order = list(range(len(means)))
    mono = _spearman(np.array(order, dtype=float), np.array(means, dtype=float))
    spread = means[-1] - means[0]
    if mono is None:
        return "无单调性"
    if direction > 0 and spread >= 0.3 and mono > 0.5:
        return "有效（正向）"
    if direction < 0 and spread <= -0.3 and mono < -0.5:
        return "有效（反向）"
    if abs(spread) < 0.15:
        return "无区分度"
    return "方向不一致"


def _rule_stats(sub: pd.DataFrame, rule: dict, horizon: int) -> dict:
    applied_mean, other_mean, shares = [], [], []
    for _, g in sub.groupby("signal_date"):
        if len(g) < MIN_N:
            continue
        m = rule["cond"](g).fillna(False).to_numpy()
        if not m.any() or m.all():
            continue
        ex = g[f"excess_{horizon}d"].to_numpy(dtype=float)
        applied_mean.append(float(ex[m].mean()))
        other_mean.append(float(ex[~m].mean()))
        shares.append(float(m.mean()))
    if not applied_mean:
        return {"n": 0, "share": None, "applied_excess": None,
                "other_excess": None, "lift": None, "verdict": "样本不足"}
    a, o = float(np.mean(applied_mean)), float(np.mean(other_mean))
    lift = a - o
    weighted = lift * (1 if rule["weight"] > 0 else -1)
    if weighted >= KEEP_LIFT:
        verdict = "保留"
    elif weighted <= -KEEP_LIFT:
        verdict = "方向相反"
    elif abs(lift) < DROP_LIFT:
        verdict = "无信息（可删）"
    else:
        verdict = "偏弱（复核）"
    return {"n": int(sum(1 for _ in applied_mean)), "share": round(float(np.mean(shares)) * 100, 1),
            "applied_excess": round(a, 3), "other_excess": round(o, 3),
            "lift": round(lift, 3), "verdict": verdict}


def compute_score_factor_stats(store, as_of: str, windows: tuple[int, ...] = WINDOWS,
                               horizon: int = HORIZON) -> list[dict]:
    days = store.trading_days("2000-01-01", as_of)
    if not days:
        return []
    out: list[dict] = []
    for w in windows:
        start = days[max(0, len(days) - w)]
        df = _load(store, start, as_of, horizon)
        if df.empty:
            continue
        for factor in FACTORS:
            records, ic = _bucket_stats(df, factor, horizon)
            verdict = _factor_verdict(records, factor["direction"])
            for r in records:
                out.append({"as_of": as_of, "window": w, "horizon": horizon,
                            "factor": factor["key"], "bucket": r["bucket"],
                            "n": int(r["n"]), "mean_ret": round(r["mean_ret"], 3),
                            "mean_excess": round(r["mean_excess"], 3),
                            "win_rate": round(r["win_rate"], 1), "ic": ic,
                            "verdict": verdict})
        for rule in RULES:
            st = _rule_stats(df, rule, horizon)
            out.append({"as_of": as_of, "window": w, "horizon": horizon,
                        "factor": f"rule:{rule['key']}", "bucket": "applied_vs_other",
                        "n": st["n"], "mean_ret": None,
                        "mean_excess": st["applied_excess"],
                        "win_rate": None, "ic": None, "verdict": st["verdict"],
                        "lift": st["lift"], "share": st["share"],
                        "other_excess": st["other_excess"], "weight": rule["weight"]})
    return out


def save_score_factor_stats(store, as_of: str, stats: list[dict]) -> int:
    now = datetime.now().isoformat(timespec="seconds")
    with store._conn() as conn:
        conn.execute("DELETE FROM score_factor_stat WHERE as_of=?", (as_of,))
        conn.executemany(
            "INSERT OR REPLACE INTO score_factor_stat (as_of, window, horizon, factor, bucket, "
            "n, mean_ret, mean_excess, win_rate, ic, verdict, lift, share, other_excess, "
            "weight, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(s["as_of"], s["window"], s["horizon"], s["factor"], s["bucket"],
              s.get("n"), s.get("mean_ret"), s.get("mean_excess"), s.get("win_rate"),
              s.get("ic"), s.get("verdict"), s.get("lift"), s.get("share"),
              s.get("other_excess"), s.get("weight"), now) for s in stats])
        conn.commit()
    return len(stats)


def latest_score_factor_stats(store, window: int = 120, horizon: int = HORIZON) -> dict:
    """返回最近一次快照，按 factor 分组；含规则项的 lift/share。"""
    with store._conn() as conn:
        row = conn.execute("SELECT MAX(as_of) FROM score_factor_stat WHERE window=? AND horizon=?",
                           (window, horizon)).fetchone()
        as_of = row[0] if row else None
        if not as_of:
            return {"as_of": None, "window": window, "horizon": horizon, "factors": [], "rules": []}
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM score_factor_stat WHERE as_of=? AND window=? AND horizon=? "
            "ORDER BY factor, bucket", (as_of, window, horizon))]
    # 保持声明顺序（SQL 的字典序会把 "<-10%" 排到最后）
    f_order = {f["key"]: i for i, f in enumerate(FACTORS)}
    b_order = {f["key"]: [name for _, _, name in f["buckets"]] if "buckets" in f
               else [f"Q{i+1}" for i in range(f.get("quantiles", 5))] for f in FACTORS}
    r_order = {r["key"]: i for i, r in enumerate(RULES)}
    factors, rules = [], []
    for r in rows:
        if r["factor"].startswith("rule:"):
            r["key"] = r["factor"][5:]
            rules.append(r)
        else:
            factors.append(r)
    factors.sort(key=lambda r: (f_order.get(r["factor"], 99),
                                b_order[r["factor"]].index(r["bucket"])
                                if r["bucket"] in b_order.get(r["factor"], []) else 99))
    rules.sort(key=lambda r: r_order.get(r["key"], 99))
    return {"as_of": as_of, "window": window, "horizon": horizon,
            "factors": factors, "rules": rules}
