"""历史因子统计（方案 §8 / §10.2）。

原则：**Python 算确定性统计，LLM 只解释**。所有收益只用已成熟窗口
（第 k 个交易日的收盘必须 <= as_of），绝不看未来。

三层数据：
- ``signal_scan``：回扫历史信号命中 + 前瞻收益（大样本，供因子统计）；
- ``factor_stat_snapshot``：按 窗口 × horizon × 因子 分组的统计快照；
- ``strategy_research_note``：LLM 提出的可验证假设（≤3 条/周）。

信号组合用**位掩码**存储，单因子/双因子交集/信号数量分组都能向量化计算。
"""

from __future__ import annotations

import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

from . import regime

# 与 SignalEngine.snapshot 的 hit_* 列一一对应（顺序固定，位掩码依赖它）
STRATEGIES: tuple[str, ...] = (
    "turtle", "ma_volume", "rps", "htf", "shakeout", "uptrend_ld",
    "industry_momentum", "breakout_60", "macd_cross", "boll_squeeze",
    "vol_price_div", "rsi_bounce", "kdj_cross", "obv_trend", "gap_up",
    "mean_revert",
)
BIT = {name: 1 << i for i, name in enumerate(STRATEGIES)}
HORIZONS = (5, 10, 20)
WINDOWS = (60, 120, 250)
MIN_SAMPLES = 50


def _regime_by_date(store, start: str) -> dict[str, str]:
    """每个交易日的市场状态（规则固定：沪深300 收盘/MA20/MA60）。"""
    idx = store.load_index(start=start)
    if idx.empty:
        return {}
    idx = idx.sort_values("date").reset_index(drop=True)
    idx["ma20"] = idx["close"].rolling(20).mean()
    idx["ma60"] = idx["close"].rolling(60).mean()
    out = {}
    for r in idx.itertuples(index=False):
        reg, _, _ = regime.classify(r.close, r.ma20, r.ma60)
        out[r.date] = reg
    return out


def scan_signal_outcomes(store, engine, dates: list[str], as_of: str,
                         horizons: tuple[int, ...] = HORIZONS) -> int:
    """回扫 ``dates`` 的信号命中与前瞻收益，写入 ``signal_scan``。

    前瞻收益直接用引擎内存中的行情算（无 DB 往返）；只有 horizon 已成熟
    （pos+k <= as_of 的位置）才写收益，否则留 NULL 交给 settle 补。
    幂等：同 (signal_date, symbol) 覆盖。
    """
    close = engine.bars["close"]
    low = engine.bars["low"]
    dates_index = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in close.index]
    pos_of = {d: i for i, d in enumerate(dates_index)}
    as_of_pos = pos_of.get(as_of, len(dates_index) - 1)
    regimes = _regime_by_date(store, start=dates[0] if dates else as_of)

    # 基准：指数收盘序列，用于同期超额
    idx = store.load_index(start=dates[0] if dates else as_of)
    idx_close = dict(zip(idx["date"], idx["close"])) if not idx.empty else {}

    written = 0
    with store._conn() as conn:
        for d in dates:
            pos = pos_of.get(d)
            if pos is None:
                continue
            snap = engine.snapshot(d)
            frame = snap.frame
            if frame is None or frame.empty:
                continue
            hit_cols = [f"hit_{s}" for s in STRATEGIES if f"hit_{s}" in frame.columns]
            if not hit_cols:
                continue
            mask = np.zeros(len(frame), dtype=np.int64)
            for c in hit_cols:
                name = c[4:]
                mask |= (frame[c].fillna(0).astype(int).to_numpy() * BIT[name])
            keep = mask > 0
            reg = regimes.get(d, "weak_bull")
            ref = frame["close"].to_numpy(dtype=float) if "close" in frame.columns else None
            if ref is None:
                continue
            syms = (frame["symbol"].astype(str) if "symbol" in frame.columns
                    else frame.index.astype(str)).to_numpy()
            # 评分项验证所需的原始特征（与 score_frame 的加减分口径一致）
            def _col(name):
                return (frame[name].to_numpy(dtype=float) if name in frame.columns
                        else np.full(len(frame), np.nan))

            f_close = _col("close")
            f_dist = _col("dist_high60")
            f_vol = _col("volume")
            f_vma = _col("vol_ma20")
            f_turn = _col("turnover")
            f_pct20 = _col("pct20")
            f_hi10, f_lo10 = _col("hi10"), _col("lo10")
            f_atr = _col("atr14")
            with np.errstate(divide="ignore", invalid="ignore"):
                f_vr = np.where(f_vma > 0, f_vol / f_vma, np.nan)
                f_amp = np.where(f_close > 0, (f_hi10 - f_lo10) / f_close, np.nan)
                f_atrp = np.where(f_close > 0, f_atr / f_close, np.nan)
            rows, uni_rows = [], []
            # 全市场逐票算前瞻收益：命中行写 signal_scan，全部行写 signal_universe
            # （IC / RankIC / 分位数需要非命中样本做对照，任务书 §7.1/§15.1）
            for j, sym in enumerate(syms):
                m = int(mask[j])
                vals: dict[str, float | None] = {}
                settled = 0
                for k in horizons:
                    tp = pos + k
                    if tp > as_of_pos or tp >= len(dates_index):
                        continue
                    td = dates_index[tp]
                    c_future = close.iloc[tp].get(sym)
                    if c_future is None or not ref[j] or pd.isna(c_future):
                        continue
                    ret = (float(c_future) / ref[j] - 1) * 100
                    vals[f"ret_{k}d"] = round(ret, 3)
                    b0, b1 = idx_close.get(d), idx_close.get(td)
                    if b0 and b1:
                        vals[f"excess_{k}d"] = round(ret - (float(b1) / float(b0) - 1) * 100, 3)
                    settled = max(settled, k)
                if 5 in horizons and pos + 5 <= as_of_pos:
                    win = low.iloc[pos + 1:pos + 6]
                    lo = win[sym].min() if sym in win.columns else np.nan
                    if not pd.isna(lo) and ref[j]:
                        vals["mae_5d"] = round((float(lo) / ref[j] - 1) * 100, 3)
                def _f(arr):
                    v = arr[j]
                    return None if pd.isna(v) else float(v)

                uni_rows.append((d, sym, m, float(ref[j]),
                                 _f(f_close), _f(f_dist), _f(f_vr), _f(f_turn),
                                 _f(f_pct20), _f(f_amp), _f(f_atrp),
                                 vals.get("ret_5d"), vals.get("ret_10d"), vals.get("ret_20d"),
                                 vals.get("excess_5d"), vals.get("excess_10d"),
                                 vals.get("excess_20d")))
                if m:
                    names = [s for s in STRATEGIES if m & BIT[s]]
                    rows.append((d, sym, m, json.dumps(names), len(names), reg,
                                 float(ref[j]),
                                 vals.get("ret_5d"), vals.get("ret_10d"), vals.get("ret_20d"),
                                 vals.get("excess_5d"), vals.get("excess_10d"),
                                 vals.get("excess_20d"), vals.get("mae_5d"), settled))
            conn.executemany(
                "INSERT OR REPLACE INTO signal_universe (signal_date, symbol, signal_mask, "
                "ref_close, close, dist_high60, vol_ratio, turnover_amt, pct20, amp, atr_pct, "
                "ret_5d, ret_10d, ret_20d, excess_5d, excess_10d, excess_20d) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", uni_rows)
            conn.executemany(
                "INSERT OR REPLACE INTO signal_scan (signal_date, symbol, signal_mask, strategies, "
                "n_signals, regime, ref_close, ret_5d, ret_10d, ret_20d, excess_5d, excess_10d, "
                "excess_20d, mae_5d, settled_horizon) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
            written += len(rows)
            conn.commit()   # 逐日提交：长任务中断不丢已扫数据
    return written


def settle_signal_scan(store, as_of: str, horizons: tuple[int, ...] = HORIZONS,
                       lookback: int = 30) -> dict:
    """补结算近期未成熟的行（只用 <= as_of 的收盘）。老行在回扫时已结算。"""
    days = store.trading_days("2000-01-01", as_of)
    if not days:
        return {"settled": 0}
    start = days[max(0, len(days) - lookback)]
    with store._conn() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT signal_date, symbol, ref_close, settled_horizon FROM signal_scan "
            "WHERE settled_horizon < ? AND signal_date >= ? AND signal_date <= ?",
            (max(horizons), start, as_of),
        )]
    if not rows:
        return {"settled": 0}
    idx = store.load_index(start=start)
    idx_close = dict(zip(idx["date"], idx["close"])) if not idx.empty else {}
    updated = 0
    with store._conn() as conn:
        for r in rows:
            d = r["signal_date"]
            ds = store.trading_days(d, as_of)
            if not ds:
                continue
            matured = min(max(horizons), len(ds) - 1)   # ds[0]=信号日，收益看 ds[k]
            if matured <= int(r["settled_horizon"] or 0):
                continue
            ref = r["ref_close"]
            if not ref:
                continue
            updates: dict[str, float] = {}
            for k in horizons:
                if k > matured:
                    break
                td = ds[k]
                bar = conn.execute(
                    "SELECT close FROM stock_daily WHERE symbol=? AND date=?",
                    (r["symbol"], td),
                ).fetchone()
                if not bar or not bar["close"]:
                    continue
                ret = (float(bar["close"]) / ref - 1) * 100
                updates[f"ret_{k}d"] = round(ret, 3)
                b0, b1 = idx_close.get(d), idx_close.get(td)
                if b0 and b1:
                    updates[f"excess_{k}d"] = round(ret - (float(b1) / float(b0) - 1) * 100, 3)
            updates["settled_horizon"] = matured
            cols = ", ".join(f"{c}=?" for c in updates)
            conn.execute(
                f"UPDATE signal_scan SET {cols} WHERE signal_date=? AND symbol=?",
                (*updates.values(), d, r["symbol"]),
            )
            updated += 1
        conn.commit()
    return {"settled": updated}


def _metrics(rets: np.ndarray, excess: np.ndarray, mae: np.ndarray,
             min_samples: int) -> dict:
    n = int(len(rets))
    if n == 0:
        return {"n": 0, "low_sample": True}
    mean = float(np.mean(rets))
    std = float(np.std(rets, ddof=1)) if n > 1 else 0.0
    half = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    aw = float(np.mean(wins)) if len(wins) else 0.0
    al = float(np.mean(losses)) if len(losses) else 0.0
    return {
        "n": n,
        "mean_ret": round(mean, 3),
        "median_ret": round(float(np.median(rets)), 3),
        "win_rate": round(len(wins) / n * 100, 1),
        "mean_excess": round(float(np.mean(excess)) if len(excess) else 0.0, 3),
        "pl_ratio": round(abs(aw / al), 2) if al else None,
        "avg_win": round(aw, 3),
        "avg_loss": round(al, 3),
        "mae_mean": round(float(np.mean(mae)) if len(mae) else 0.0, 3),
        "ci95": [round(mean - half, 3), round(mean + half, 3)],
        "low_sample": n < min_samples,
    }


def settle_signal_universe(store, as_of: str, horizons: tuple[int, ...] = HORIZONS,
                           lookback: int = 40) -> int:
    """批量补结算 signal_universe 近期未成熟收益（pandas 向量化，不逐票查库）。"""
    days = store.trading_days("2000-01-01", as_of)
    if not days:
        return 0
    start = days[max(0, len(days) - lookback)]
    with store._conn() as conn:
        pending = [r[0] for r in conn.execute(
            "SELECT DISTINCT signal_date FROM signal_universe "
            "WHERE signal_date>=? AND signal_date<=? AND ret_5d IS NULL", (start, as_of))]
        if not pending:
            return 0
        bars = pd.read_sql(
            "SELECT symbol,date,close FROM stock_daily WHERE date>=? AND date<=?",
            conn, params=(start, as_of))
    if bars.empty:
        return 0
    close = bars.pivot(index="date", columns="symbol", values="close")
    close.index = [str(x) for x in close.index]
    dates = [d for d in days if start <= d <= as_of]
    pos = {d: i for i, d in enumerate(dates)}
    payload = []
    for d in pending:
        i = pos.get(d)
        if i is None or d not in close.index:
            continue
        ref = close.loc[d]
        cols = {}
        for k in horizons:
            if i + k >= len(dates):
                continue
            td = dates[i + k]
            if td in close.index:
                cols[k] = (close.loc[td] / ref - 1) * 100
        if not cols:
            continue
        frame = pd.DataFrame(cols)
        for sym, row in frame.iterrows():
            def g(k, row=row):
                v = row.get(k, np.nan)
                return None if pd.isna(v) else round(float(v), 3)
            payload.append((g(5), g(10), g(20), d, str(sym)))
    if not payload:
        return 0
    with store._conn() as conn:
        conn.executemany(
            "UPDATE signal_universe SET ret_5d=?, ret_10d=?, ret_20d=? "
            "WHERE signal_date=? AND symbol=?", payload)
        conn.commit()
    return len(payload)


def calculate_factor_stats(store, as_of: str, windows: tuple[int, ...] = WINDOWS,
                           horizons: tuple[int, ...] = HORIZONS,
                           min_samples: int = MIN_SAMPLES) -> list[dict]:
    """按 窗口 × horizon × 因子 分组统计（只用已成熟样本）。

    因子维度：单信号、双信号交集、信号数量桶、市场状态、单信号×状态。
    """
    days = store.trading_days("2000-01-01", as_of)
    if not days:
        return []
    with store._conn() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT signal_date, signal_mask, n_signals, regime, ret_5d, ret_10d, ret_20d, "
            "excess_5d, excess_10d, excess_20d, mae_5d FROM signal_scan WHERE signal_date <= ?",
            (as_of,),
        )]
    if not rows:
        return []
    df = pd.DataFrame(rows)
    df["signal_date"] = df["signal_date"].astype(str)
    out: list[dict] = []
    for w in windows:
        cutoff = days[max(0, len(days) - w)]
        sub = df[df["signal_date"] >= cutoff]
        if sub.empty:
            continue
        masks = sub["signal_mask"].to_numpy(dtype=np.int64)
        regimes_arr = sub["regime"].to_numpy()
        counts = sub["n_signals"].to_numpy(dtype=np.int64)
        for h in horizons:
            rets_all = sub[f"ret_{h}d"].to_numpy(dtype=float)
            exc_all = sub[f"excess_{h}d"].to_numpy(dtype=float)
            mae_all = sub["mae_5d"].to_numpy(dtype=float)
            mature = ~np.isnan(rets_all)          # 只统计已成熟的样本
            if not mature.any():
                continue

            def emit(factor: str, sel: np.ndarray, regime_tag: str = "all"):
                sel = sel & mature
                if not sel.any():
                    return
                m = _metrics(rets_all[sel], exc_all[sel], mae_all[sel], min_samples)
                out.append({"as_of": as_of, "window": w, "horizon": h,
                            "factor": factor, "regime": regime_tag,
                            "sample_count": m["n"], "metrics": m})

            for name in STRATEGIES:
                bit = BIT[name]
                emit(name, (masks & bit) != 0)
                for reg in ("bull", "weak_bull", "bear", "deep_bear"):
                    sel = ((masks & bit) != 0) & (regimes_arr == reg)
                    if sel.any():
                        emit(f"{name}@{reg}", sel, reg)
            for i, a in enumerate(STRATEGIES):
                for b in STRATEGIES[i + 1:]:
                    both = BIT[a] | BIT[b]
                    sel = (masks & both) == both
                    if sel.any():
                        emit(f"{a}+{b}", sel)
            emit("count=1", counts == 1)
            emit("count=2", counts == 2)
            emit("count>=3", counts >= 3)
            for reg in ("bull", "weak_bull", "bear", "deep_bear"):
                emit(f"regime:{reg}", regimes_arr == reg, reg)
    return out


def save_factor_snapshot(store, as_of: str, stats: list[dict]) -> int:
    now = datetime.now().isoformat(timespec="seconds")
    with store._conn() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO factor_stat_snapshot "
            "(as_of, window, horizon, factor, regime, sample_count, metrics_json, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [(s["as_of"], s["window"], s["horizon"], s["factor"], s.get("regime", "all"),
              s["sample_count"], json.dumps(s["metrics"], ensure_ascii=False), now)
             for s in stats],
        )
        conn.commit()
    return len(stats)


def latest_factor_summary(store, horizon: int = 5, window: int = 120,
                          top: int = 24) -> dict:
    """给 LLM 的紧凑因子摘要：样本数达标的单因子 + 状态条件 + 数量桶。"""
    with store._conn() as conn:
        row = conn.execute(
            "SELECT MAX(as_of) FROM factor_stat_snapshot WHERE horizon=? AND window=?",
            (horizon, window),
        ).fetchone()
        as_of = row[0] if row else None
        if not as_of:
            return {}
        rows = conn.execute(
            "SELECT factor, regime, sample_count, metrics_json FROM factor_stat_snapshot "
            "WHERE as_of=? AND horizon=? AND window=? ORDER BY sample_count DESC",
            (as_of, horizon, window),
        ).fetchall()
    out: dict = {"as_of": as_of, "window": window, "horizon": horizon, "factors": {}}
    for r in rows:
        m = json.loads(r["metrics_json"])
        if m.get("low_sample"):
            continue
        key = r["factor"] if r["regime"] == "all" else f"{r['factor']}"
        out["factors"][key] = {
            "n": m["n"], "mean_ret": m["mean_ret"], "win_rate": m["win_rate"],
            "mean_excess": m["mean_excess"], "pl_ratio": m["pl_ratio"],
        }
        if len(out["factors"]) >= top:
            break
    return out
