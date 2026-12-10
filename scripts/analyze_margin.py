#!/usr/bin/env python3
"""两融因子研究：融资余额变化率 vs 未来收益。

用法：
    .venv/bin/python scripts/analyze_margin.py --start 2023-12-01 --end 2026-12-08

产物：records/factor_margin/summary.md + buckets.csv
"""
from __future__ import annotations
import argparse, json, sqlite3, time
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
from sequoia_x.core.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS margin (
    date TEXT NOT NULL, symbol TEXT NOT NULL, name TEXT,
    fin_balance REAL, fin_buy REAL, fin_repay REAL,
    PRIMARY KEY (date, symbol)
);
CREATE INDEX IF NOT EXISTS idx_margin_date ON margin (date);
CREATE INDEX IF NOT EXISTS idx_margin_sym ON margin (symbol, date);
"""

def backfill(db: str, start: str, end: str):
    import akshare as ak
    with sqlite3.connect(db) as conn:
        conn.executescript(SCHEMA)
        have = {r[0] for r in conn.execute("SELECT DISTINCT date FROM margin")}
    
    dates = pd.bdate_range(start, end).strftime("%Y%m%d").tolist()
    total = 0
    for d in dates:
        if d[:4]+"-"+d[4:6]+"-"+d[6:] in have:
            continue
        rows = []
        for fetch_fn, code_col, date_col in [
            (ak.stock_margin_detail_sse, "标的证券代码", "信用交易日期"),
            (ak.stock_margin_detail_szse, "证券代码", None),
        ]:
            try:
                df = fetch_fn(date=d)
                if df is None or df.empty: continue
                df = df.rename(columns={code_col:"symbol","标的证券简称":"name","证券简称":"name",
                                        "融资余额":"fin_balance","融资买入额":"fin_buy","融资偿还额":"fin_repay"})
                df["date"] = d[:4]+"-"+d[4:6]+"-"+d[6:]
                df["symbol"] = df["symbol"].astype(str).str.zfill(6)
                for _, r in df.iterrows():
                    rows.append((r["date"], r["symbol"], r.get("name",""), 
                                 float(r.get("fin_balance") or 0), float(r.get("fin_buy") or 0), float(r.get("fin_repay") or 0)))
            except Exception as e:
                print(f"  WARN {d} {fetch_fn.__name__}: {e}", flush=True)
        
        if rows:
            with sqlite3.connect(db) as conn:
                conn.executemany("INSERT OR REPLACE INTO margin VALUES (?,?,?,?,?,?)", rows)
                conn.commit()
            total += len(rows)
        if total % 5000 == 0 and total > 0:
            print(f"  ... {total} rows", flush=True)
        time.sleep(0.15)
    print(f"backfill done: +{total} rows", flush=True)

def analyze(db: str, out_dir: Path):
    with sqlite3.connect(db) as conn:
        # 计算每个股票每天的融资余额 5 日变化率
        q = """
        WITH ordered AS (
            SELECT symbol, date, fin_balance,
                   LAG(fin_balance, 5) OVER (PARTITION BY symbol ORDER BY date) AS bal_5ago
            FROM margin WHERE fin_balance > 0
        )
        SELECT symbol, date, fin_balance, bal_5ago,
               CASE WHEN bal_5ago > 0 THEN (fin_balance - bal_5ago) / bal_5ago * 100 ELSE NULL END AS chg5
        FROM ordered WHERE chg5 IS NOT NULL
        """
        mdf = pd.read_sql(q, conn)
        
        # 关联日线获取未来收益
        cal = [r[0] for r in conn.execute("SELECT date FROM trade_calendar WHERE is_open=1 ORDER BY date")]
        pos = {d:i for i,d in enumerate(cal)}
        
        # 批量获取需要的 bar 数据（优化性能）
        syms = mdf.symbol.unique().tolist()
        bars_q = f"SELECT symbol, date, open, close FROM stock_daily WHERE symbol IN ({','.join(['?']*len(syms))})"
        bars = pd.read_sql(bars_q, conn, params=syms).set_index(["symbol","date"])
        
        results = []
        for _, row in mdf.iterrows():
            sym, dt, chg = row["symbol"], row["date"], row["chg5"]
            i = pos.get(dt)
            if i is None: continue
            try:
                o1 = bars.loc[(sym, cal[i+1]), "open"] if i+1 < len(cal) else np.nan
                c1 = bars.loc[(sym, cal[i+1]), "close"] if i+1 < len(cal) else np.nan
                c2 = bars.loc[(sym, cal[i+2]), "close"] if i+2 < len(cal) else np.nan
                c5 = bars.loc[(sym, cal[i+5]), "close"] if i+5 < len(cal) else np.nan
                if pd.notna(o1) and o1 > 0:
                    results.append({
                        "symbol": sym, "date": dt, "chg5": chg,
                        "oc1": (c1/o1-1)*100 if pd.notna(c1) else np.nan,
                        "oc2": (c2/o1-1)*100 if pd.notna(c2) else np.nan,
                        "oc5": (c5/o1-1)*100 if pd.notna(c5) else np.nan,
                    })
            except KeyError:
                continue
        
        rdf = pd.DataFrame(results)
        rdf["bucket"] = pd.qcut(rdf.chg5, 5, labels=["Q1融资减","Q2","Q3","Q4","Q5融资增"], duplicates="drop")
        
        rows = []
        for col, name in [("oc1","T+1 开盘→收盘"),("oc2","T+1 开盘→T+2 收盘"),("oc5","T+1 开盘→T+5 收盘")]:
            for b, g in rdf.groupby("bucket", observed=True):
                rows.append({"horizon":name,"bucket":str(b),"n":len(g),
                             "mean":round(float(g[col].mean()),2),
                             "median":round(float(g[col].median()),2),
                             "win":round(float((g[col]>0).mean()*100),1)})
        
        out_dir.mkdir(parents=True, exist_ok=True)
        stats = pd.DataFrame(rows)
        stats.to_csv(out_dir/"buckets.csv", index=False, encoding="utf-8-sig")
        
        summary = f"""# 两融因子研究：融资余额 5 日变化率

- 样本：{len(rdf)} 个事件（沪深主板，有融资余额且可匹配日线）
- 因子：融资余额 5 日变化率（%），按五分位分桶
- 收益口径：T+1 开盘买入 → T+k 收盘卖出（真实可交易）

## 分组统计

| 持有期 | 分桶 | 样本 | 平均收益 | 中位数 | 胜率 |
|---|---|---|---|---|---|
"""
        for _, r in stats.iterrows():
            summary += f"| {r['horizon']} | {r['bucket']} | {r['n']} | {r['mean']:+.2f}% | {r['median']:+.2f}% | {r['win']}% |\n"
        
        # 结论判断
        t1 = stats[stats.horizon=="T+1 开盘→收盘"]
        spread = t1[t1.bucket=="Q5融资增"]["mean"].values[0] - t1[t1.bucket=="Q1融资减"]["mean"].values[0]
        conclusion = "✅ **因子有效**" if spread > 0.3 else "❌ **因子无效或过弱**"
        summary += f"\n## 结论\n\n{conclusion}：Q5-Q1 的 T+1 日内超额为 **{spread:+.2f}%**。\n"
        if spread > 0.3:
            summary += "融资余额增加的股票在次日开盘后仍有正向漂移，可作为候选信号之一。\n"
        else:
            summary += "融资余额变化对次日日内收益无显著预测力，不建议作为独立信号。\n"
        
        (out_dir/"summary.md").write_text(summary, encoding="utf-8")
        print(summary)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-12-01")
    ap.add_argument("--end", default="2026-12-08")
    ap.add_argument("--out", default="records/factor_margin")
    ap.add_argument("--skip-backfill", action="store_true")
    args = ap.parse_args()
    db = get_settings().db_path
    if not args.skip_backfill:
        backfill(db, args.start, args.end)
    analyze(db, Path(args.out))
