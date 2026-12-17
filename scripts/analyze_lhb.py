#!/usr/bin/env python3
"""龙虎榜因子研究：回填三年数据 + 检验"净买额/流通市值"是否有预测力。

用法：
    .venv/bin/python scripts/analyze_lhb.py --start 2023-12 --end 2026-12

产物（records/factor_lhb/）：
    summary.md       结论与分组统计
    stats.csv        分桶 × 持有期的均值/中位数/胜率
    events_sample.csv 头尾各 200 条事件明细
    meta.json        数据范围与口径
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sequoia_x.core.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS lhb (
    date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    name TEXT,
    reason TEXT,
    net_amt REAL,        -- 龙虎榜净买额
    buy_amt REAL,
    sell_amt REAL,
    turnover_amt REAL,
    float_mktcap REAL,   -- 流通市值
    net_ratio REAL,      -- 净买额 / 流通市值 * 100 (%)
    pct REAL,            -- 当日涨跌幅 %
    close REAL,
    ret1 REAL, ret2 REAL, ret5 REAL, ret10 REAL,  -- 东财给出的上榜后收益
    PRIMARY KEY (date, symbol)
);
CREATE INDEX IF NOT EXISTS idx_lhb_date ON lhb (date);
"""


def month_ranges(start: str, end: str) -> list[tuple[str, str]]:
    s = pd.Timestamp(start + "-01")
    e = pd.Timestamp(end + "-01")
    out = []
    cur = s
    while cur <= e:
        nxt = (cur + pd.offsets.MonthBegin(1)) - pd.Timedelta(days=1)
        lo = max(cur, pd.Timestamp(start + "-01"))
        hi = min(nxt, pd.Timestamp(end + "-01") + pd.offsets.MonthEnd(0))
        out.append((lo.strftime("%Y%m%d"), hi.strftime("%Y%m%d")))
        cur = cur + pd.offsets.MonthBegin(1)
    return out


def backfill(db: str, start: str, end: str) -> int:
    import akshare as ak

    with sqlite3.connect(db) as conn:
        conn.executescript(SCHEMA)
        have = {r[0] for r in conn.execute("SELECT DISTINCT date FROM lhb")}
    total = 0
    for lo, hi in month_ranges(start, end):
        # 该月已完全入库则跳过（用月份字符串近似判断）
        month = f"{lo[:4]}-{lo[4:6]}"
        if any(d.startswith(month) for d in have) and len([d for d in have if d.startswith(month)]) >= 15:
            print(f"  skip {month} (已入库)", flush=True)
            continue
        for attempt in range(3):
            try:
                df = ak.stock_lhb_detail_em(start_date=lo, end_date=hi)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  retry {month}: {exc}", flush=True)
                time.sleep(2 * (attempt + 1))
        else:
            print(f"  FAIL {month}", flush=True)
            continue
        if df is None or df.empty:
            print(f"  {month}: 0 行", flush=True)
            continue

        df = df.rename(columns={
            "代码": "symbol", "名称": "name", "上榜日": "date", "上榜原因": "reason",
            "龙虎榜净买额": "net_amt", "龙虎榜买入额": "buy_amt", "龙虎榜卖出额": "sell_amt",
            "龙虎榜成交额": "turnover_amt", "流通市值": "float_mktcap",
            "涨跌幅": "pct", "收盘价": "close",
            "上榜后1日": "ret1", "上榜后2日": "ret2", "上榜后5日": "ret5", "上榜后10日": "ret10",
        })
        keep = ["date", "symbol", "name", "reason", "net_amt", "buy_amt", "sell_amt",
                "turnover_amt", "float_mktcap", "pct", "close", "ret1", "ret2", "ret5", "ret10"]
        df = df[keep].copy()
        for c in keep[4:]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["date"] = df["date"].astype(str).str[:10]
        df["symbol"] = df["symbol"].astype(str).str.zfill(6)
        # 同一 (date,symbol) 可能因多个上榜原因出现多次 → 合并
        agg = df.groupby(["date", "symbol"], as_index=False).agg(
            name=("name", "first"), reason=("reason", "first"),
            net_amt=("net_amt", "sum"), buy_amt=("buy_amt", "sum"),
            sell_amt=("sell_amt", "sum"), turnover_amt=("turnover_amt", "sum"),
            float_mktcap=("float_mktcap", "max"), pct=("pct", "first"),
            close=("close", "first"),
            ret1=("ret1", "first"), ret2=("ret2", "first"),
            ret5=("ret5", "first"), ret10=("ret10", "first"),
        )
        agg["net_ratio"] = np.where(
            agg["float_mktcap"] > 0, agg["net_amt"] / agg["float_mktcap"] * 100, np.nan
        )
        rows = agg[["date", "symbol", "name", "reason", "net_amt", "buy_amt", "sell_amt",
                    "turnover_amt", "float_mktcap", "net_ratio", "pct", "close",
                    "ret1", "ret2", "ret5", "ret10"]].to_numpy()
        with sqlite3.connect(db) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO lhb (date,symbol,name,reason,net_amt,buy_amt,sell_amt,"
                "turnover_amt,float_mktcap,net_ratio,pct,close,ret1,ret2,ret5,ret10) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows.tolist(),
            )
            conn.commit()
        total += len(rows)
        print(f"  {month}: +{len(rows)} 条", flush=True)
        time.sleep(0.3)
    return total


def _index_forward(db: str, dates: list[str], horizons=(1, 2, 5, 10)) -> dict[str, dict[int, float]]:
    """沪深300 在各事件日的未来 k 个交易日收益（%）。"""
    with sqlite3.connect(db) as conn:
        idx = pd.read_sql(
            "SELECT date, close FROM index_daily WHERE symbol='sh.000300' ORDER BY date", conn
        )
        cal = [r[0] for r in conn.execute(
            "SELECT date FROM trade_calendar WHERE is_open=1 ORDER BY date")]
    idx["close"] = idx["close"].astype(float)
    close_map = dict(zip(idx["date"], idx["close"]))
    pos = {d: i for i, d in enumerate(cal)}
    out: dict[str, dict[int, float]] = {}
    for d in dates:
        if d not in pos or d not in close_map:
            continue
        i = pos[d]
        base = close_map[d]
        row = {}
        for k in horizons:
            if i + k < len(cal):
                f = close_map.get(cal[i + k])
                if f:
                    row[k] = (f / base - 1) * 100
        out[d] = row
    return out


def analyze(db: str, out_dir: Path) -> dict:
    with sqlite3.connect(db) as conn:
        df = pd.read_sql("SELECT * FROM lhb", conn)
    if df.empty:
        raise SystemExit("lhb 表为空")

    df = df.dropna(subset=["net_ratio", "ret1"])
    idx_fwd = _index_forward(db, sorted(df["date"].unique()))
    for k in (1, 2, 5, 10):
        df[f"ex{k}"] = [
            (row[f"ret{k}"] - idx_fwd.get(row["date"], {}).get(k, 0.0))
            if pd.notna(row[f"ret{k}"]) else np.nan
            for _, row in df.iterrows()
        ]

    # 分桶：按净买额/流通市值（%）五分位 + 买卖方向
    df["bucket"] = pd.qcut(df["net_ratio"], 5, labels=["Q1最卖", "Q2", "Q3", "Q4", "Q5最买"], duplicates="drop")
    rows = []
    for horizon in (1, 2, 5, 10):
        for bucket, g in df.groupby("bucket", observed=True):
            col, exc = f"ret{horizon}", f"ex{horizon}"
            rows.append({
                "horizon": f"T+{horizon}", "bucket": str(bucket), "n": len(g),
                "mean_ret": round(float(g[col].mean()), 2),
                "median_ret": round(float(g[col].median()), 2),
                "win_rate": round(float((g[col] > 0).mean() * 100), 1),
                "mean_excess": round(float(g[exc].mean()), 2),
            })
        rows.append({
            "horizon": f"T+{horizon}", "bucket": "全样本", "n": len(df),
            "mean_ret": round(float(df[col].mean()), 2),
            "median_ret": round(float(df[col].median()), 2),
            "win_rate": round(float((df[col] > 0).mean() * 100), 1),
            "mean_excess": round(float(df[exc].mean()), 2),
        })
    stats = pd.DataFrame(rows)

    # 机构偏好的粗略代理：上榜原因含"机构"
    inst = df[df["reason"].astype(str).str.contains("机构", na=False)]
    inst_rows = []
    for horizon in (1, 2, 5):
        if len(inst):
            inst_rows.append({
                "horizon": f"T+{horizon}", "n": len(inst),
                "mean_ret": round(float(inst[f"ret{horizon}"].mean()), 2),
                "win_rate": round(float((inst[f"ret{horizon}"] > 0).mean() * 100), 1),
                "mean_excess": round(float(inst[f"ex{horizon}"].mean()), 2),
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_dir / "stats.csv", index=False, encoding="utf-8-sig")
    sample = pd.concat([df.nlargest(200, "net_ratio"), df.nsmallest(200, "net_ratio")])
    sample.drop(columns=["bucket"], errors="ignore").to_csv(
        out_dir / "events_sample.csv", index=False, encoding="utf-8-sig")

    meta = {
        "events": int(len(df)),
        "dates": int(df["date"].nunique()),
        "range": [df["date"].min(), df["date"].max()],
        "factor": "龙虎榜净买额 / 流通市值 * 100 (%)",
        "benchmark": "沪深300 (sh.000300)",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "notes": [
            "收益均为东财给出的上榜后 k 日收益，已用沪深300同区间收益做超额",
            "同一股票同一天多个上榜原因已合并（净买额求和、流通市值取最大）",
            "事件是按上榜日抽样，非全市场，不能直接当策略收益",
        ],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"stats": stats, "inst": inst_rows, "meta": meta}


def write_summary(out_dir: Path, result: dict) -> None:
    stats, inst, meta = result["stats"], result["inst"], result["meta"]
    lines = [
        "# 龙虎榜因子研究：净买额 / 流通市值",
        "",
        f"- 事件数：**{meta['events']}**，覆盖 **{meta['dates']}** 个交易日（{meta['range'][0]} ~ {meta['range'][1]}）",
        "- 因子：`龙虎榜净买额 / 流通市值 × 100`（%），按五分位分桶",
        "- 收益：东财给出的上榜后 1/2/5/10 日收益，超额 = 个股收益 − 沪深300 同区间收益",
        "",
        "## 五分位分组",
        "",
        "| 持有期 | 分桶 | 样本 | 平均收益 | 中位数 | 胜率 | 平均超额 |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in stats.iterrows():
        lines.append(f"| {r['horizon']} | {r['bucket']} | {r['n']} | {r['mean_ret']:+.2f}% | "
                     f"{r['median_ret']:+.2f}% | {r['win_rate']}% | {r['mean_excess']:+.2f}% |")
    if inst:
        lines += ["", "## 上榜原因含「机构」的子样本", "",
                  "| 持有期 | 样本 | 平均收益 | 胜率 | 平均超额 |", "|---|---|---|---|---|"]
        for r in inst:
            lines.append(f"| {r['horizon']} | {r['n']} | {r['mean_ret']:+.2f}% | "
                         f"{r['win_rate']}% | {r['mean_excess']:+.2f}% |")
    lines += ["", "## 怎么读", "",
              "- 若 Q5（净买最强）在各持有期的超额显著 > 0 且随分位单调，说明因子有信息量；",
              "- 若 Q5 与 Q1 没有单调关系，或者超额接近 0，说明龙虎榜净买只是跟随涨跌，不构成信号；",
              "- 这是**事件研究**，不是可交易策略：没有考虑次日能否买到、涨停无法成交、成本等。"]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-12")
    ap.add_argument("--end", default="2026-12")
    ap.add_argument("--out", default="records/factor_lhb")
    ap.add_argument("--skip-backfill", action="store_true")
    args = ap.parse_args()

    db = get_settings().db_path
    if not args.skip_backfill:
        t = time.time()
        n = backfill(db, args.start, args.end)
        print(f"回填完成 +{n} 条，用时 {time.time()-t:.0f}s", flush=True)

    result = analyze(db, Path(args.out))
    write_summary(Path(args.out), result)
    print(f"已写入 {args.out}/summary.md")
    print(result["stats"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
