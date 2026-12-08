"""看板数据查询：把 SQLite 里的回测 / 台账读成 JSON，供 API 与静态导出共用。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd


def _conn(db: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def runs(db: str) -> list[dict]:
    with _conn(db) as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT id,name,start,end,initial_cash,status,created_at,params,metrics_json "
            "FROM bt_run ORDER BY id DESC"
        )]
    out = []
    for r in rows:
        m = json.loads(r.pop("metrics_json") or "{}")
        p = json.loads(r.pop("params") or "{}")
        out.append({
            **r,
            "total_return_pct": m.get("total_return_pct"),
            "max_drawdown_pct": m.get("max_drawdown_pct"),
            "sharpe": m.get("sharpe"),
            "trades": m.get("trades"),
            "win_rate_pct": m.get("win_rate_pct"),
            "profit_factor": m.get("profit_factor"),
            "exposure_cap": p.get("exposure_cap"),
            "slippage": p.get("slippage_used", p.get("slippage")),
        })
    return out


def _latest_run_id(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT MAX(id) FROM bt_run WHERE status='done'").fetchone()
    return row[0] if row and row[0] is not None else None


def overview(db: str, run_id: int | None = None) -> dict:
    with _conn(db) as conn:
        rid = run_id or _latest_run_id(conn)
        if rid is None:
            return {"ok": False, "reason": "还没有回测记录"}
        run = conn.execute("SELECT * FROM bt_run WHERE id=?", (rid,)).fetchone()
        eq = pd.read_sql(
            "SELECT date,equity,cash,position_value,positions,exposure,csi300,drawdown "
            "FROM bt_equity WHERE run_id=? ORDER BY date", conn, params=(rid,)
        )
        trades = pd.read_sql("SELECT * FROM bt_trade WHERE run_id=?", conn, params=(rid,))
    metrics = json.loads(run["metrics_json"] or "{}")
    params = json.loads(run["params"] or "{}")

    # 净值归一：便于与基准同图比较
    eq["strategy"] = eq["equity"] / float(eq["equity"].iloc[0]) * 100 if len(eq) else []
    if "csi300" in eq and eq["csi300"].notna().any():
        b0 = eq["csi300"].dropna().iloc[0]
        eq["benchmark"] = eq["csi300"] / b0 * 100
    else:
        eq["benchmark"] = None

    by_strategy = metrics.get("by_strategy", [])
    by_industry = metrics.get("by_industry", [])
    best = trades.sort_values("pnl", ascending=False).head(5).to_dict("records") if len(trades) else []
    worst = trades.sort_values("pnl").head(5).to_dict("records") if len(trades) else []
    return {
        "ok": True,
        "run": {**dict(run), "metrics": metrics, "params": params},
        "equity": eq.to_dict("records"),
        "monthly": metrics.get("monthly", []),
        "by_strategy": by_strategy,
        "by_industry": by_industry,
        "best": best,
        "worst": worst,
    }


def trades(db: str, run_id: int | None = None, strategy: str | None = None,
           industry: str | None = None, limit: int = 500) -> list[dict]:
    with _conn(db) as conn:
        rid = run_id or _latest_run_id(conn)
        if rid is None:
            return []
        sql = "SELECT * FROM bt_trade WHERE run_id=?"
        params: list = [rid]
        if strategy:
            sql += " AND strategies LIKE ?"
            params.append(f"%{strategy}%")
        if industry:
            sql += " AND industry=?"
            params.append(industry)
        sql += " ORDER BY exit_date DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in conn.execute(sql, tuple(params))]


def plan_dates(db: str, run_id: int | None = None) -> list[str]:
    with _conn(db) as conn:
        rid = run_id or _latest_run_id(conn)
        if rid is None:
            return []
        return [r[0] for r in conn.execute(
            "SELECT as_of FROM bt_plan WHERE run_id=? ORDER BY as_of", (rid,)
        )]


def plan(db: str, as_of: str, run_id: int | None = None) -> dict | None:
    with _conn(db) as conn:
        rid = run_id or _latest_run_id(conn)
        if rid is None:
            return None
        row = conn.execute(
            "SELECT json FROM bt_plan WHERE run_id=? AND as_of=?", (rid, as_of)
        ).fetchone()
    return json.loads(row["json"]) if row else None


def live(db: str) -> dict:
    """实盘/纸上跟踪：最近计划、未平仓推荐、结算统计。"""
    plans = sorted(Path("data/plans").glob("*.json")) if Path("data/plans").exists() else []
    latest_plan = None
    if plans:
        try:
            latest_plan = json.loads(plans[-1].read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            latest_plan = None

    with _conn(db) as conn:
        has_rec = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='rec'"
        ).fetchone()
        if not has_rec:
            return {"plan": latest_plan, "open": [], "stats": {}, "settlements": []}
        open_recs = [dict(r) for r in conn.execute(
            "SELECT as_of,trade_date,symbol,name,industry,score,strategies,ref_close,"
            "entry_low,entry_high,stop,target1,weight,status FROM rec "
            "WHERE status='open' ORDER BY as_of DESC LIMIT 40"
        )]
        settlements = [dict(r) for r in conn.execute(
            "SELECT r.as_of, r.symbol, r.name, s.offset_days, s.date, s.ret_pct "
            "FROM rec_settlement s JOIN rec r ON r.id=s.rec_id "
            "ORDER BY s.date DESC LIMIT 200"
        )]
    return {"plan": latest_plan, "open": open_recs, "settlements": settlements}


def stats(db: str) -> dict:
    from sequoia_x.recommend.store import Store

    store = Store(db)
    return store.rec_stats()
