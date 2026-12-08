"""回测结果落库：bt_run / bt_plan / bt_trade / bt_equity。

与实盘台账（recommend/store.py 的 rec / rec_settlement）分表，
避免把回测曲线误当实盘成绩。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS bt_run (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT, start TEXT, end TEXT,
    initial_cash REAL, params TEXT,
    status TEXT DEFAULT 'done',
    metrics_json TEXT,
    created_at TEXT,
    notes TEXT
);
CREATE TABLE IF NOT EXISTS bt_plan (
    run_id INTEGER NOT NULL, as_of TEXT NOT NULL,
    trade_date TEXT, regime TEXT, max_exposure REAL,
    json TEXT,
    PRIMARY KEY (run_id, as_of)
);
CREATE TABLE IF NOT EXISTS bt_trade (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    symbol TEXT, name TEXT, industry TEXT, strategies TEXT,
    entry_date TEXT, entry_price REAL, qty REAL,
    exit_date TEXT, exit_price REAL, exit_reason TEXT,
    pnl REAL, ret_pct REAL, r_multiple REAL, cost REAL, hold_days INTEGER
);
CREATE INDEX IF NOT EXISTS idx_bt_trade_run ON bt_trade (run_id);
CREATE TABLE IF NOT EXISTS bt_equity (
    run_id INTEGER NOT NULL, date TEXT NOT NULL,
    equity REAL, cash REAL, position_value REAL,
    positions INTEGER, exposure REAL, csi300 REAL, drawdown REAL,
    PRIMARY KEY (run_id, date)
);
"""


class BacktestStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=60)
        conn.row_factory = sqlite3.Row
        return conn

    # ── 写入 ──

    def create_run(self, name: str, start: str, end: str, initial_cash: float,
                   params: dict | None = None, notes: str = "") -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO bt_run (name,start,end,initial_cash,params,status,created_at,notes) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (name, start, end, initial_cash,
                 json.dumps(params or {}, ensure_ascii=False, default=str),
                 "running", datetime.now().isoformat(timespec="seconds"), notes),
            )
            conn.commit()
            return int(cur.lastrowid)

    def save_result(self, run_id: int, equity: pd.DataFrame, trades: pd.DataFrame,
                    plans: dict[str, dict], metrics: dict) -> None:
        eq = equity.copy()
        if not eq.empty:
            peak = eq["equity"].cummax()
            eq["drawdown"] = eq["equity"] / peak - 1.0
        with self._conn() as conn:
            if not eq.empty:
                conn.executemany(
                    "INSERT OR REPLACE INTO bt_equity "
                    "(run_id,date,equity,cash,position_value,positions,exposure,csi300,drawdown) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    [
                        (run_id, r["date"], r["equity"], r["cash"], r["position_value"],
                         r["positions"], r["exposure"], r.get("csi300"), r.get("drawdown"))
                        for r in eq.to_dict("records")
                    ],
                )
            if trades is not None and not trades.empty:
                conn.executemany(
                    "INSERT INTO bt_trade (run_id,symbol,name,industry,strategies,"
                    "entry_date,entry_price,qty,exit_date,exit_price,exit_reason,"
                    "pnl,ret_pct,r_multiple,cost,hold_days) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        (run_id, r["symbol"], r.get("name"), r.get("industry"),
                         r.get("strategies"), r["entry_date"], r["entry_price"], r["qty"],
                         r["exit_date"], r["exit_price"], r["exit_reason"],
                         r["pnl"], r["ret_pct"], r["r_multiple"], r["cost"],
                         r.get("hold_days"))
                        for r in trades.to_dict("records")
                    ],
                )
            if plans:
                conn.executemany(
                    "INSERT OR REPLACE INTO bt_plan "
                    "(run_id,as_of,trade_date,regime,max_exposure,json) VALUES (?,?,?,?,?,?)",
                    [
                        (run_id, day, p.get("trade_date"),
                         (p.get("market") or {}).get("regime"),
                         (p.get("market") or {}).get("max_exposure_pct"),
                         json.dumps(p, ensure_ascii=False, default=str))
                        for day, p in plans.items()
                    ],
                )
            conn.execute(
                "UPDATE bt_run SET status='done', metrics_json=? WHERE id=?",
                (json.dumps(metrics, ensure_ascii=False, default=str), run_id),
            )
            conn.commit()

    def mark_failed(self, run_id: int, message: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE bt_run SET status='failed', notes=? WHERE id=?", (message[:900], run_id)
            )
            conn.commit()

    # ── 读取 ──

    def latest_run(self) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM bt_run ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def get_run(self, run_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM bt_run WHERE id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    def list_runs(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id,name,start,end,initial_cash,status,created_at,metrics_json "
                "FROM bt_run ORDER BY id DESC"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            m = json.loads(d.pop("metrics_json") or "{}")
            d["total_return_pct"] = m.get("total_return_pct")
            d["max_drawdown_pct"] = m.get("max_drawdown_pct")
            d["trades"] = m.get("trades")
            d["win_rate_pct"] = m.get("win_rate_pct")
            out.append(d)
        return out

    def equity(self, run_id: int) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql(
                "SELECT * FROM bt_equity WHERE run_id=? ORDER BY date", conn, params=(run_id,)
            )

    def trades(self, run_id: int) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql(
                "SELECT * FROM bt_trade WHERE run_id=? ORDER BY exit_date", conn, params=(run_id,)
            )

    def plan(self, run_id: int, as_of: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT json FROM bt_plan WHERE run_id=? AND as_of=?", (run_id, as_of)
            ).fetchone()
        return json.loads(row["json"]) if row else None

    def plan_dates(self, run_id: int) -> list[str]:
        with self._conn() as conn:
            return [r["as_of"] for r in conn.execute(
                "SELECT as_of FROM bt_plan WHERE run_id=? ORDER BY as_of", (run_id,)
            )]
