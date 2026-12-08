"""看板查询层测试：不启动 HTTP 服务，直接验证 SQL → JSON。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sequoia_x.backtest.store import BacktestStore
from sequoia_x.web import queries


def _make_run(tmp_path: Path) -> tuple[str, int]:
    db = str(tmp_path / "t.db")
    store = BacktestStore(db)
    rid = store.create_run("test", "2026-10-01", "2026-10-31", 1_000_000,
                           {"exposure_cap": 0.8, "slippage": 0.001})
    equity = pd.DataFrame([
        {"date": "2026-10-01", "equity": 1_000_000, "cash": 1_000_000,
         "position_value": 0, "positions": 0, "exposure": 0.0, "csi300": 4000.0},
        {"date": "2026-10-02", "equity": 1_010_000, "cash": 500_000,
         "position_value": 510_000, "positions": 2, "exposure": 0.5, "csi300": 4020.0},
    ])
    trades = pd.DataFrame([{
        "symbol": "600000", "name": "浦发银行", "industry": "银行",
        "strategies": "turtle,rps", "entry_date": "2026-10-01", "entry_price": 10.0,
        "qty": 1000, "exit_date": "2026-10-02", "exit_price": 10.1,
        "exit_reason": "target", "pnl": 100.0, "ret_pct": 1.0,
        "r_multiple": 1.5, "cost": 5.0, "hold_days": 1,
    }])
    metrics = {"total_return_pct": 1.0, "max_drawdown_pct": -0.5, "sharpe": 1.2,
               "trades": 1, "win_rate_pct": 100.0, "profit_factor": 3.0,
               "monthly": [{"month": "2026-10", "ret_pct": 1.0, "days": 2,
                            "end_equity": 1_010_000}],
               "by_strategy": [{"name": "turtle", "pnl": 100.0, "trades": 1,
                                "win_rate_pct": 100.0}]}
    store.save_result(rid, equity, trades, {"2026-10-01": {"as_of": "2026-10-01",
                                                           "trade_date": "2026-10-02",
                                                           "market": {"regime": "bull",
                                                                      "max_exposure_pct": 80.0},
                                                           "orders": []}}, metrics)
    return db, rid


def test_runs_and_overview(tmp_path: Path) -> None:
    db, rid = _make_run(tmp_path)
    runs = queries.runs(db)
    assert runs and runs[0]["id"] == rid
    assert runs[0]["total_return_pct"] == 1.0
    assert runs[0]["exposure_cap"] == 0.8

    o = queries.overview(db, rid)
    assert o["ok"] is True
    assert len(o["equity"]) == 2
    # 归一化：首日 = 100，次日 +1%
    assert o["equity"][0]["strategy"] == 100.0
    assert abs(o["equity"][1]["strategy"] - 101.0) < 1e-6
    assert o["equity"][0]["benchmark"] == 100.0
    assert o["monthly"][0]["month"] == "2026-10"
    assert o["by_strategy"][0]["name"] == "turtle"


def test_trades_filters(tmp_path: Path) -> None:
    db, rid = _make_run(tmp_path)
    rows = queries.trades(db, rid)
    assert len(rows) == 1 and rows[0]["symbol"] == "600000"
    assert len(queries.trades(db, rid, strategy="rps")) == 1
    assert len(queries.trades(db, rid, strategy="ma_volume")) == 0
    assert len(queries.trades(db, rid, industry="银行")) == 1
    assert len(queries.trades(db, rid, industry="电子")) == 0


def test_plans(tmp_path: Path) -> None:
    db, rid = _make_run(tmp_path)
    dates = queries.plan_dates(db, rid)
    assert dates == ["2026-10-01"]
    p = queries.plan(db, "2026-10-01", rid)
    assert p["trade_date"] == "2026-10-02"
    assert queries.plan(db, "1999-01-01", rid) is None


def test_overview_without_runs(tmp_path: Path) -> None:
    db = str(tmp_path / "empty.db")
    BacktestStore(db)          # 只建表
    assert queries.runs(db) == []
    assert queries.overview(db)["ok"] is False
    assert queries.trades(db) == []
    assert queries.plan_dates(db) == []


def test_live_reads_plan_json(tmp_path: Path, monkeypatch) -> None:
    db, rid = _make_run(tmp_path)
    plan_dir = tmp_path / "data" / "plans"
    plan_dir.mkdir(parents=True)
    (plan_dir / "2026-10-01.json").write_text(json.dumps({
        "as_of": "2026-10-01", "trade_date": "2026-10-02",
        "market": {"regime": "bull", "max_exposure_pct": 80.0},
        "orders": [{"symbol": "600000", "name": "浦发银行", "weight": 0.1,
                    "entry_low": 9.8, "entry_high": 10.2, "stop": 9.5, "target1": 11.0}],
    }), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    live = queries.live(db)
    assert live["plan"]["as_of"] == "2026-10-01"
    assert live["open"] == []
