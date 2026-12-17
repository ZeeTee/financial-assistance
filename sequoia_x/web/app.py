"""本地看板：FastAPI + 单页 HTML + 本地 ECharts。

启动：
    .venv/bin/uvicorn sequoia_x.web.app:app --host 127.0.0.1 --port 8787

只监听回环地址；数据全部来自本地 SQLite 与 data/plans，不上传任何东西。
"""

from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from sequoia_x.core.config import get_settings
from sequoia_x.web import queries
from sequoia_x.web.dbexplorer import router as db_router, warmup

WEB_DIR = Path(__file__).parent
STATIC_DIR = WEB_DIR / "static"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """启动时后台预热各表行数，首个 /api/db/tables 请求不必等十几秒。"""
    threading.Thread(target=warmup, daemon=True).start()
    yield


app = FastAPI(title="Sequoia-X 看板", docs_url=None, redoc_url=None, lifespan=lifespan)
app.include_router(db_router)



def _db() -> str:
    return get_settings().db_path


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/runs")
def api_runs() -> JSONResponse:
    return JSONResponse(queries.runs(_db()))


@app.get("/api/overview")
def api_overview(run: int | None = Query(default=None)) -> JSONResponse:
    try:
        data = queries.overview(_db(), run)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if not data.get("ok"):
        return JSONResponse(data, status_code=404)
    return JSONResponse(data)


@app.get("/api/trades")
def api_trades(
    run: int | None = None,
    strategy: str | None = None,
    industry: str | None = None,
    limit: int = 500,
) -> JSONResponse:
    return JSONResponse(queries.trades(_db(), run, strategy, industry, limit))


@app.get("/api/plan_dates")
def api_plan_dates(run: int | None = None) -> JSONResponse:
    return JSONResponse(queries.plan_dates(_db(), run))


@app.get("/api/plan")
def api_plan(as_of: str, run: int | None = None) -> JSONResponse:
    p = queries.plan(_db(), as_of, run)
    if p is None:
        raise HTTPException(status_code=404, detail="该日期没有计划")
    return JSONResponse(p)


@app.get("/api/live")
def api_live() -> JSONResponse:
    return JSONResponse(queries.live(_db()))


@app.get("/api/stats")
def api_stats() -> JSONResponse:
    return JSONResponse(queries.stats(_db()))


@app.get("/db")
def db_explorer() -> FileResponse:
    """SQLite 数据浏览器页面。"""
    return FileResponse(str(STATIC_DIR / "db.html"))


@app.get("/api/pnl/daily")
def api_pnl_daily(limit: int = 60) -> JSONResponse:
    """纸上组合逐日盯市收益（含累计）。"""
    from sequoia_x.core.config import get_settings
    from sequoia_x.recommend.store import Store

    st = get_settings()
    return JSONResponse(Store(st.db_path, boards_cfg=st.boards).daily_pnl_series(limit=limit))


@app.get("/api/paper-outcomes/stats")
def api_paper_outcome_stats(horizon: int = 5, since: str | None = None) -> JSONResponse:
    """候选决策归因：rule / llm(keep/watch/reject) 的多周期净收益与超额。"""
    from sequoia_x.core.config import get_settings
    from sequoia_x.recommend.store import Store

    st = get_settings()
    if horizon not in Store.HORIZONS:
        raise HTTPException(400, f"horizon 只能是 {list(Store.HORIZONS)}")
    return JSONResponse(Store(st.db_path, boards_cfg=st.boards).paper_outcome_stats(
        horizon=horizon, since=since))


@app.get("/api/paper-outcomes")
def api_paper_outcomes(signal_date: str | None = None, limit: int = 200) -> JSONResponse:
    """明细：某个信号日的全部跟踪行（含未成交与被拒绝的股票）。"""
    from sequoia_x.core.config import get_settings
    from sequoia_x.recommend.store import Store

    st = get_settings()
    store = Store(st.db_path, boards_cfg=st.boards)
    with store._conn() as conn:
        if signal_date:
            rows = conn.execute(
                "SELECT * FROM paper_outcome WHERE signal_date=? ORDER BY source, "
                "CASE decision WHEN 'buy' THEN 0 WHEN 'keep' THEN 1 WHEN 'watch' THEN 2 ELSE 3 END, "
                "COALESCE(excess_5d, 0) DESC LIMIT ?", (signal_date, limit)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM paper_outcome ORDER BY signal_date DESC, source LIMIT ?",
                (limit,)).fetchall()
    return JSONResponse({"rows": [dict(r) for r in rows]})


@app.get("/api/factor-stats")
def api_factor_stats(window: int = 120, horizon: int = 5, regime: str = "all",
                     min_n: int = 0) -> JSONResponse:
    """历史因子统计快照（单因子/交集/数量桶/状态条件）。"""
    import json as _json

    from sequoia_x.core.config import get_settings
    from sequoia_x.recommend.store import Store

    st = get_settings()
    store = Store(st.db_path, boards_cfg=st.boards)
    with store._conn() as conn:
        row = conn.execute(
            "SELECT MAX(as_of) FROM factor_stat_snapshot WHERE window=? AND horizon=?",
            (window, horizon)).fetchone()
        as_of = row[0] if row else None
        if not as_of:
            return JSONResponse({"as_of": None, "window": window, "horizon": horizon, "rows": []})
        rows = conn.execute(
            "SELECT factor, regime, sample_count, metrics_json FROM factor_stat_snapshot "
            "WHERE as_of=? AND window=? AND horizon=? AND regime=? AND sample_count>=? "
            "ORDER BY sample_count DESC", (as_of, window, horizon, regime, min_n)).fetchall()
    out = []
    for r in rows:
        m = _json.loads(r["metrics_json"])
        out.append({"factor": r["factor"], "regime": r["regime"], "n": r["sample_count"], **m})
    return JSONResponse({"as_of": as_of, "window": window, "horizon": horizon, "rows": out})


@app.get("/api/research-notes")
def api_research_notes(limit: int = 9) -> JSONResponse:
    from sequoia_x.core.config import get_settings
    from sequoia_x.recommend import research
    from sequoia_x.recommend.store import Store

    st = get_settings()
    store = Store(st.db_path, boards_cfg=st.boards)
    return JSONResponse({"notes": research.latest_research_notes(store, limit=limit)})


@app.get("/api/oos-report")
def api_oos_report() -> JSONResponse:
    from sequoia_x.core.config import get_settings
    from sequoia_x.recommend import oos
    from sequoia_x.recommend.store import Store

    st = get_settings()
    store = Store(st.db_path, boards_cfg=st.boards)
    rep = oos.latest_report(store)
    return JSONResponse(rep or {"recommendation": "insufficient_evidence", "note": "尚未生成评估"})


# ══ 策略研究（任务书 §12）══

def _strategy_ctx():
    from sequoia_x.recommend.store import Store
    from sequoia_x.strategy.core import bootstrap_registry

    st = get_settings()
    store = Store(st.db_path, boards_cfg=st.boards)
    return st, store, bootstrap_registry(store, st)


@app.get("/api/strategies")
def api_strategies(status: str | None = None, category: str | None = None,
                   keyword: str | None = None) -> JSONResponse:
    _, _, reg = _strategy_ctx()
    rows = reg.list_all()
    if status:
        rows = [r for r in rows if r["status"] == status]
    if category:
        rows = [r for r in rows if r.get("category") == category]
    if keyword:
        kw = keyword.lower()
        rows = [r for r in rows if kw in r["strategy_id"].lower()
                or kw in str(r.get("strategy_name", "")).lower()]
    from sequoia_x.strategy.core import ALL_STATUSES

    return JSONResponse({"strategies": rows, "statuses": list(ALL_STATUSES)})


@app.get("/api/strategies/{strategy_id}")
def api_strategy_detail(strategy_id: str) -> JSONResponse:
    _, _, reg = _strategy_ctx()
    try:
        strat = reg.get(strategy_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    return JSONResponse({"strategy": reg._row(strat),
                         "parameters": reg.get_parameters(strategy_id),
                         "history": reg.status_history(strategy_id)})


@app.get("/api/strategies/{strategy_id}/parameters")
def api_strategy_params(strategy_id: str) -> JSONResponse:
    _, _, reg = _strategy_ctx()
    try:
        return JSONResponse({"parameters": reg.get_parameters(strategy_id)})
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.patch("/api/strategies/{strategy_id}/status")
def api_strategy_status(strategy_id: str, payload: dict = Body(...)) -> JSONResponse:
    from sequoia_x.strategy.core import IllegalTransition

    _, _, reg = _strategy_ctx()
    status = str(payload.get("status") or "")
    try:
        res = reg.update_status(strategy_id, status,
                                operator=str(payload.get("operator") or "human"),
                                reason=str(payload.get("reason") or ""))
    except IllegalTransition as exc:
        raise HTTPException(409, str(exc)) from exc
    except (KeyError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return JSONResponse(res)


@app.post("/api/experiments")
def api_create_experiment(payload: dict = Body(...)) -> JSONResponse:
    from sequoia_x.strategy.core import ACTIVE, DISABLED
    from sequoia_x.strategy.experiments import ExperimentManager, ExperimentSpec

    st, store, reg = _strategy_ctx()
    etype = str(payload.get("experiment_type") or "single")
    if etype not in ("single", "incremental", "ablation", "weight", "parameter"):
        raise HTTPException(400, "experiment_type 非法")
    baseline = payload.get("baseline_strategies")
    if baseline is None:
        baseline = [r["strategy_id"] for r in reg.list_all() if r["status"] == ACTIVE]
    try:
        spec = ExperimentSpec(
            experiment_name=str(payload.get("experiment_name") or f"{etype} 实验"),
            experiment_type=etype,
            start=str(payload["start_date"]), end=str(payload["end_date"]),
            strategy_id=payload.get("strategy_id"),
            strategy_version=payload.get("strategy_version"),
            params=payload.get("params") or {},
            baseline_strategies=list(baseline),
            experiment_strategies=list(payload.get("experiment_strategies") or []),
            weights=payload.get("weights") or {},
            initial_cash=payload.get("initial_cash"),
            portfolio_mode=str(payload.get("portfolio_mode") or "signal_enhance"),
        )
        exp_id = ExperimentManager(store, st).create(spec)
    except (KeyError, ValueError) as exc:
        raise HTTPException(400, f"参数错误: {exc}") from exc
    return JSONResponse({"experiment_id": exp_id, "status": "PENDING"})


@app.get("/api/experiments")
def api_experiments(limit: int = 50, status: str | None = None) -> JSONResponse:
    from sequoia_x.strategy.experiments import ExperimentManager

    _, store, _ = _strategy_ctx()
    return JSONResponse({"experiments": ExperimentManager(store).list(limit, status)})


@app.get("/api/experiments/{experiment_id}")
def api_experiment_detail(experiment_id: str) -> JSONResponse:
    from sequoia_x.strategy.experiments import ExperimentManager

    _, store, _ = _strategy_ctx()
    exp = ExperimentManager(store).get(experiment_id)
    if not exp:
        raise HTTPException(404, "实验不存在")
    return JSONResponse(exp)


@app.get("/api/experiments/{experiment_id}/metrics")
def api_experiment_metrics(experiment_id: str) -> JSONResponse:
    from sequoia_x.strategy.experiments import ExperimentManager

    _, store, _ = _strategy_ctx()
    return JSONResponse({"metrics": ExperimentManager(store).metrics(experiment_id)})


@app.get("/api/experiments/{experiment_id}/contribution")
def api_experiment_contribution(experiment_id: str) -> JSONResponse:
    from sequoia_x.strategy.experiments import ExperimentManager

    _, store, _ = _strategy_ctx()
    return JSONResponse(ExperimentManager(store).contribution(experiment_id) or {})


@app.get("/api/experiments/{experiment_id}/report")
def api_experiment_report(experiment_id: str) -> JSONResponse:
    from sequoia_x.strategy.experiments import ExperimentManager

    _, store, _ = _strategy_ctx()
    exp = ExperimentManager(store).get(experiment_id)
    if not exp:
        raise HTTPException(404, "实验不存在")
    sid = exp.get("strategy_id") or "portfolio"
    from sequoia_x.strategy.report import REPORT_ROOT

    path = REPORT_ROOT / sid / experiment_id / "summary.md"
    return JSONResponse({"markdown": path.read_text(encoding="utf-8") if path.exists() else None,
                         "path": str(path)})


@app.post("/api/experiments/{experiment_id}/run")
def api_run_experiment(experiment_id: str) -> JSONResponse:
    import subprocess
    import sys

    from sequoia_x.strategy.experiments import ExperimentManager

    st, store, _ = _strategy_ctx()
    exp = ExperimentManager(store).get(experiment_id)
    if not exp:
        raise HTTPException(404, "实验不存在")
    if exp["status"] == "RUNNING":
        raise HTTPException(409, "实验正在运行")
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_experiment.py"
    subprocess.Popen([sys.executable, str(script), "--experiment-id", experiment_id],
                     cwd=str(script.parent.parent), stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    return JSONResponse({"experiment_id": experiment_id, "status": "RUNNING"})


@app.post("/api/experiments/{experiment_id}/cancel")
def api_cancel_experiment(experiment_id: str) -> JSONResponse:
    from sequoia_x.strategy.experiments import ExperimentManager

    _, store, _ = _strategy_ctx()
    mgr = ExperimentManager(store)
    exp = mgr.get(experiment_id)
    if not exp:
        raise HTTPException(404, "实验不存在")
    if exp["status"] == "RUNNING":
        raise HTTPException(409, "运行中的实验无法取消（等它结束）")
    mgr._set_status(experiment_id, "CANCELLED")
    return JSONResponse({"experiment_id": experiment_id, "status": "CANCELLED"})


@app.post("/api/experiments/parameter-search")
def api_parameter_search(payload: dict = Body(...)) -> JSONResponse:
    from sequoia_x.strategy.experiments import ExperimentManager, ExperimentSpec

    st, store, reg = _strategy_ctx()
    try:
        spec = ExperimentSpec(
            experiment_name=str(payload.get("experiment_name") or "参数实验"),
            experiment_type="parameter",
            start=str(payload["start_date"]), end=str(payload["end_date"]),
            strategy_id=str(payload["strategy_id"]),
            params={"ranges": payload.get("ranges") or {},
                    "max_combos": int(payload.get("max_combos") or 6)},
            baseline_strategies=[str(payload["strategy_id"])],
            initial_cash=payload.get("initial_cash"),
        )
        exp_id = ExperimentManager(store, st).create(spec)
    except (KeyError, ValueError) as exc:
        raise HTTPException(400, f"参数错误: {exc}") from exc
    return JSONResponse({"experiment_id": exp_id, "status": "PENDING"})


@app.get("/api/score-factors")
def api_score_factors(window: int = 120, horizon: int = 5) -> JSONResponse:
    """评分加减分项验证：分桶收益 + 每条规则的应用/未应用差额。"""
    from sequoia_x.recommend.store import Store
    from sequoia_x.strategy import score_factors as sf

    st = get_settings()
    return JSONResponse(sf.latest_score_factor_stats(
        Store(st.db_path, boards_cfg=st.boards), window=window, horizon=horizon))


@app.post("/api/score-factors/refresh")
def api_score_factors_refresh(payload: dict = Body(default={})) -> JSONResponse:
    from sequoia_x.recommend.store import Store
    from sequoia_x.strategy import score_factors as sf

    st = get_settings()
    store = Store(st.db_path, boards_cfg=st.boards)
    as_of = payload.get("as_of") or store.last_completed_trading_day()
    window = int(payload.get("window") or 120)
    horizon = int(payload.get("horizon") or 5)
    stats = sf.compute_score_factor_stats(store, as_of, windows=(window,), horizon=horizon)
    sf.save_score_factor_stats(store, as_of, stats)
    return JSONResponse({"as_of": as_of, "rows": len(stats)})


@app.get("/api/health")
def api_health() -> JSONResponse:
    return JSONResponse({"ok": True, "db": _db()})


# ── LLM 相关 API ──


@app.get("/api/llm/plans")
def api_llm_plans(limit: int = 30) -> JSONResponse:
    """获取最近的 LLM 策略列表。"""
    import sqlite3

    with sqlite3.connect(_db()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, as_of, trade_date, market_comment, model_used, tokens_used, "
            "created_at FROM llm_plan ORDER BY as_of DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return JSONResponse([dict(r) for r in rows])


@app.get("/api/llm/plan")
def api_llm_plan(as_of: str) -> JSONResponse:
    """获取某日的 LLM 策略详情。"""
    import sqlite3

    with sqlite3.connect(_db()) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM llm_plan WHERE as_of=?", (as_of,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="该日期无 LLM 策略")
    result = dict(row)
    # Parse JSON fields
    for field in ("orders_json", "validated_orders_json"):
        if result.get(field):
            try:
                result[field] = json.loads(result[field])
            except (json.JSONDecodeError, TypeError):
                pass
    return JSONResponse(result)


@app.get("/api/llm/reviews")
def api_llm_reviews(limit: int = 30) -> JSONResponse:
    """获取最近的复盘列表。"""
    import sqlite3

    with sqlite3.connect(_db()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, date, model_used, tokens_used, created_at FROM llm_review "
            "ORDER BY date DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return JSONResponse([dict(r) for r in rows])


@app.get("/api/llm/review")
def api_llm_review(date: str) -> JSONResponse:
    """获取某日的复盘详情。"""
    import sqlite3

    with sqlite3.connect(_db()) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM llm_review WHERE date=?", (date,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="该日期无复盘记录")
    result = dict(row)
    for field in ("adjustments_json", "execution_summary", "pnl_summary"):
        if result.get(field):
            try:
                result[field] = json.loads(result[field])
            except (json.JSONDecodeError, TypeError):
                pass
    return JSONResponse(result)


@app.get("/api/paper-tracking")
def api_paper_tracking(days: int = 30) -> JSONResponse:
    """获取纸上跟踪对比数据（规则 vs LLM）。"""
    import sqlite3

    with sqlite3.connect(_db()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT date, source, symbol, action, weight, entry_price, exit_price, "
            "ret_pct, pnl, hit_stop, hit_target, hold_days "
            "FROM paper_tracking ORDER BY date DESC LIMIT ?",
            (days * 20,),  # ~20 orders per day max
        ).fetchall()
    return JSONResponse([dict(r) for r in rows])


@app.get("/api/paper-tracking/stats")
def api_paper_tracking_stats() -> JSONResponse:
    """纸上跟踪汇总统计：规则 vs LLM 的胜率/收益对比。"""
    import sqlite3

    with sqlite3.connect(_db()) as conn:
        conn.row_factory = sqlite3.Row
        stats = {}
        for source in ("rule", "llm"):
            row = conn.execute(
                "SELECT COUNT(*) as n, "
                "AVG(CASE WHEN ret_pct IS NOT NULL THEN ret_pct ELSE 0 END) as avg_ret, "
                "SUM(CASE WHEN ret_pct > 0 THEN 1 ELSE 0 END) as wins, "
                "SUM(hit_stop) as stops, SUM(hit_target) as targets "
                "FROM paper_tracking WHERE source=? AND ret_pct IS NOT NULL",
                (source,),
            ).fetchone()
            n = row["n"] or 0
            stats[source] = {
                "trades": n,
                "avg_ret": round(row["avg_ret"] or 0, 2),
                "win_rate": round((row["wins"] or 0) / max(n, 1) * 100, 1),
                "stops": row["stops"] or 0,
                "targets": row["targets"] or 0,
            }
    return JSONResponse(stats)
