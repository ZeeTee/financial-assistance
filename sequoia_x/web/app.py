"""本地看板：FastAPI + 单页 HTML + 本地 ECharts。

启动：
    .venv/bin/uvicorn sequoia_x.web.app:app --host 127.0.0.1 --port 8787

只监听回环地址；数据全部来自本地 SQLite 与 data/plans，不上传任何东西。
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from sequoia_x.core.config import get_settings
from sequoia_x.web import queries

WEB_DIR = Path(__file__).parent
STATIC_DIR = WEB_DIR / "static"

app = FastAPI(title="Sequoia-X 看板", docs_url=None, redoc_url=None)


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


@app.get("/api/health")
def api_health() -> JSONResponse:
    return JSONResponse({"ok": True, "db": _db()})
