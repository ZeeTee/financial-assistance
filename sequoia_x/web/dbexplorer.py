"""SQLite 数据浏览器 API：只读、有超时、有行数上限。

挂载在 FastAPI 上，页面是 /db，API 前缀 /api/db。

安全设计（重要）：
- 连接一律 `file:...?mode=ro` + `PRAGMA query_only=ON`，物理上不能写；
- SQL 控制台只允许单条 SELECT / WITH / EXPLAIN 语句；
- 所有查询带 progress_handler 超时（默认 10s）与返回行数上限（默认 500）；
- 表名/列名一律走白名单或双引号转义，不做字符串拼接；
- 若设置环境变量 DB_EXPLORER_TOKEN，则所有 /api/db/* 请求需带
  `X-DB-Token` 头或 `token` 查询参数（公网暴露时强烈建议设置）。
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse

router = APIRouter(prefix="/api/db", tags=["db"])

ROW_CAP = 500
QUERY_TIMEOUT_S = 10.0
COUNT_TIMEOUT_S = 1.5

_COUNT_CACHE: dict[str, tuple[float, int | None]] = {}
_COUNT_TTL = 120.0


def _db_path() -> str:
    from sequoia_x.core.config import get_settings

    return get_settings().db_path


def _connect() -> sqlite3.Connection:
    p = _db_path()
    if not Path(p).exists():
        raise HTTPException(status_code=503, detail=f"数据库不存在：{p}")
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _deadline_guard(conn: sqlite3.Connection, seconds: float) -> dict[str, float]:
    """安装 progress_handler：超时即中断查询。返回可复用的状态字典。"""
    state = {"start": time.monotonic(), "aborted": 0.0}

    def handler() -> int:
        if time.monotonic() - state["start"] > seconds:
            state["aborted"] = time.monotonic()
            return 1  # 非 0 → 中断
        return 0

    conn.set_progress_handler(handler, 2000)
    return state


def _clear_guard(conn: sqlite3.Connection) -> None:
    conn.set_progress_handler(None, 0)


def _require_token(request: Request, token: str | None) -> None:
    expected = os.environ.get("DB_EXPLORER_TOKEN", "").strip()
    if not expected:
        return
    given = token or request.headers.get("x-db-token", "")
    if given != expected:
        raise HTTPException(status_code=401, detail="需要正确的 token")


def _tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [r["name"] for r in rows]


def _count(conn: sqlite3.Connection, table: str) -> int | None:
    """带超时的行数统计；太大或太慢返回 None（前端显示 —）。"""
    now = time.monotonic()
    cached = _COUNT_CACHE.get(table)
    if cached and now - cached[0] < _COUNT_TTL:
        return cached[1]

    state = _deadline_guard(conn, COUNT_TIMEOUT_S)
    n: int | None
    try:
        n = int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
    except sqlite3.OperationalError:
        n = None
    finally:
        _clear_guard(conn)
    if state["aborted"]:
        n = None
    _COUNT_CACHE[table] = (now, n)
    return n


def _columns(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    return [
        {
            "name": r["name"],
            "type": r["type"] or "",
            "notnull": bool(r["notnull"]),
            "pk": bool(r["pk"]),
            "default": r["dflt_value"],
        }
        for r in rows
    ]


def _check_table(conn: sqlite3.Connection, table: str) -> str:
    tables = _tables(conn)
    if table not in tables:
        raise HTTPException(status_code=404, detail=f"表不存在：{table}")
    return table


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _open_token_ok(request: Request) -> None:
    """解析 token（查询参数或请求头）。"""
    _require_token(request, request.query_params.get("token"))


@router.get("/info")
def api_db_info() -> JSONResponse:
    p = _db_path()
    path = Path(p)
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"数据库不存在：{p}")
    conn = _connect()
    try:
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        page_count = conn.execute("PRAGMA page_count").fetchone()[0]
        tables = _tables(conn)
    finally:
        conn.close()
    return JSONResponse(
        {
            "path": str(path.resolve()),
            "size_mb": round(path.stat().st_size / 1024 / 1024, 1),
            "journal_mode": journal,
            "page_size": page_size,
            "page_count": page_count,
            "table_count": len(tables),
            "token_required": bool(os.environ.get("DB_EXPLORER_TOKEN", "").strip()),
        }
    )


@router.get("/tables")
def api_db_tables(request: Request) -> JSONResponse:
    _open_token_ok(request)
    conn = _connect()
    try:
        out = []
        for t in _tables(conn):
            cols = _columns(conn, t)
            out.append(
                {
                    "name": t,
                    "rows": _count(conn, t),
                    "columns": len(cols),
                    "kind": "table",
                }
            )
    finally:
        conn.close()
    return JSONResponse(out)


@router.get("/schema")
def api_db_schema(request: Request, table: str = Query(...)) -> JSONResponse:
    _open_token_ok(request)
    conn = _connect()
    try:
        t = _check_table(conn, table)
        cols = _columns(conn, t)
        idx = [
            {
                "name": r["name"],
                "unique": bool(r["unique"]),
                "columns": [c["name"] for c in _columns(conn, t)],
            }
            for r in conn.execute(f'PRAGMA index_list("{t}")').fetchall()
        ]
        # 补上每个索引实际的列
        for item in idx:
            try:
                item["columns"] = [
                    r["name"]
                    for r in conn.execute(f'PRAGMA index_info("{item["name"]}")').fetchall()
                ]
            except sqlite3.Error:
                item["columns"] = []
        ddl_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name=?", (t,)
        ).fetchone()
        ddl = ddl_row["sql"] if ddl_row else ""
    finally:
        conn.close()
    return JSONResponse({"table": t, "columns": cols, "indexes": idx, "ddl": ddl})


@router.get("/rows")
def api_db_rows(
    request: Request,
    table: str = Query(...),
    limit: int = Query(default=100, ge=1, le=ROW_CAP),
    offset: int = Query(default=0, ge=0),
    order: str | None = None,
    desc: int = 0,
    q: str | None = None,
) -> JSONResponse:
    """分页读取一张表。`q` 对全部文本列做 LIKE 模糊匹配。"""
    _open_token_ok(request)
    conn = _connect()
    try:
        t = _check_table(conn, table)
        cols = _columns(conn, t)
        names = [c["name"] for c in cols]

        order_sql = ""
        if order:
            if order not in names:
                raise HTTPException(status_code=400, detail=f"排序列不存在：{order}")
            order_sql = f" ORDER BY {_quote_ident(order)} {'DESC' if desc else 'ASC'}"

        where_sql, params = "", []
        if q:
            text_cols = [c["name"] for c in cols if any(k in c["type"].upper() for k in ("CHAR", "TEXT", "CLOB"))]
            if not text_cols:
                text_cols = names
            where_sql = " WHERE " + " OR ".join(
                f"CAST({_quote_ident(n)} AS TEXT) LIKE ?" for n in text_cols
            )
            params = [f"%{q}%"] * len(text_cols)

        state = _deadline_guard(conn, QUERY_TIMEOUT_S)
        try:
            cur = conn.execute(
                f"SELECT * FROM {_quote_ident(t)}{where_sql}{order_sql} LIMIT ? OFFSET ?",
                (*params, limit + 1, offset),
            )
            fetched = cur.fetchall()
        except sqlite3.OperationalError as exc:
            raise HTTPException(status_code=408 if state["aborted"] else 400, detail=str(exc)) from exc
        finally:
            _clear_guard(conn)

        truncated = len(fetched) > limit
        rows = [dict(r) for r in fetched[:limit]]
        total = _count(conn, t) if not q else None
    finally:
        conn.close()
    return JSONResponse(
        {
            "table": t,
            "columns": names,
            "rows": rows,
            "limit": limit,
            "offset": offset,
            "truncated": truncated,
            "total": total,
        }
    )


def warmup() -> None:
    """预热点：启动时后台把各表行数算一遍并缓存，避免首个请求等十几秒。"""
    try:
        conn = _connect()
    except Exception:  # noqa: BLE001
        return
    try:
        for t in _tables(conn):
            _count(conn, t)
    except Exception:  # noqa: BLE001
        pass
    finally:
        conn.close()


_ALLOWED_PREFIX = ("select", "with", "explain")


@router.post("/query")
async def api_db_query(request: Request) -> JSONResponse:
    """只读 SQL 控制台：单条 SELECT / WITH / EXPLAIN。"""
    _open_token_ok(request)
    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="请求体必须是 JSON") from exc
    sql = str(body.get("sql", "")).strip().rstrip(";").strip()
    if not sql:
        raise HTTPException(status_code=400, detail="SQL 不能为空")
    low = sql.lower()
    if not low.startswith(_ALLOWED_PREFIX):
        raise HTTPException(status_code=403, detail="只允许 SELECT / WITH / EXPLAIN")
    if ";" in sql:
        raise HTTPException(status_code=403, detail="只允许单条语句")
    for bad in ("attach", "detach", "pragma", "vacuum", "insert", "update", "delete", "drop", "alter", "create"):
        if f" {bad} " in f" {low} " or low.startswith(bad):
            raise HTTPException(status_code=403, detail=f"禁止的关键字：{bad}")

    conn = _connect()
    t0 = time.monotonic()
    state = _deadline_guard(conn, QUERY_TIMEOUT_S)
    try:
        cur = conn.execute(sql)
        fetched = cur.fetchmany(ROW_CAP + 1)
        columns = [d[0] for d in (cur.description or [])]
    except sqlite3.OperationalError as exc:
        raise HTTPException(status_code=408 if state["aborted"] else 400, detail=str(exc)) from exc
    finally:
        _clear_guard(conn)
        conn.close()
    elapsed = round((time.monotonic() - t0) * 1000, 1)
    return JSONResponse(
        {
            "columns": columns,
            "rows": [list(r) for r in fetched[:ROW_CAP]],
            "truncated": len(fetched) > ROW_CAP,
            "row_cap": ROW_CAP,
            "elapsed_ms": elapsed,
        }
    )


@router.get("/export.csv")
def api_db_export(
    request: Request,
    table: str = Query(...),
    limit: int = Query(default=5000, ge=1, le=50000),
) -> PlainTextResponse:
    """导出整表为 CSV（最多 limit 行）。"""
    _open_token_ok(request)
    conn = _connect()
    try:
        t = _check_table(conn, table)
        state = _deadline_guard(conn, QUERY_TIMEOUT_S * 3)
        try:
            cur = conn.execute(f"SELECT * FROM {_quote_ident(t)} LIMIT ?", (limit,))
            rows = cur.fetchall()
            columns = [d[0] for d in (cur.description or [])]
        except sqlite3.OperationalError as exc:
            raise HTTPException(status_code=408 if state["aborted"] else 400, detail=str(exc)) from exc
        finally:
            _clear_guard(conn)
    finally:
        conn.close()

    def esc(v: Any) -> str:
        if v is None:
            return ""
        s = str(v)
        if any(ch in s for ch in ',"\n\r'):
            return '"' + s.replace('"', '""') + '"'
        return s

    lines = [",".join(columns)]
    lines += [",".join(esc(v) for v in tuple(r)) for r in rows]
    return PlainTextResponse(
        "\ufeff" + "\n".join(lines),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{t}.csv"'},
    )