"""SQLite 数据浏览器 API 测试（只读、白名单、分页、SQL 守卫）。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sequoia_x.web import dbexplorer
from sequoia_x.web.app import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db = tmp_path / "t.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, qty REAL)")
        conn.executemany(
            "INSERT INTO items (name, qty) VALUES (?,?)",
            [("苹果", 1.5), ("香蕉", 2.5), ("橙子", None)],
        )
        conn.execute("CREATE TABLE empty_t (x TEXT)")
        conn.commit()
    monkeypatch.setattr(dbexplorer, "_db_path", lambda: str(db))
    monkeypatch.setattr(dbexplorer, "_COUNT_CACHE", {})
    # 共享内存里的 settings 不参与，直接返回临时库
    return TestClient(app)


def test_tables_lists_user_tables(client: TestClient):
    r = client.get("/api/db/tables")
    assert r.status_code == 200
    names = [t["name"] for t in r.json()]
    assert "items" in names and "empty_t" in names
    assert not any(n.startswith("sqlite_") for n in names)


def test_rows_pagination_and_search(client: TestClient):
    r = client.get("/api/db/rows", params={"table": "items", "limit": 2})
    body = r.json()
    assert r.status_code == 200
    assert len(body["rows"]) == 2 and body["truncated"] is True
    assert body["total"] == 3

    r2 = client.get("/api/db/rows", params={"table": "items", "q": "香蕉"})
    assert [row["name"] for row in r2.json()["rows"]] == ["香蕉"]


def test_rows_rejects_unknown_table(client: TestClient):
    assert client.get("/api/db/rows", params={"table": "sqlite_master"}).status_code == 404
    assert client.get("/api/db/rows", params={"table": "nope"}).status_code == 404


def test_rows_rejects_unknown_order_column(client: TestClient):
    r = client.get("/api/db/rows", params={"table": "items", "order": "1=1; DROP"})
    assert r.status_code == 400


def test_schema_endpoint(client: TestClient):
    r = client.get("/api/db/schema", params={"table": "items"})
    body = r.json()
    assert r.status_code == 200
    assert [c["name"] for c in body["columns"]] == ["id", "name", "qty"]
    assert body["columns"][0]["pk"] is True
    assert "CREATE TABLE items" in body["ddl"]


def test_query_allows_select(client: TestClient):
    r = client.post("/api/db/query", json={"sql": "SELECT name FROM items ORDER BY id"})
    assert r.status_code == 200
    assert r.json()["rows"] == [["苹果"], ["香蕉"], ["橙子"]]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM items",
        "UPDATE items SET name='x'",
        "DROP TABLE items",
        "INSERT INTO items (name) VALUES ('x')",
        "SELECT 1; SELECT 2",
        "PRAGMA table_info(items)",
        "ATTACH DATABASE ':memory:' AS x",
    ],
)
def test_query_blocks_writes_and_multi_statements(client: TestClient, sql: str):
    r = client.post("/api/db/query", json={"sql": sql})
    assert r.status_code == 403
    # 数据没被改动
    assert client.get("/api/db/rows", params={"table": "items"}).json()["total"] == 3


def test_query_row_cap(client: TestClient):
    r = client.post(
        "/api/db/query",
        json={"sql": "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<800) "
                     "SELECT x FROM c"},
    )
    body = r.json()
    assert r.status_code == 200
    assert len(body["rows"]) == 500 and body["truncated"] is True


def test_export_csv(client: TestClient):
    r = client.get("/api/db/export.csv", params={"table": "items"})
    assert r.status_code == 200
    assert "attachment" in r.headers["content-disposition"]
    text = r.text.lstrip("\ufeff")
    assert text.splitlines()[0] == "id,name,qty"
    assert "苹果" in text


def test_token_required_when_configured(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_EXPLORER_TOKEN", "s3cret")
    assert client.get("/api/db/tables").status_code == 401
    assert client.get("/api/db/tables", params={"token": "s3cret"}).status_code == 200
    assert client.get("/api/db/tables", headers={"X-DB-Token": "s3cret"}).status_code == 200


def test_db_page_served(client: TestClient):
    r = client.get("/db")
    assert r.status_code == 200
    assert "SQLite" in r.text