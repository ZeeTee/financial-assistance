"""策略研究 API（任务书 §12/§18.6）：直接调用处理函数，不依赖 HTTP 客户端。"""

from __future__ import annotations

import json

import pytest

from sequoia_x.core.config import Settings
from sequoia_x.recommend.store import Store
from sequoia_x.strategy.core import bootstrap_registry


@pytest.fixture()
def api(tmp_path, monkeypatch):
    st = Settings(feishu_webhook_url="http://example.invalid/hook",
                  db_path=str(tmp_path / "t.db"), boards="main")
    import sequoia_x.web.app as appmod

    monkeypatch.setattr(appmod, "get_settings", lambda: st)
    bootstrap_registry(Store(st.db_path, boards_cfg=st.boards), st)
    return appmod


def _body(resp):
    return json.loads(resp.body)


class TestStrategyApi:
    def test_list(self, api):
        d = _body(api.api_strategies())
        assert len(d["strategies"]) >= 17
        assert set(d["statuses"]) == {"DRAFT", "EXPERIMENTAL", "PAPER", "ACTIVE",
                                      "DISABLED", "ARCHIVED"}
        active = [r["strategy_id"] for r in d["strategies"] if r["status"] == "ACTIVE"]
        assert "rps" in active

    def test_filter_status_and_keyword(self, api):
        d = _body(api.api_strategies(status="EXPERIMENTAL"))
        assert [r["strategy_id"] for r in d["strategies"]] == ["breakout_quality"]
        d = _body(api.api_strategies(keyword="tur"))
        assert any(r["strategy_id"] == "turtle" for r in d["strategies"])

    def test_detail_and_params(self, api):
        d = _body(api.api_strategy_detail("rps"))
        assert d["strategy"]["strategy_id"] == "rps"
        assert d["parameters"][0]["parameter_version"] == "p001"

    def test_status_change_and_illegal(self, api):
        from fastapi import HTTPException

        d = _body(api.api_strategy_status("rps", {"status": "DISABLED"}))
        assert d["to"] == "DISABLED"
        assert _body(api.api_strategy_status("rps", {"status": "ACTIVE"}))["to"] == "ACTIVE"
        # ACTIVE → EXPERIMENTAL 不允许（只能先 DISABLED/ARCHIVED）
        with pytest.raises(HTTPException) as exc:
            api.api_strategy_status("rps", {"status": "EXPERIMENTAL"})
        assert exc.value.status_code == 409
        with pytest.raises(HTTPException) as exc2:
            api.api_strategy_status("rps", {"status": "BOGUS"})
        assert exc2.value.status_code == 400


class TestExperimentApi:
    def test_create_and_list(self, api):
        d = _body(api.api_create_experiment({
            "experiment_type": "single", "strategy_id": "breakout_quality",
            "start_date": "2026-09-01", "end_date": "2026-12-16",
            "params": {"breakout_period": 20},
        }))
        assert d["status"] == "PENDING"
        rows = _body(api.api_experiments())["experiments"]
        assert rows[0]["experiment_id"] == d["experiment_id"]
        detail = _body(api.api_experiment_detail(d["experiment_id"]))
        assert detail["strategy_id"] == "breakout_quality"

    def test_bad_type_rejected(self, api):
        from fastapi import HTTPException

        with pytest.raises(HTTPException):
            api.api_create_experiment({"experiment_type": "nope", "start_date": "2026-09-01",
                                       "end_date": "2026-12-16"})

    def test_missing_dates_rejected(self, api):
        from fastapi import HTTPException

        with pytest.raises(HTTPException):
            api.api_create_experiment({"experiment_type": "single",
                                       "strategy_id": "breakout_quality"})

    def test_report_absent_is_null(self, api):
        d = _body(api.api_create_experiment({
            "experiment_type": "single", "strategy_id": "breakout_quality",
            "start_date": "2026-09-01", "end_date": "2026-12-16",
        }))
        rep = _body(api.api_experiment_report(d["experiment_id"]))
        assert rep["markdown"] is None

    def test_cancel_pending(self, api):
        d = _body(api.api_create_experiment({
            "experiment_type": "weight", "strategy_id": "rps",
            "start_date": "2026-09-01", "end_date": "2026-12-16",
            "weights": {"rps": 1.2},
        }))
        c = _body(api.api_cancel_experiment(d["experiment_id"]))
        assert c["status"] == "CANCELLED"

    def test_parameter_search_create(self, api):
        d = _body(api.api_parameter_search({
            "strategy_id": "breakout_quality",
            "start_date": "2026-09-01", "end_date": "2026-12-16",
            "ranges": {"breakout_period": [10, 20]}, "max_combos": 4,
        }))
        assert d["status"] == "PENDING"
