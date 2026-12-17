"""策略管理基础（任务书 §4/§5/§18.1）。"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from sequoia_x.recommend.signal_base import BaseSignal
from sequoia_x.recommend.store import Store
from sequoia_x.strategy.builtin import BreakoutQualityStrategy
from sequoia_x.strategy.core import (
    ACTIVE, ALL_STATUSES, ALLOWED_TRANSITIONS, DRAFT, DISABLED, EXPERIMENTAL,
    PAPER, IllegalTransition, SignalStrategyAdapter, StrategyRegistry, StrategySignal,
)


@pytest.fixture()
def store(tmp_path):
    return Store(str(tmp_path / "t.db"), boards_cfg={})


class _DummySignal(BaseSignal):
    _abstract = True          # 不进全局 SIGNAL_REGISTRY，避免污染其他测试
    name = "dummy_sig"
    weight = 1.0
    min_bars = 5
    description = "测试用"

    def compute(self, ctx):
        return pd.Series([True, False, True], index=["A", "B", "C"])


class TestSignalStruct:
    def test_rejects_bad_type(self):
        with pytest.raises(ValueError):
            StrategySignal("s", "1", "A", "2026-01-01", "HOLD", 50.0)

    def test_strength_range(self):
        with pytest.raises(ValueError):
            StrategySignal("s", "1", "A", "2026-01-01", "BUY", 101.0)
        assert StrategySignal("s", "1", "A", "2026-01-01", "BUY", 0.0).strength == 0.0


class TestStrategyInterface:
    def test_default_and_validation(self):
        s = BreakoutQualityStrategy()
        assert s.get_default_params()["breakout_period"] == 20
        s.validate_params({"breakout_period": 10, "volume_ratio": 1.2,
                           "min_rps": 75, "max_atr_pct": 0.06})

    def test_rejects_out_of_range_and_unknown(self):
        s = BreakoutQualityStrategy()
        with pytest.raises(ValueError):
            s.validate_params({"breakout_period": 1})
        with pytest.raises(ValueError):
            s.validate_params({"min_rps": 120})
        with pytest.raises(ValueError):
            s.validate_params({"nope": 1})
        with pytest.raises(ValueError):
            s.validate_params({"breakout_period": 10.5})

    def test_metadata_has_schema(self):
        m = BreakoutQualityStrategy().get_metadata()
        assert m["strategy_id"] == "breakout_quality" and "param_schema" in m

    def test_adapter_generates_buy_signals(self):
        from types import SimpleNamespace

        ad = SignalStrategyAdapter(_DummySignal)
        sigs = ad.generate_signals(SimpleNamespace(as_of="2026-01-05"), {})
        assert {s.symbol for s in sigs} == {"A", "C"}
        assert all(s.signal_type == "BUY" and s.strength == 100.0 for s in sigs)

    def test_compute_hits_matches_signal(self):
        from types import SimpleNamespace

        ad = SignalStrategyAdapter(_DummySignal)
        hits = ad.compute_mask(SimpleNamespace(as_of="2026-01-05"))
        assert list(hits.index[hits]) == ["A", "C"]


class TestStatusMachine:
    def test_transitions_declared_for_all(self):
        assert set(ALLOWED_TRANSITIONS) == set(ALL_STATUSES)

    def test_happy_path_and_history(self, store):
        reg = StrategyRegistry(store)
        reg.register(BreakoutQualityStrategy(), status=DRAFT)
        assert reg.update_status("breakout_quality", EXPERIMENTAL)["to"] == EXPERIMENTAL
        reg.update_status("breakout_quality", PAPER)
        reg.update_status("breakout_quality", ACTIVE)
        h = reg.status_history("breakout_quality")
        assert [x["to_status"] for x in h][:3] == [ACTIVE, PAPER, EXPERIMENTAL]

    def test_illegal_transition_rejected(self, store):
        reg = StrategyRegistry(store)
        reg.register(BreakoutQualityStrategy(), status=DRAFT)
        with pytest.raises(IllegalTransition):
            reg.update_status("breakout_quality", ACTIVE)   # DRAFT 不能直接 ACTIVE

    def test_archived_is_terminal(self, store):
        reg = StrategyRegistry(store)
        reg.register(BreakoutQualityStrategy(), status=DRAFT)
        reg.update_status("breakout_quality", EXPERIMENTAL)
        reg.update_status("breakout_quality", DISABLED)
        reg.update_status("breakout_quality", ACTIVE)
        reg.update_status("breakout_quality", "ARCHIVED")
        with pytest.raises(IllegalTransition):
            reg.update_status("breakout_quality", ACTIVE)


class TestParameters:
    def test_hash_stable(self):
        p = {"breakout_period": 20, "min_rps": 85}
        assert StrategyRegistry.params_hash(p) == StrategyRegistry.params_hash(dict(p))

    def test_save_and_read(self, store):
        reg = StrategyRegistry(store)
        reg.register(BreakoutQualityStrategy(), status=EXPERIMENTAL)
        h = reg.save_parameters("breakout_quality", {"breakout_period": 10}, "p002")
        rows = reg.get_parameters("breakout_quality")
        assert rows[0]["parameter_version"] == "p002"
        assert rows[0]["params_hash"] == h and rows[0]["params"]["breakout_period"] == 10

    def test_invalid_params_not_saved(self, store):
        reg = StrategyRegistry(store)
        reg.register(BreakoutQualityStrategy(), status=EXPERIMENTAL)
        with pytest.raises(ValueError):
            reg.save_parameters("breakout_quality", {"breakout_period": -1}, "pbad")

    def test_unknown_strategy(self, store):
        reg = StrategyRegistry(store)
        with pytest.raises(KeyError):
            reg.get("nope")
