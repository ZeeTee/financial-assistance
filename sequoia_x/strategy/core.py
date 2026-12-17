"""策略管理基础（任务书 §4/§5）：统一接口、信号结构、状态机、注册中心。

设计约束（任务书 §22.2）：
- 不改动生产推荐链路：daily.py 仍读 settings.disabled_strategies；
  注册中心是**研究侧**的事实来源，并提供 config ↔ registry 漂移检查。
- 现有 16 个信号通过 ``SignalStrategyAdapter`` 适配，不重写信号逻辑。
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

# ── 状态机（§4.4）──

DRAFT, EXPERIMENTAL, PAPER, ACTIVE, DISABLED, ARCHIVED = (
    "DRAFT", "EXPERIMENTAL", "PAPER", "ACTIVE", "DISABLED", "ARCHIVED")
ALL_STATUSES = (DRAFT, EXPERIMENTAL, PAPER, ACTIVE, DISABLED, ARCHIVED)

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    DRAFT: {EXPERIMENTAL, ARCHIVED},
    EXPERIMENTAL: {PAPER, DISABLED, ARCHIVED},
    PAPER: {ACTIVE, DISABLED, ARCHIVED},
    ACTIVE: {DISABLED, ARCHIVED},
    DISABLED: {EXPERIMENTAL, PAPER, ACTIVE, ARCHIVED},
    ARCHIVED: set(),
}


class IllegalTransition(ValueError):
    pass


# ── 统一信号结构（§4.2）──

@dataclass
class StrategySignal:
    strategy_id: str
    strategy_version: str
    symbol: str
    trade_date: str
    signal_type: str                    # BUY / WATCH / NONE
    strength: float                     # 统一 0–100
    entry_price: float | None = None
    stop_price: float | None = None
    reason: str | None = None
    features: dict | None = field(default=None)

    def __post_init__(self) -> None:
        if self.signal_type not in ("BUY", "WATCH", "NONE"):
            raise ValueError(f"非法 signal_type: {self.signal_type}")
        if not 0.0 <= float(self.strength) <= 100.0:
            raise ValueError(f"strength 必须落在 0–100: {self.strength}")
        if self.features is None:
            self.features = {}


# ── 统一策略接口（§4.1）──

class BaseStrategy(ABC):
    strategy_id: str = ""
    strategy_name: str = ""
    version: str = "1.0.0"
    category: str = "technical"
    description: str = ""
    min_bars: int = 20
    # 参数规格：{name: {"type": "int|float|str|bool", "min":.., "max":.., "choices":[..]}}
    param_schema: dict[str, dict] = {}

    def get_default_params(self) -> dict:
        return {k: v.get("default") for k, v in self.param_schema.items() if "default" in v}

    def validate_params(self, params: dict) -> None:
        """类型/范围/未知参数校验（§5.2）。"""
        unknown = set(params) - set(self.param_schema)
        if unknown:
            raise ValueError(f"{self.strategy_id} 未知参数: {sorted(unknown)}")
        for name, spec in self.param_schema.items():
            if name not in params:
                continue
            val = params[name]
            typ = spec.get("type", "float")
            if typ == "int" and (not isinstance(val, int) or isinstance(val, bool)):
                raise ValueError(f"{name} 必须是整数")
            if typ == "float" and not isinstance(val, (int, float)):
                raise ValueError(f"{name} 必须是数值")
            if typ == "str" and not isinstance(val, str):
                raise ValueError(f"{name} 必须是字符串")
            if "min" in spec and val < spec["min"]:
                raise ValueError(f"{name} 不能小于 {spec['min']}")
            if "max" in spec and val > spec["max"]:
                raise ValueError(f"{name} 不能大于 {spec['max']}")
            if "choices" in spec and val not in spec["choices"]:
                raise ValueError(f"{name} 必须是 {spec['choices']} 之一")
        missing = [k for k in self.param_schema if self.param_schema[k].get("required")
                   and k not in params]
        if missing:
            raise ValueError(f"{self.strategy_id} 缺少参数: {sorted(missing)}")

    @abstractmethod
    def generate_signals(self, market_data, params: dict) -> list[StrategySignal]:
        """根据市场数据生成信号（不修改资金、不修改其他策略分数）。"""

    def compute_hits(self, ctx, params: dict) -> pd.Series:
        """可选：返回整列布尔命中（研究回测用，供引擎注入 hit_* 列）。"""
        raise NotImplementedError(f"{self.strategy_id} 未实现 compute_hits")

    def get_metadata(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "strategy_name": self.strategy_name,
            "version": self.version,
            "category": self.category,
            "description": self.description,
            "min_bars": self.min_bars,
            "param_schema": self.param_schema,
            "default_params": self.get_default_params(),
        }


# ── 现有信号适配（§4 阶段一第 7 步）──

class SignalStrategyAdapter(BaseStrategy):
    """把一个现有 ``BaseSignal`` 适配成统一策略。逻辑零改动。"""

    def __init__(self, signal_cls, version: str = "1.0.0") -> None:
        self._cls = signal_cls
        self.strategy_id = signal_cls.name
        self.strategy_name = getattr(signal_cls, "description", "") or signal_cls.name
        self.version = version
        self.min_bars = int(getattr(signal_cls, "min_bars", 20))
        self.description = getattr(signal_cls, "description", "")
        self.category = "technical"
        self.param_schema = {}
        self.signal = signal_cls()

    def generate_signals(self, market_data, params: dict) -> list[StrategySignal]:
        """``market_data`` 为 SignalContext；返回命中股票的 BUY 信号。"""
        self.validate_params(params or {})
        hits = self.signal.compute(market_data)
        if hits is None:
            return []
        hits = pd.Series(hits).fillna(False).astype(bool)
        as_of = str(getattr(market_data, "as_of", "") or "")
        out = []
        for symbol in hits.index[hits.to_numpy()]:
            out.append(StrategySignal(
                strategy_id=self.strategy_id, strategy_version=self.version,
                symbol=str(symbol), trade_date=as_of, signal_type="BUY",
                strength=100.0, reason=f"{self.strategy_id} 命中",
            ))
        return out

    def compute_mask(self, ctx) -> pd.Series:
        """整列布尔（供 IC/分位统计复用）。"""
        return pd.Series(self.signal.compute(ctx)).fillna(False).astype(bool)


def adapt_all_signals() -> list[SignalStrategyAdapter]:
    """把注册表里的全部信号适配为策略对象。"""
    from sequoia_x.recommend.signal_base import SIGNAL_REGISTRY, _ensure_registered

    _ensure_registered()
    return [SignalStrategyAdapter(cls) for cls in SIGNAL_REGISTRY.values()]


# ── 注册中心（§4.3）──

class StrategyRegistry:
    """内存注册 + 数据库持久化（状态、参数、变更历史）。"""

    def __init__(self, store) -> None:
        self.store = store
        self._strategies: dict[str, BaseStrategy] = {}

    # 内存
    def register(self, strategy: BaseStrategy, status: str = DRAFT) -> None:
        if not strategy.strategy_id:
            raise ValueError("strategy_id 不能为空")
        self._strategies[strategy.strategy_id] = strategy
        self._upsert_db(strategy, status)

    def get(self, strategy_id: str) -> BaseStrategy:
        if strategy_id not in self._strategies:
            raise KeyError(f"未注册策略: {strategy_id}")
        return self._strategies[strategy_id]

    def list_all(self) -> list[dict]:
        return [self._row(self._strategies[sid]) for sid in sorted(self._strategies)]

    def list_by_status(self, status: str) -> list[dict]:
        return [r for r in self.list_all() if r["status"] == status]

    def get_active_strategies(self) -> list[BaseStrategy]:
        return [self._strategies[r["strategy_id"]] for r in self.list_by_status(ACTIVE)]

    # 数据库
    def _upsert_db(self, strategy: BaseStrategy, status: str) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self.store._conn() as conn:
            row = conn.execute(
                "SELECT id, status FROM strategy_registry WHERE strategy_id=? AND version=?",
                (strategy.strategy_id, strategy.version)).fetchone()
            if row:
                conn.execute(
                    "UPDATE strategy_registry SET strategy_name=?, category=?, description=?, "
                    "updated_at=? WHERE id=?",
                    (strategy.strategy_name, strategy.category, strategy.description, now, row["id"]))
            else:
                conn.execute(
                    "INSERT INTO strategy_registry (strategy_id, strategy_name, version, category, "
                    "status, description, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                    (strategy.strategy_id, strategy.strategy_name, strategy.version,
                     strategy.category, status, strategy.description, now, now))
            conn.commit()

    def _row(self, strategy: BaseStrategy) -> dict:
        with self.store._conn() as conn:
            r = conn.execute(
                "SELECT * FROM strategy_registry WHERE strategy_id=? AND version=?",
                (strategy.strategy_id, strategy.version)).fetchone()
        base = strategy.get_metadata()
        if r:
            base.update({"status": r["status"], "created_at": r["created_at"],
                         "updated_at": r["updated_at"]})
        else:
            base.update({"status": DRAFT})
        return base

    def update_status(self, strategy_id: str, status: str, operator: str = "human",
                      reason: str = "") -> dict:
        """校验状态流转并记历史（§4.4）。"""
        strategy = self.get(strategy_id)
        if status not in ALL_STATUSES:
            raise ValueError(f"非法状态: {status}")
        with self.store._conn() as conn:
            r = conn.execute(
                "SELECT status FROM strategy_registry WHERE strategy_id=? AND version=?",
                (strategy_id, strategy.version)).fetchone()
            current = r["status"] if r else DRAFT
            if status != current and status not in ALLOWED_TRANSITIONS.get(current, set()):
                raise IllegalTransition(f"{strategy_id}: {current} → {status} 不允许")
            now = datetime.now().isoformat(timespec="seconds")
            conn.execute(
                "UPDATE strategy_registry SET status=?, updated_at=? "
                "WHERE strategy_id=? AND version=?", (status, now, strategy_id, strategy.version))
            conn.execute(
                "INSERT INTO strategy_status_history (strategy_id, strategy_version, from_status, "
                "to_status, operator, reason, created_at) VALUES (?,?,?,?,?,?,?)",
                (strategy_id, strategy.version, current, status, operator, reason, now))
            conn.commit()
        return {"strategy_id": strategy_id, "from": current, "to": status}

    def status_history(self, strategy_id: str | None = None) -> list[dict]:
        sql = "SELECT * FROM strategy_status_history"
        args: tuple = ()
        if strategy_id:
            sql += " WHERE strategy_id=?"
            args = (strategy_id,)
        with self.store._conn() as conn:
            return [dict(r) for r in conn.execute(sql + " ORDER BY id DESC LIMIT 200", args)]

    # 参数版本（§5.3）
    @staticmethod
    def params_hash(params: dict) -> str:
        raw = json.dumps(params, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def save_parameters(self, strategy_id: str, params: dict, parameter_version: str,
                        is_default: bool = False) -> str:
        strategy = self.get(strategy_id)
        strategy.validate_params(params)
        h = self.params_hash(params)
        now = datetime.now().isoformat(timespec="seconds")
        with self.store._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO strategy_parameters (strategy_id, strategy_version, "
                "parameter_version, params_json, params_hash, is_default, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (strategy_id, strategy.version, parameter_version,
                 json.dumps(params, ensure_ascii=False), h, int(is_default), now))
            conn.commit()
        return h

    def get_parameters(self, strategy_id: str) -> list[dict]:
        strategy = self.get(strategy_id)
        with self.store._conn() as conn:
            rows = [dict(r) for r in conn.execute(
                "SELECT parameter_version, params_json, params_hash, is_default, created_at "
                "FROM strategy_parameters WHERE strategy_id=? AND strategy_version=? "
                "ORDER BY id DESC", (strategy_id, strategy.version))]
        for r in rows:
            r["params"] = json.loads(r.pop("params_json"))
        return rows

    # 生产配置一致性（不改变生产行为）
    def sync_from_config(self, settings) -> dict:
        """把 settings.disabled_strategies 映射成 ACTIVE/DISABLED，并返回漂移信息。"""
        from sequoia_x.recommend.scoring import parse_strategies

        off = parse_strategies(getattr(settings, "disabled_strategies", ""))
        drift = {"activated": [], "disabled": [], "registered": 0}
        for sid in sorted(self._strategies):
            with self.store._conn() as conn:
                r = conn.execute(
                    "SELECT status FROM strategy_registry WHERE strategy_id=? AND version=?",
                    (sid, self._strategies[sid].version)).fetchone()
            current = r["status"] if r else DRAFT
            want = DISABLED if sid in off else ACTIVE
            if current != want:
                if current in (DRAFT, EXPERIMENTAL, PAPER):
                    # 未走完流程的不自动提升，只报告
                    drift["registered"] += 1
                    continue
                try:
                    self.update_status(sid, want, operator="config_sync",
                                       reason="与 settings.disabled_strategies 对齐")
                    drift["disabled" if want == DISABLED else "activated"].append(sid)
                except IllegalTransition:
                    drift["registered"] += 1
        return drift


def bootstrap_registry(store, settings, include_research: bool = True) -> StrategyRegistry:
    """把现有信号与内置研究策略注册进库（幂等），并按配置对齐状态。"""
    from .builtin import RESEARCH_STRATEGIES

    from sequoia_x.recommend.scoring import parse_strategies

    off = parse_strategies(getattr(settings, "disabled_strategies", ""))
    reg = StrategyRegistry(store)
    for strat in adapt_all_signals():
        reg.register(strat)
    if include_research:
        for cls in RESEARCH_STRATEGIES.values():
            reg.register(cls())
    # 首次引导：既有生产信号视为 ACTIVE（已通过基线验证），禁用集合为 DISABLED，
    # 研究策略为 EXPERIMENTAL。仅对仍是 DRAFT 的行做一次直接落库（记历史）。
    now = datetime.now().isoformat(timespec="seconds")
    with store._conn() as conn:
        for sid, strat in reg._strategies.items():
            r = conn.execute("SELECT status FROM strategy_registry WHERE strategy_id=? AND version=?",
                             (sid, strat.version)).fetchone()
            current = r["status"] if r else DRAFT
            if current != DRAFT:
                continue
            from .builtin import RESEARCH_STRATEGIES as _R
            want = EXPERIMENTAL if sid in _R else (DISABLED if sid in off else ACTIVE)
            conn.execute("UPDATE strategy_registry SET status=?, updated_at=? "
                         "WHERE strategy_id=? AND version=?", (want, now, sid, strat.version))
            conn.execute("INSERT INTO strategy_status_history (strategy_id, strategy_version, "
                         "from_status, to_status, operator, reason, created_at) "
                         "VALUES (?,?,?,?,?,?,?)",
                         (sid, strat.version, DRAFT, want, "bootstrap",
                          "首次引导：与 settings.disabled_strategies 对齐", now))
        conn.commit()
    # 默认参数版本（p001，标记 is_default）
    for sid in reg._strategies:
        try:
            if not any(p["is_default"] for p in reg.get_parameters(sid)):
                reg.save_parameters(sid, reg.get(sid).get_default_params(), "p001", True)
        except Exception:  # noqa: BLE001
            pass
    return reg
