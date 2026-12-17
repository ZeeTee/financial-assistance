"""策略实验管理（任务书 §6/§7/§8）。

复用现有回测：``backtest.simulator.Simulator`` + ``backtest.metrics``，
不重写引擎、不改成交口径。实验通过 ``settings`` 注入策略集与权重：
``disabled_strategies``（= 全注册表 − 实验策略集）与 ``strategy_weights``。

四类实验（§6.1）：single / incremental / ablation / weight。
四层贡献（§7）：独立预测能力、组合增量、增量选股价值、互补性。
"""

from __future__ import annotations

import json
import secrets
import subprocess
import traceback
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from sequoia_x.backtest.simulator import Simulator
from sequoia_x.core.config import get_settings
from sequoia_x.recommend.signal_base import SIGNAL_REGISTRY, _ensure_registered
from sequoia_x.recommend.signals import SignalEngine

from . import analytics

EXPERIMENT_TYPES = ("single", "incremental", "ablation", "weight", "parameter")
# 实验级选项，不属于策略参数（避免传给 validate_params 报未知参数）
RESERVED_PARAMS = {"validation", "rolling_n", "ranges", "max_combos"}


def _all_strategy_ids(extra: list[str] | None = None) -> list[str]:
    _ensure_registered()
    return sorted(set(SIGNAL_REGISTRY) | set(extra or []))


def _commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL, timeout=5).strip()
    except Exception:  # noqa: BLE001
        return None


def _data_snapshot(store) -> str | None:
    with store._conn() as conn:
        return conn.execute("SELECT MAX(date) FROM stock_daily").fetchone()[0]


@dataclass
class ExperimentSpec:
    experiment_name: str
    experiment_type: str
    start: str
    end: str
    strategy_id: str | None = None
    strategy_version: str | None = None
    params: dict = field(default_factory=dict)
    baseline_strategies: list[str] = field(default_factory=list)
    experiment_strategies: list[str] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)
    initial_cash: float | None = None
    portfolio_mode: str = "signal_enhance"


class ExperimentRunner:
    def __init__(self, store, engine: SignalEngine, settings, start: str, end: str,
                 initial_cash: float | None = None) -> None:
        self.store = store
        self.engine = engine
        self.settings = settings
        self.start = start
        self.end = end
        self.initial_cash = float(initial_cash or settings.initial_cash)
        self._fwd_cache: dict | None = None

    # ── 配置注入 ──
    def _settings_for(self, strategies: list[str], weights: dict[str, float] | None = None):
        all_ids = _all_strategy_ids([s.strategy_id for s in self.engine.extra_strategies])
        unknown = [s for s in strategies if s not in all_ids]
        if unknown:
            raise ValueError(f"未知策略: {unknown}")
        disabled = [s for s in all_ids if s not in strategies]
        # 研究策略不在 SIGNAL_REGISTRY，需要显式给权重才能进入打分
        merged = dict(weights or {})
        for extra in self.engine.extra_strategies:
            # 只给「本次组合包含」的研究策略权重；基线组合必须看不到它
            if extra.strategy_id in strategies:
                merged.setdefault(extra.strategy_id, 1.0)
        return self.settings.model_copy(update={
            "disabled_strategies": ",".join(disabled),
            "strategy_weights": json.dumps(merged, ensure_ascii=False),
        })

    # ── 组合回测（两种模式都走 signal_enhance；§8.2 明确标注）──
    def run_portfolio(self, strategies: list[str], weights: dict[str, float] | None = None,
                      progress=None) -> dict:
        cfg = self._settings_for(strategies, weights)
        sim = Simulator(self.store, self.engine, cfg, self.start, self.end,
                        self.initial_cash, exposure_cap=None)
        res = sim.run(progress=progress)
        summary = analytics.portfolio_metrics(res["equity"], res["trades"], self.initial_cash)
        return {"summary": summary, "equity": res["equity"], "trades": res["trades"],
                "plans": res["plans"], "strategies": strategies,
                "weights": weights or {}, "portfolio_mode": "signal_enhance"}

    # ── 四类实验 ──
    def run_single(self, strategy_id: str, params: dict | None = None) -> dict:
        portfolio = self.run_portfolio([strategy_id])
        standalone = analytics.standalone_signal_metrics(
            self.store, strategy_id, self.start, self.end)
        return {"type": "single", "strategy_id": strategy_id,
                "standalone": standalone, "portfolio": portfolio["summary"],
                "equity": portfolio["equity"], "trades": portfolio["trades"],
                "plans": portfolio["plans"]}

    def run_incremental(self, baseline: list[str], added: str) -> dict:
        if added in baseline:
            raise ValueError(f"{added} 已在基线中，请用 ablation")
        exp = baseline + [added]
        a = self.run_portfolio(baseline)
        b = self.run_portfolio(exp)
        cmp_ = analytics.compare_metrics(a["summary"], b["summary"])
        selection = self._selection_value(a["plans"], b["plans"], horizon=5)
        overlap = analytics.overlap_metrics(self.store, exp, self.start, self.end)
        return {"type": "incremental", "added": added,
                "baseline_strategies": baseline, "experiment_strategies": exp,
                "baseline_summary": a["summary"], "experiment_summary": b["summary"],
                "comparison": cmp_, "selection_value": selection, "overlap": overlap,
                "equity_a": a["equity"], "equity_b": b["equity"], "trades": b["trades"]}

    def run_ablation(self, baseline: list[str], removed: str) -> dict:
        if removed not in baseline:
            raise ValueError(f"{removed} 不在基线中，请用 incremental")
        exp = [s for s in baseline if s != removed]
        if not exp:
            raise ValueError("剔除后组合为空")
        a = self.run_portfolio(baseline)
        b = self.run_portfolio(exp)
        cmp_ = analytics.compare_metrics(a["summary"], b["summary"])
        return {"type": "ablation", "removed": removed,
                "baseline_strategies": baseline, "experiment_strategies": exp,
                "baseline_summary": a["summary"], "experiment_summary": b["summary"],
                "comparison": cmp_,
                "equity_a": a["equity"], "equity_b": b["equity"], "trades": b["trades"]}

    def run_weight(self, baseline: list[str], weights: dict[str, float]) -> dict:
        a = self.run_portfolio(baseline)
        b = self.run_portfolio(baseline, weights)
        cmp_ = analytics.compare_metrics(a["summary"], b["summary"])
        return {"type": "weight", "baseline_strategies": baseline, "weights": weights,
                "baseline_summary": a["summary"], "experiment_summary": b["summary"],
                "comparison": cmp_,
                "equity_a": a["equity"], "equity_b": b["equity"], "trades": b["trades"]}

    # ── 增量选股价值（§7.3）──
    def _forward_returns(self) -> pd.DataFrame:
        if self._fwd_cache is not None:
            return self._fwd_cache
        end_plus = (date.fromisoformat(self.end) + timedelta(days=45)).isoformat()
        with self._conn() as conn:
            df = pd.read_sql(
                "SELECT symbol,date,close FROM stock_daily WHERE date>=? AND date<=?",
                conn, params=(self.start, end_plus))
        if df.empty:
            self._fwd_cache = pd.DataFrame()
        else:
            self._fwd_cache = df.pivot(index="date", columns="symbol", values="close")
            self._fwd_cache.index = [str(x) for x in self._fwd_cache.index]
        return self._fwd_cache

    def _conn(self):
        return self.store._conn()

    def _selection_value(self, plans_a: dict, plans_b: dict, horizon: int = 5) -> dict:
        """新增/被替换股票的 T+k 收益差 = replacement alpha（§7.3）。"""
        px = self._forward_returns()
        days = self.store.trading_days(self.start, (date.fromisoformat(self.end) + timedelta(days=60)).isoformat())
        pos = {d: i for i, d in enumerate(days)}

        def ret(day: str, symbol: str) -> float | None:
            i = pos.get(day)
            if i is None or i + horizon >= len(days) or px.empty:
                return None
            tgt = days[i + horizon]
            if day not in px.index or tgt not in px.index:
                return None
            try:
                a, b = px.at[day, symbol], px.at[tgt, symbol]
            except KeyError:
                return None
            if pd.isna(a) or pd.isna(b) or not a:
                return None
            return float((b / a - 1) * 100)

        added_rets, removed_rets, solo_rets, both_rets = [], [], [], []
        days_common = sorted(set(plans_a) & set(plans_b))
        for d in days_common:
            sa = {o["symbol"] for o in (plans_a[d].get("orders") or [])}
            sb = {o["symbol"] for o in (plans_b[d].get("orders") or [])}
            for s in sb - sa:
                v = ret(d, s)
                if v is not None:
                    added_rets.append(v)
            for s in sa - sb:
                v = ret(d, s)
                if v is not None:
                    removed_rets.append(v)
            for s in sa & sb:
                v = ret(d, s)
                if v is not None:
                    both_rets.append(v)
        # 单独命中（实验组合里有、基线完全没有该策略）
        return {
            "days_compared": len(days_common),
            "added_n": len(added_rets),
            "removed_n": len(removed_rets),
            "added_mean_ret": round(float(np.mean(added_rets)), 3) if added_rets else None,
            "removed_mean_ret": round(float(np.mean(removed_rets)), 3) if removed_rets else None,
            "replacement_alpha": (round(float(np.mean(added_rets) - np.mean(removed_rets)), 3)
                                  if added_rets and removed_rets else None),
            "both_mean_ret": round(float(np.mean(both_rets)), 3) if both_rets else None,
            "horizon": horizon,
        }


class ExperimentManager:
    """实验生命周期：创建 → 运行 → 指标/贡献/报告落库。"""

    def __init__(self, store, settings=None) -> None:
        self.store = store
        self.settings = settings or get_settings()
        self._engine: SignalEngine | None = None

    # 引擎按需加载（一次实验内复用）
    def engine(self, start: str, extra_strategies: list | None = None) -> SignalEngine:
        if self._engine is None:
            load_start = (date.fromisoformat(start) - timedelta(days=400)).isoformat()
            self._engine = SignalEngine(store=self.store, load_start=load_start,
                                        extra_strategies=extra_strategies).prepare()
        return self._engine

    def create(self, spec: ExperimentSpec) -> str:
        if spec.experiment_type not in EXPERIMENT_TYPES:
            raise ValueError(f"非法实验类型: {spec.experiment_type}")
        exp_id = f"EXP-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        now = datetime.now().isoformat(timespec="seconds")
        baseline_cfg = {
            "strategies": spec.baseline_strategies,
            "weights": spec.weights,
            "settings": {
                "risk_per_trade": self.settings.risk_per_trade,
                "max_single_weight": self.settings.max_single_weight,
                "max_positions": self.settings.max_positions,
                "entry_min_score": self.settings.entry_min_score,
                "market_gate_mode": self.settings.market_gate_mode,
                "market_gate_warn_exposure_pct": self.settings.market_gate_warn_exposure_pct,
            },
        }
        exp_cfg = {"strategies": spec.experiment_strategies or spec.baseline_strategies,
                   "weights": spec.weights, "params": spec.params}
        with self.store._conn() as conn:
            conn.execute(
                "INSERT INTO strategy_experiments (experiment_id, experiment_name, experiment_type, "
                "portfolio_mode, status, strategy_id, strategy_version, params_json, "
                "baseline_config_json, experiment_config_json, start_date, end_date, initial_cash, "
                "benchmark, cost_model_json, backtest_config_json, code_commit, data_snapshot, "
                "created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (exp_id, spec.experiment_name, spec.experiment_type, spec.portfolio_mode,
                 "PENDING", spec.strategy_id, spec.strategy_version,
                 json.dumps(spec.params, ensure_ascii=False),
                 json.dumps(baseline_cfg, ensure_ascii=False),
                 json.dumps(exp_cfg, ensure_ascii=False),
                 spec.start, spec.end, float(spec.initial_cash or self.settings.initial_cash),
                 "sh.000300",
                 json.dumps({"commission": self.settings.commission,
                             "stamp_tax": self.settings.stamp_tax,
                             "slippage": self.settings.slippage}, ensure_ascii=False),
                 json.dumps({"disabled_strategies": self.settings.disabled_strategies,
                             "strategy_weights": self.settings.strategy_weights}, ensure_ascii=False),
                 _commit(), _data_snapshot(self.store), now))
            conn.commit()
        return exp_id

    def get(self, exp_id: str) -> dict | None:
        with self.store._conn() as conn:
            r = conn.execute("SELECT * FROM strategy_experiments WHERE experiment_id=?",
                             (exp_id,)).fetchone()
        return dict(r) if r else None

    def list(self, limit: int = 50, status: str | None = None) -> list[dict]:
        sql = "SELECT * FROM strategy_experiments"
        args: tuple = ()
        if status:
            sql += " WHERE status=?"
            args = (status,)
        with self.store._conn() as conn:
            return [dict(r) for r in conn.execute(
                sql + " ORDER BY id DESC LIMIT ?", (*args, limit))]

    def _set_status(self, exp_id: str, status: str, error: str | None = None) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        col = "completed_at" if status in ("COMPLETED", "FAILED", "CANCELLED") else "started_at"
        with self.store._conn() as conn:
            conn.execute(
                f"UPDATE strategy_experiments SET status=?, {col}=?, error_message=? "
                "WHERE experiment_id=?", (status, now, error, exp_id))
            conn.commit()

    def run(self, exp_id: str) -> dict:
        """执行实验并落库；失败置 FAILED，不抛给调用方。"""
        exp = self.get(exp_id)
        if not exp:
            raise KeyError(exp_id)
        if exp["status"] == "RUNNING":
            raise RuntimeError("实验正在运行")
        self._set_status(exp_id, "RUNNING")
        try:
            spec = self._spec_from_row(exp)
            from .builtin import get_research_strategy

            research = get_research_strategy(spec.strategy_id) if spec.strategy_id else None
            engine = self.engine(spec.start, [research] if research else None)
            if research:
                # 参数真正参与计算（只对本次实验生效，不改生产）；
                # validation/rolling_n 等是实验选项，不能传给策略参数校验
                from .experiments import RESERVED_PARAMS

                engine.strategy_params[research.strategy_id] = {
                    k: v for k, v in spec.params.items() if k not in RESERVED_PARAMS}
            runner = ExperimentRunner(self.store, engine, self.settings,
                                      spec.start, spec.end, spec.initial_cash)
            if spec.experiment_type == "single":
                result = runner.run_single(spec.strategy_id)
            elif spec.experiment_type == "incremental":
                result = runner.run_incremental(spec.baseline_strategies, spec.strategy_id)
            elif spec.experiment_type == "ablation":
                result = runner.run_ablation(spec.baseline_strategies, spec.strategy_id)
            elif spec.experiment_type == "weight":
                result = runner.run_weight(spec.baseline_strategies, spec.weights)
            else:
                from .parameter_search import run_parameter_search
                result = run_parameter_search(runner, spec)
            # 阶段5：IS/OOS + 滚动窗口 + 费用压力（参数实验已在每个组合内做 IS/OOS）
            if (spec.experiment_type in ("single", "incremental", "ablation", "weight")
                    and spec.params.get("validation", True)):
                from . import validation as _val

                if spec.experiment_type == "single":
                    v_strats, v_weights = [spec.strategy_id], None
                elif spec.experiment_type == "weight":
                    v_strats, v_weights = spec.baseline_strategies, spec.weights
                else:
                    v_strats = result.get("experiment_strategies") or spec.baseline_strategies
                    v_weights = None
                try:
                    result["validation"] = _val.run_validation(
                        runner, v_strats, v_weights,
                        rolling_n=int(spec.params.get("rolling_n", 3)))
                except Exception as exc:  # noqa: BLE001
                    result["validation"] = {"error": str(exc)}
            self._persist(exp_id, spec, result)
            from .report import write_report
            path = write_report(self.store, exp_id, spec, result)
            self._set_status(exp_id, "COMPLETED")
            return {"experiment_id": exp_id, "status": "COMPLETED", "report": path,
                    "result": self._jsonable(result)}
        except Exception as exc:  # noqa: BLE001
            self._set_status(exp_id, "FAILED", f"{exc}\n{traceback.format_exc()[-1500:]}")
            return {"experiment_id": exp_id, "status": "FAILED", "error": str(exc)}

    def _spec_from_row(self, row: dict) -> ExperimentSpec:
        base = json.loads(row.get("baseline_config_json") or "{}")
        expcfg = json.loads(row.get("experiment_config_json") or "{}")
        return ExperimentSpec(
            experiment_name=row.get("experiment_name") or row["experiment_id"],
            experiment_type=row["experiment_type"],
            start=row["start_date"], end=row["end_date"],
            strategy_id=row.get("strategy_id"), strategy_version=row.get("strategy_version"),
            params=json.loads(row.get("params_json") or "{}"),
            baseline_strategies=base.get("strategies") or [],
            experiment_strategies=expcfg.get("strategies") or [],
            weights=expcfg.get("weights") or {},
            initial_cash=row.get("initial_cash"),
            portfolio_mode=row.get("portfolio_mode") or "signal_enhance",
        )

    # ── 落库 ──
    def _persist(self, exp_id: str, spec: ExperimentSpec, result: dict) -> None:
        with self.store._conn() as conn:
            conn.execute("DELETE FROM strategy_experiment_metrics WHERE experiment_id=?", (exp_id,))
            rows = []
            if result.get("type") == "single":
                for k, v in (result.get("portfolio") or {}).items():
                    if isinstance(v, (int, float)):
                        rows.append((exp_id, "strategy", k, float(v)))
                for k, v in (result.get("standalone") or {}).items():
                    if isinstance(v, (int, float)):
                        rows.append((exp_id, "standalone", k, float(v)))
            else:
                for k, v in (result.get("baseline_summary") or {}).items():
                    if isinstance(v, (int, float)):
                        rows.append((exp_id, "baseline", k, float(v)))
                for k, v in (result.get("experiment_summary") or {}).items():
                    if isinstance(v, (int, float)):
                        rows.append((exp_id, "experiment", k, float(v)))
                for k, v in (result.get("comparison", {}).get("metrics") or {}).items():
                    if isinstance(v.get("delta"), (int, float)):
                        rows.append((exp_id, "delta", k, float(v["delta"])))
            val = result.get("validation") or {}
            for name in ("is", "oos", "cost_stress"):
                for k, v in (val.get(name) or {}).items():
                    if isinstance(v, (int, float)):
                        rows.append((exp_id, name, k, float(v)))
            for i, rs in enumerate(val.get("rolling") or [], 1):
                for k, v in (rs or {}).items():
                    if isinstance(v, (int, float)):
                        rows.append((exp_id, f"rolling_{i}", k, float(v)))
            conn.executemany(
                "INSERT INTO strategy_experiment_metrics (experiment_id, portfolio_name, "
                "metric_name, metric_value) VALUES (?,?,?,?)", rows)

            sid = result.get("added") or result.get("removed") or spec.strategy_id
            conn.execute("DELETE FROM strategy_contribution WHERE experiment_id=?", (exp_id,))
            conn.execute(
                "INSERT INTO strategy_contribution (experiment_id, strategy_id, "
                "standalone_metrics_json, incremental_metrics_json, selection_value_json, "
                "overlap_metrics_json, contribution_summary) VALUES (?,?,?,?,?,?,?)",
                (exp_id, sid,
                 json.dumps(result.get("standalone") or {}, ensure_ascii=False),
                 json.dumps(result.get("comparison") or {}, ensure_ascii=False),
                 json.dumps(result.get("selection_value") or {}, ensure_ascii=False),
                 json.dumps(result.get("overlap") or {}, ensure_ascii=False),
                 _summarize_contribution(result)))
            conn.commit()

    def metrics(self, exp_id: str) -> list[dict]:
        with self.store._conn() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT portfolio_name, metric_name, metric_value, period "
                "FROM strategy_experiment_metrics WHERE experiment_id=? ORDER BY portfolio_name, "
                "metric_name", (exp_id,))]

    def contribution(self, exp_id: str) -> dict | None:
        with self.store._conn() as conn:
            r = conn.execute("SELECT * FROM strategy_contribution WHERE experiment_id=?",
                             (exp_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        for k in ("standalone_metrics_json", "incremental_metrics_json",
                  "selection_value_json", "overlap_metrics_json"):
            try:
                d[k.replace("_json", "")] = json.loads(d.pop(k) or "{}")
            except ValueError:
                d[k.replace("_json", "")] = {}
        return d

    @staticmethod
    def _jsonable(result: dict) -> dict:
        out = {}
        for k, v in result.items():
            if isinstance(v, pd.DataFrame):
                continue
            if isinstance(v, dict):
                out[k] = {kk: vv for kk, vv in v.items() if not isinstance(vv, pd.DataFrame)}
            else:
                out[k] = v
        return out


def _summarize_contribution(result: dict) -> str:
    t = result.get("type")
    if t == "single":
        s = result.get("standalone") or {}
        return (f"单策略：T+5 IC={s.get('ic_5d')} RankIC={s.get('rank_ic_5d')} "
                f"命中均值={s.get('hit_mean_ret_5d')}%")
    cmp_ = result.get("comparison") or {}
    sv = result.get("selection_value") or {}
    return (f"{t}：收益差 {cmp_.get('incremental_return_pp')}pp，"
            f"回撤改善 {cmp_.get('drawdown_improvement_pp')}pp，"
            f"夏普差 {cmp_.get('incremental_sharpe')}，"
            f"替换 alpha {sv.get('replacement_alpha')}pp")
