"""每日策略编排：快照 → 硬过滤 → 打分 → 选股 → 市场闸门 → 订单。

``generate_plan`` 是回测与实盘共用的唯一入口（回测逐日调用它），
这样"回测赚钱、实盘不赚"不会来自两份不同的逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from . import regime, scoring, sizing

# 硬过滤
MIN_AMOUNT = 5e7          # 成交额 < 5000 万不参与（流动性）
NEW_STOCK_DAYS = 90       # 上市不足 90 天视为次新


def _meta_series(meta: pd.DataFrame, col: str, index: pd.Index, default=None) -> pd.Series:
    if meta is not None and col in meta.columns:
        return meta[col].reindex(index)
    return pd.Series(default, index=index)


def filter_frame(
    frame: pd.DataFrame,
    meta: pd.DataFrame,
    as_of: str,
    min_amount: float = MIN_AMOUNT,
    new_stock_days: int = NEW_STOCK_DAYS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """硬过滤：ST / 次新 / 流动性 / 一字板。返回 (过滤后, 各步骤剔除数)。"""
    if frame.empty:
        return frame, {}
    stats: dict[str, int] = {"before": len(frame)}
    keep = pd.Series(True, index=frame.index)

    is_st = _meta_series(meta, "is_st", frame.index, default=0).fillna(0).astype(int)
    keep &= is_st == 0
    stats["st"] = int((~keep).sum())

    ipo = pd.to_datetime(_meta_series(meta, "ipo_date", frame.index), errors="coerce")
    cutoff = pd.Timestamp(as_of) - pd.Timedelta(days=new_stock_days)
    fresh = ipo.notna() & (ipo > cutoff)
    keep &= ~fresh
    stats["new_stock"] = int(fresh.sum())

    low_liq = frame["turnover"].fillna(0) < min_amount
    keep &= ~low_liq
    stats["low_liquidity"] = int(low_liq.sum())

    if {"open", "high", "low"}.issubset(frame.columns):
        pct1d = frame.get("pct1d", pd.Series(0.0, index=frame.index)).fillna(0.0)
        one_word = (
            (frame["open"] == frame["high"])
            & (frame["high"] == frame["low"])
            & (pct1d > 0)
        ).fillna(False)
        keep &= ~one_word
        stats["one_word"] = int(one_word.sum())

    out = frame[keep]
    stats["after"] = len(out)
    return out, stats


# 候选池送入 LLM 的字段（§4.4）：精简、带含义，不送原始宽表
CANDIDATE_FIELDS = (
    "symbol", "name", "industry", "score", "strategies",
    "rps", "pct1d", "pct5", "pct20", "ma5", "ma20", "ma60",
    "dist_high60", "atr14_pct", "vol_ratio", "turnover_amt", "close",
)
# 需要成组判断的行业集中度上限（与 scoring.select 保持一致）
MAX_PER_INDUSTRY = 2


@dataclass
class CandidatePool:
    """统一候选池：规则策略与 LLM 增强策略共用的唯一入口。"""

    as_of: str
    candidates: pd.DataFrame        # 已硬过滤、已评分、按 score 降序
    market_state: dict
    filters: dict                   # 过滤审计：每步剔除数
    slots: int                      # 剩余可开仓槽位
    config_version: str
    universe: int                   # 过滤前股票数
    truncated: int = 0              # 因候选池上限被截断的数量

    def to_payload(self, limit: int | None = None) -> list[dict]:
        """转成给 LLM 的精简字典列表。

        注意：SignalEngine 的快照里是 atr14 / volume / turnover / vol_ma20，
        没有特征表才有的 atr14_pct / vol_ratio / turnover_amt。这里按同样的
        公式现算，保证 LLM 看到的字段与特征表口径一致（否则会全变成 None）。
        """
        df = self.candidates if limit is None else self.candidates.head(limit)
        df = df.copy()
        if "atr14_pct" not in df.columns and {"atr14", "close"}.issubset(df.columns):
            df["atr14_pct"] = (df["atr14"] / df["close"].replace(0, float("nan"))).astype(float)
        if "vol_ratio" not in df.columns and {"volume", "vol_ma20"}.issubset(df.columns):
            df["vol_ratio"] = (df["volume"] / df["vol_ma20"].replace(0, float("nan"))).astype(float)
        if "turnover_amt" not in df.columns and "turnover" in df.columns:
            df["turnover_amt"] = df["turnover"].astype(float)
        cols = [c for c in CANDIDATE_FIELDS if c in df.columns]
        out = []
        for sym, r in df[cols].iterrows():
            d = {"symbol": str(sym)}
            for c in cols:
                if c == "symbol":
                    continue
                v = r[c]
                if isinstance(v, float):
                    d[c] = round(v, 4)
                elif hasattr(v, "__iter__") and not isinstance(v, str):
                    d[c] = list(v)
                else:
                    d[c] = v
            d["data_quality_flags"] = []
            out.append(d)
        return out

    def symbols(self) -> set[str]:
        return set(self.candidates.index.astype(str))


def build_candidate_pool(
    store,
    engine,
    as_of: str,
    settings,
    positions: list[dict] | None = None,
    recent_exits: dict[str, int] | None = None,
    limit: int | None = None,
) -> CandidatePool:
    """生成经过硬过滤和排序的统一候选池（§4）。

    这是规则策略和 LLM 增强策略的**同一个**入口：
    LLM 只能在这个池子里做 keep/watch/reject，不能引入池外股票。
    回测的 generate_plan 也走这里，保证三条路径的过滤口径一致。

    Args:
        limit: 候选池上限。``None`` → 用 ``settings.llm_candidate_limit``；``0`` → 不截断
               （规则路径用完整合格集合）；正整数 → 截断到该数量（LLM 路径用）。
    """
    snap = engine.snapshot(as_of)
    meta = snap.meta if snap.meta is not None else store.meta()
    frame, fstats = filter_frame(snap.frame, meta, as_of)

    disabled = scoring.parse_strategies(getattr(settings, "disabled_strategies", ""))
    weights = scoring.parse_weights(getattr(settings, "strategy_weights", ""))
    scored = scoring.attach_meta(
        scoring.score_frame(frame, disabled=disabled, weights_override=weights), meta)

    # 冷却期：刚清仓的标的 N 个交易日内不再买回
    cooldown = int(getattr(settings, "reentry_cooldown_days", 0) or 0)
    if cooldown > 0 and recent_exits:
        blocked = {s for s, days in recent_exits.items() if days < cooldown}
        if blocked:
            scored = scored[~scored.index.isin(blocked)]
            fstats["cooldown"] = len(blocked)

    # 只保留过了最低分的股票，按 score 降序
    min_score = float(getattr(settings, "entry_min_score", 1.0) or 1.0)
    qualified = scored[scored["score"] >= min_score].sort_values("score", ascending=False)
    fstats["below_min_score"] = int(len(scored) - len(qualified))

    # limit: None → 用配置默认值；0 → 不截断（规则路径要用完整的合格集合）；>0 → 截断
    if limit is None:
        limit = int(getattr(settings, "llm_candidate_limit", 25) or 25)
    cap = len(qualified) if limit <= 0 else min(int(limit), len(qualified))
    truncated = max(0, len(qualified) - cap)
    candidates = qualified.head(cap)

    idx_start = (date.fromisoformat(as_of) - timedelta(days=400)).isoformat()
    index_df = store.load_index(start=idx_start)
    market = regime.market_state(
        index_df, frame, as_of,
        gate_mode=str(getattr(settings, "market_gate_mode", "block") or "block"),
        warn_exposure=float(getattr(settings, "market_gate_warn_exposure_pct", 80.0)) / 100.0,
    )

    return CandidatePool(
        as_of=as_of,
        candidates=candidates,
        market_state=market,
        filters=fstats,
        slots=max(0, int(settings.max_positions) - len(positions or [])),
        config_version=str(getattr(settings, "config_version", "unversioned")),
        universe=int(len(frame)),
        truncated=truncated,
    )


def generate_plan(
    store,
    engine,
    as_of: str,
    settings,
    positions: list[dict] | None = None,
    available_exposure: float | None = None,
    exposure_cap: float | None = None,
    recent_exits: dict[str, int] | None = None,
    max_new: int | None = None,
) -> dict:
    """生成 ``as_of`` 收盘后、供下一交易日执行的策略。

    Args:
        positions: 已持仓（回测里由模拟器传入），用于计算剩余可用仓位。
        available_exposure: 直接指定可用仓位比例（覆盖默认计算）。
    """
    # 规则策略与 LLM 增强策略共用同一个候选池（同一套硬过滤 / 评分 / 市场状态）
    # limit=None → 不截断，让规则路径看到完整的合格集合
    pool = build_candidate_pool(
        store, engine, as_of, settings,
        positions=positions, recent_exits=recent_exits, limit=0,  # 0 = 不截断
    )
    fstats, market, slots = pool.filters, pool.market_state, pool.slots
    frame = pool.candidates
    # 剩余仓位槽位：已有持仓 + 新开仓不得超过 max_positions（否则会超配）
    picks = scoring.select(
        frame,
        min_score=float(getattr(settings, "entry_min_score", 1.0) or 1.0),
        top=slots,
        max_per_industry=MAX_PER_INDUSTRY,
    )

    # 下单用 effective（warn 模式 = 不拦截）；max_exposure_pct 保留为闸门建议值
    max_exp = float(market.get("effective_max_exposure_pct",
                               market["max_exposure_pct"])) / 100.0
    if exposure_cap is not None:
        # 对照实验：忽略市场闸门，用固定仓位上限
        max_exp = max(0.0, min(1.0, exposure_cap))
        market["note"] += "；本次运行忽略闸门（对照实验）"
        market["max_exposure_pct"] = round(max_exp * 100, 1)
        market["effective_max_exposure_pct"] = round(max_exp * 100, 1)
    if available_exposure is None:
        used = sum(float(p.get("weight", 0.0)) for p in (positions or []))
        available_exposure = max(0.0, max_exp - used)

    cost_pct = (
        2 * settings.commission + settings.stamp_tax + 2 * settings.slippage
    )
    orders = sizing.build_orders(
        picks,
        risk_per_trade=settings.risk_per_trade,
        max_single=settings.max_single_weight,
        max_exposure=available_exposure,
        min_profit_ratio=float(getattr(settings, "min_profit_cost_ratio", 0.0) or 0.0),
        cost_pct=cost_pct,
    )
    cap = max_new if max_new is not None else int(getattr(settings, "max_new_per_day", 0) or 0)
    if slots and len(orders) > slots:
        orders = orders[:slots]
    if cap and len(orders) > cap:
        orders = orders[:cap]

    picked = {o.symbol for o in orders}
    watch = [
        {
            "symbol": s,
            "name": str(r.get("name") or ""),
            "score": round(float(r.get("score", 0.0)), 2),
            "why_not": "行业已达上限或分数不足" if s not in picked else "",
        }
        for s, r in pool.candidates.head(20).iterrows()
        if s not in picked
    ][:6]

    trade_date = store.next_trading_day(as_of)
    return {
        "as_of": as_of,
        "trade_date": trade_date,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "market": market,
        "filters": fstats,
        "universe": pool.universe,
        "orders": [o.to_dict() for o in orders],
        "positions": positions or [],
        "cash_target_pct": round(max(0.0, 1.0 - sum(o.weight for o in orders)) * 100, 1),
        "watchlist": watch,
        "config_version": pool.config_version,
    }


def generate_llm_enhanced_plan(
    pool: CandidatePool,
    ranking,                       # LLMRanking（llm_ranker）
    store,
    settings,
    positions: list[dict] | None = None,
    available_exposure: float | None = None,
) -> dict:
    """用 LLM 的 keep/watch/reject 结果 + Python 风控生成最终计划（§6）。

    风控不变量：
    - 只从 **原始 CandidatePool** 取股票，不信任 LLM 回传的对象；
    - keep 的股票必须仍在池内（校验层已保证，这里再断言一次）；
    - 买入区间 / 止损 / 目标 / 仓位全部由 ``sizing.build_orders`` 重新计算；
    - 行业集中度、槽位、总仓位上限全部由 Python 施加，LLM 无权放宽。
    """
    if ranking is None or not ranking.kept:
        return {
            "as_of": pool.as_of, "trade_date": store.next_trading_day(pool.as_of),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "market": pool.market_state, "filters": pool.filters,
            "universe": pool.universe, "orders": [], "positions": positions or [],
            "cash_target_pct": 100.0, "watchlist": [],
            "llm": {"kept": 0, "note": "LLM 未保留任何候选股", "model_used": getattr(ranking, "model_used", "")},
            "config_version": pool.config_version,
        }

    pool_syms = pool.symbols()
    kept = [s for s in ranking.kept if s in pool_syms]

    # 从候选池里取这些股票的行（保留原始评分与量价特征）
    picks = pool.candidates.loc[[s for s in kept if s in pool.candidates.index]]
    # 行业集中度：与规则路径一致
    picks = _apply_industry_cap(picks, MAX_PER_INDUSTRY, slots=pool.slots)
    if pool.slots and len(picks) > pool.slots:
        picks = picks.iloc[:pool.slots]

    market = dict(pool.market_state)
    max_exp = float(market.get("effective_max_exposure_pct",
                               market.get("max_exposure_pct", 80))) / 100.0
    if available_exposure is None:
        used = sum(float(p.get("weight", 0.0)) for p in (positions or []))
        available_exposure = max(0.0, max_exp - used)

    cost_pct = 2 * settings.commission + settings.stamp_tax + 2 * settings.slippage
    orders = sizing.build_orders(
        picks,
        risk_per_trade=settings.risk_per_trade,
        max_single=settings.max_single_weight,
        max_exposure=available_exposure,
        min_profit_ratio=float(getattr(settings, "min_profit_cost_ratio", 0.0) or 0.0),
        cost_pct=cost_pct,
    )
    keep_limit = int(getattr(settings, "llm_keep_limit", 8) or 8)
    if len(orders) > keep_limit:
        orders = orders[:keep_limit]

    picked = {o.symbol for o in orders}
    watchlist = [
        {"symbol": s, "name": str(r.get("name") or ""),
         "score": round(float(r.get("score", 0.0)), 2),
         "why_not": "LLM 判定 watch/reject" if s not in picked else ""}
        for s, r in pool.candidates.iterrows() if s not in picked
    ][:8]

    return {
        "as_of": pool.as_of,
        "trade_date": store.next_trading_day(pool.as_of),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "market": market,
        "filters": pool.filters,
        "universe": pool.universe,
        "orders": [o.to_dict() for o in orders],
        "positions": positions or [],
        "cash_target_pct": round(max(0.0, 1.0 - sum(o.weight for o in orders)) * 100, 1),
        "watchlist": watchlist,
        "llm": {
            "kept": len(ranking.kept),
            "ordered": len(orders),
            "model_used": ranking.model_used,
            "tokens_used": ranking.tokens_used,
            "prompt_version": ranking.prompt_version,
            "market_view": ranking.market_view,
            "summary": ranking.summary,
            "warnings": ranking.warnings,
        },
        "config_version": pool.config_version,
    }


def _apply_industry_cap(df: pd.DataFrame, max_per_industry: int, slots: int) -> pd.DataFrame:
    """同行业最多保留 N 只（保持原顺序）。"""
    if df.empty or "industry" not in df.columns:
        return df
    seen: dict[str, int] = {}
    keep_idx = []
    for sym, row in df.iterrows():
        ind = str(row.get("industry") or "其他")
        if seen.get(ind, 0) >= max_per_industry:
            continue
        seen[ind] = seen.get(ind, 0) + 1
        keep_idx.append(sym)
    return df.loc[keep_idx]


def review_positions(
    store,
    engine,
    as_of: str,
    open_recs: list[dict],
    settings,
) -> list[dict]:
    """审查每只未平仓持仓，给出持有/减仓/清仓建议。

    对每只 open 状态的持仓：
    1. 重新计算当前信号命中（买入理由是否仍成立）
    2. 计算持仓盈亏、距止损/目标距离
    3. 输出结构化审查结果供 LLM 和规则引擎使用

    Returns:
        每只持仓的审查字典，含 action(hold/reduce/close) + reason
    """
    if not open_recs:
        return []

    snap = engine.snapshot(as_of)
    if snap.frame.empty:
        return []

    frame = snap.frame
    reviews = []

    for rec in open_recs:
        sym = rec["symbol"]
        if sym not in frame.index:
            reviews.append({
                "symbol": sym, "name": rec.get("name", ""),
                "action": "hold", "reason": "当日无行情数据（停牌？），维持持有",
                "current_score": None, "original_score": rec.get("score"),
                "pnl_pct": None, "dist_stop_pct": None, "dist_target_pct": None,
                "signals_still_hit": [], "signals_lost": [],
                "days_held": None,
            })
            continue

        row = frame.loc[sym]
        current_close = float(row.get("close", 0))
        ref_close = float(rec.get("ref_close", 0))
        stop = float(rec.get("stop", 0))
        target1 = float(rec.get("target1", 0))
        original_strategies = set(str(rec.get("strategies", "")).split(",")) if rec.get("strategies") else set()

        # 持仓盈亏
        pnl_pct = round((current_close / ref_close - 1) * 100, 2) if ref_close > 0 else None

        # 距止损/目标的距离（%）
        dist_stop_pct = round((current_close / stop - 1) * 100, 2) if stop > 0 else None
        dist_target_pct = round((target1 / current_close - 1) * 100, 2) if current_close > 0 and target1 > 0 else None

        # 当前信号命中情况
        hit_cols = [c for c in frame.columns if c.startswith("hit_")]
        current_hits = {c[4:] for c in hit_cols if bool(row.get(c, False))}
        signals_still_hit = sorted(original_strategies & current_hits)
        signals_lost = sorted(original_strategies - current_hits)

        # 当前分数
        current_score = float(row.get("score", 0)) if "score" in row.index else None

        # 持有天数（从 trade_date 到 as_of）
        days_held = None
        try:
            from datetime import date as _date
            td = _date.fromisoformat(rec.get("trade_date", ""))
            ao = _date.fromisoformat(as_of)
            # 简单日历日差（交易日更准确但需要查表，先用日历日近似）
            days_held = (ao - td).days
        except Exception:
            pass

        # ── 规则判定 action ──
        action = "hold"
        reasons = []

        # 1. 所有原始信号都丢失 → 建议清仓
        if original_strategies and not signals_still_hit:
            action = "close"
            reasons.append("买入理由全部失效（原信号: {}）".format(", ".join(original_strategies)))

        # 2. 亏损超过 5% 且信号部分丢失 → 建议减仓
        elif pnl_pct is not None and pnl_pct < -5 and signals_lost:
            action = "reduce"
            reasons.append("亏损 {:.1f}% + 信号减弱（丢失: {}）".format(pnl_pct, ", ".join(signals_lost)))

        # 3. 接近止损（<3%）→ 预警
        elif dist_stop_pct is not None and dist_stop_pct < 3:
            action = "hold"
            reasons.append("距止损仅 {:.1f}%，注意风控".format(dist_stop_pct))

        # 4. 盈利且信号仍在 → 继续持有
        elif pnl_pct is not None and pnl_pct > 0 and signals_still_hit:
            action = "hold"
            reasons.append("盈利 {:.1f}%，买入理由仍成立".format(pnl_pct))

        # 5. 默认
        else:
            if signals_lost:
                reasons.append("部分信号丢失（{}），但仍有支撑".format(", ".join(signals_lost)))
            else:
                reasons.append("信号状态正常")

        reviews.append({
            "symbol": sym,
            "name": rec.get("name", ""),
            "action": action,
            "reason": "；".join(reasons),
            "current_score": round(current_score, 2) if current_score is not None else None,
            "original_score": rec.get("score"),
            "pnl_pct": pnl_pct,
            "dist_stop_pct": dist_stop_pct,
            "dist_target_pct": dist_target_pct,
            "signals_still_hit": signals_still_hit,
            "signals_lost": signals_lost,
            "days_held": days_held,
            "weight": rec.get("weight"),
            "stop": stop,
            "target1": target1,
            "current_close": current_close,
        })

    return reviews
