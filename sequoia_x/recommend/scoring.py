"""打分与选股：多策略共振 + 量价加减分 + 行业分散。

输入是 ``signals.Snapshot.frame``（index=symbol，含 hit_* 列与量价特征），
输出是排序后的入选清单。纯函数，不碰数据库，便于单测与回测复用。
"""

from __future__ import annotations

import pandas as pd

# 策略权重：定增不是价格信号，只在实盘作为催化剂标签，不参与打分
# 权重从信号注册表动态读取；这里保留作为 fallback（兼容旧列名映射）
_LEGACY_WEIGHT_MAP = {
    "high_tight_flag": "htf",
    "limit_up_shakeout": "shakeout",
    "uptrend_limit_down": "uptrend_ld",
    "breakout_60": "breakout_60",
}

def parse_weights(raw: str | None) -> dict[str, float]:
    """解析权重覆盖 JSON；非法输入返回空（不改变默认口径）。"""
    if not raw:
        return {}
    try:
        import json

        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        return {str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))}
    except (ValueError, TypeError):
        return {}


def _get_strategy_weights(disabled: set[str] | None = None,
                          override: dict[str, float] | None = None) -> dict[str, float]:
    """从信号注册表获取权重，兼容旧列名；override 优先。"""
    from sequoia_x.recommend.signal_base import get_signal_weights
    weights = get_signal_weights(disabled)
    # 覆盖项允许新增键（研究策略不在 SIGNAL_REGISTRY）；只对存在 hit_ 列的名字生效
    for k, v in (override or {}).items():
        weights[k] = float(v)
    # 补充旧列名映射（features 表可能用旧名）
    for old, new in _LEGACY_WEIGHT_MAP.items():
        if new in weights and old not in weights:
            weights[old] = weights[new]
    return weights

DEFAULT_MIN_SCORE = 1.0
DEFAULT_TOP = 8
DEFAULT_MAX_PER_INDUSTRY = 2


def parse_strategies(raw: str | None) -> set[str]:
    """把逗号分隔的禁用列表解析成集合。"""
    if not raw:
        return set()
    return {x.strip() for x in str(raw).replace("，", ",").split(",") if x.strip()}


def score_frame(frame: pd.DataFrame, disabled: set[str] | None = None,
                weights_override: dict[str, float] | None = None) -> pd.DataFrame:
    """给快照加 ``score`` / ``strategies`` / ``hits`` 三列。

    Args:
        disabled: 本轮禁用的策略名集合（其命中不计分、也不出现在 strategies 里）。
    """
    if frame.empty:
        return frame.assign(score=pd.Series(dtype="float64"), strategies=[], hits=0)

    out = frame.copy()
    off = disabled or set()
    weights = _get_strategy_weights(off, weights_override)
    hit_cols = {f"hit_{k}": v for k, v in weights.items() if f"hit_{k}" in out.columns}

    base = pd.Series(0.0, index=out.index)
    for col, weight in hit_cols.items():
        base = base + out[col].fillna(False).astype(float) * weight
    out["score"] = base

    # ── 加分项 ──
    dist = out.get("dist_high60", pd.Series(float("nan"), index=out.index))
    out.loc[dist > -0.03, "score"] += 0.3            # 贴近 60 日高点
    out.loc[(dist > -0.10) & (dist <= -0.03), "score"] += 0.1

    vr = out.get("volume", 1.0) / out.get("vol_ma20", 1.0)
    out.loc[(vr > 1.5) & (vr < 4.0), "score"] += 0.2  # 温和放量

    out.loc[out.get("turnover", 0) >= 2e8, "score"] += 0.2   # 成交额 ≥ 2 亿

    pct20 = out.get("pct20", pd.Series(0.0, index=out.index))
    out.loc[pct20 > 0, "score"] += 0.1

    # ── 减分项 ──
    out.loc[pct20 > 0.40, "score"] -= 0.3            # 20 日已涨 40%，追高风险
    amp = (out.get("hi10", 1.0) - out.get("lo10", 1.0)) / out.get("close", 1.0).replace(0, 1.0)
    out.loc[amp > 0.15, "score"] -= 0.2              # 近期振幅过大
    out.loc[out.get("close", 1.0) < 2.0, "score"] -= 0.5     # 低价股

    if not hit_cols:
        # 没有可用权重列（例如单策略实验把所有注册信号都禁用了）→ 零分，
        # 由后续入选门槛自然过滤；不抛异常，避免打断实验。
        out["strategies"] = [[] for _ in range(len(out))]
        out["hits"] = 0
        return out
    out["strategies"] = out.apply(
        lambda r: [c[4:] for c in hit_cols if bool(r.get(c, False))], axis=1
    )
    out["hits"] = out.apply(lambda r: len(r["strategies"]), axis=1)
    return out


def select(
    scored: pd.DataFrame,
    min_score: float = DEFAULT_MIN_SCORE,
    top: int = DEFAULT_TOP,
    max_per_industry: int = DEFAULT_MAX_PER_INDUSTRY,
) -> pd.DataFrame:
    """按分数取前 N，并限制单行业数量。"""
    if scored.empty:
        return scored
    cand = scored[scored["score"] >= min_score].sort_values("score", ascending=False)
    if cand.empty:
        return cand

    picked: list[str] = []
    industry_count: dict[str, int] = {}
    for symbol, row in cand.iterrows():
        ind = row.get("industry") or "未知"
        if industry_count.get(ind, 0) >= max_per_industry:
            continue
        picked.append(symbol)
        industry_count[ind] = industry_count.get(ind, 0) + 1
        if len(picked) >= top:
            break
    return cand.loc[picked]


def attach_meta(scored: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """把名称 / 行业 / 是否 ST 挂上来（缺失填空）。"""
    if scored.empty:
        return scored
    out = scored.copy()
    for col, default in (("name", ""), ("industry", "未知"), ("is_st", 0)):
        if col in meta.columns:
            out[col] = meta[col].reindex(out.index).fillna(default)
        else:
            out[col] = default
    return out
