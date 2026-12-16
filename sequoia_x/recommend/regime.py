"""市场状态闸门：用沪深300 的均线位置 + 全市场宽度决定当日总仓位上限。

A 股最大的 alpha 是"该空仓时空仓"：同样的选股规则，在指数跌破 MA20 时
降低暴露，比继续满仓的期望收益差异远大于选股本身的优化空间。
"""

from __future__ import annotations

import pandas as pd

# (条件, 总仓位上限, 标签)
REGIMES = (
    ("bull", 0.80, "指数在 MA20 上方且多头排列"),
    ("weak_bull", 0.50, "指数在 MA20 上方但 MA20<MA60"),
    ("bear", 0.30, "指数在 MA20 下方"),
    ("deep_bear", 0.00, "指数跌破 MA60 且空头排列"),
)


def classify(close: float, ma20: float, ma60: float) -> tuple[str, float, str]:
    """按指数位置给出 (regime, 仓位上限, 说明)。"""
    if pd.isna(close) or pd.isna(ma20) or pd.isna(ma60):
        return ("weak_bull", 0.50, "指数数据不足，取中性仓位")
    if close > ma20 > ma60:
        return REGIMES[0]
    if close > ma20:
        return REGIMES[1]
    if close < ma60 and ma20 < ma60:
        return REGIMES[3]
    return REGIMES[2]


def breadth(frame: pd.DataFrame) -> dict[str, float]:
    """从当日快照算市场宽度：涨跌家数、涨停/跌停、60 日新高。"""
    if frame.empty:
        return {"up": 0, "down": 0, "up_ratio": 0.0, "limit_up": 0, "limit_down": 0, "new_high_60": 0}
    pct1d = frame.get("pct1d")
    up = int((pct1d > 0).sum()) if pct1d is not None else 0
    down = int((pct1d < 0).sum()) if pct1d is not None else 0
    total = int(pct1d.notna().sum()) if pct1d is not None else 0
    limit = frame.get("limit_pct", pd.Series(0.10, index=frame.index)).fillna(0.10)
    tol = 0.002
    lu = int(((pct1d.fillna(0) >= limit - tol)).sum()) if pct1d is not None else 0
    ld = int(((pct1d.fillna(0) <= -(limit - tol))).sum()) if pct1d is not None else 0
    dist = frame.get("dist_high60")
    new_high = int((dist.fillna(-1) > -0.001).sum()) if dist is not None else 0
    return {
        "up": up,
        "down": down,
        "up_ratio": round(up / total, 3) if total else 0.0,
        "limit_up": lu,
        "limit_down": ld,
        "new_high_60": new_high,
    }


def market_state(index_df: pd.DataFrame, frame: pd.DataFrame, as_of: str,
                 gate_mode: str = "block", warn_exposure: float = 0.8) -> dict:
    """当日市场状态：指数位置 + 宽度 + 仓位上限。

    ``gate_mode``：
    - ``block``（历史默认）：闸门直接限制总仓位，deep_bear 时 0% = 强制空仓；
    - ``warn`` ：闸门只提示不拦截——仓位低于 ``warn_exposure``（默认 80%，即 bull 的常规上限）
      时抬到该值，风险敞口交给 sizing 的风险预算自行决定；高于它的档位不受影响。

    ``max_exposure_pct`` 始终保留闸门的**建议**仓位，供展示与审计；
    真正参与下单的是 ``effective_max_exposure_pct``。
    """
    df = index_df[index_df["date"] <= as_of]
    close = ma20 = ma60 = float("nan")
    if len(df) >= 60:
        c = df["close"].astype(float)
        close = float(c.iloc[-1])
        ma20 = float(c.rolling(20).mean().iloc[-1])
        ma60 = float(c.rolling(60).mean().iloc[-1])
    elif len(df) > 0:
        close = float(df["close"].astype(float).iloc[-1])

    regime, max_exposure, note = classify(close, ma20, ma60)
    b = breadth(frame)

    # 宽度修正：普跌时进一步降档；普涨时最多放宽 10 个百分点
    if b["up_ratio"] and b["up_ratio"] < 0.35 and max_exposure > 0:
        max_exposure = round(max_exposure * 0.5, 2)
        note += "；市场宽度偏弱，仓位减半"
    elif max_exposure > 0 and b["up_ratio"] > 0.65 and max_exposure < 0.8:
        max_exposure = round(min(max_exposure + 0.1, 0.8), 2)
        note += "；市场宽度偏强，小幅放宽"

    # 闸门模式：warn 时只提示不拦截
    effective = max_exposure
    gate_note = ""
    if gate_mode == "warn" and max_exposure < warn_exposure:
        effective = float(warn_exposure)
        gate_note = (f"闸门只提示不拦截：{regime} 建议仓位 {max_exposure * 100:.0f}%，"
                     f"本次按 {effective * 100:.0f}% 上限执行，敞口由风险预算决定")

    return {
        "regime": regime,
        "note": note,
        "csi300_close": round(close, 2) if close == close else None,
        "ma20": round(ma20, 2) if ma20 == ma20 else None,
        "ma60": round(ma60, 2) if ma60 == ma60 else None,
        "breadth": b,
        "max_exposure_pct": round(max_exposure * 100, 1),
        "effective_max_exposure_pct": round(effective * 100, 1),
        "gate_mode": gate_mode,
        "gate_note": gate_note,
    }
