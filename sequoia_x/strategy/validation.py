"""样本外验证（任务书 §10）：时间切分、滚动窗口、费用压力。"""

from __future__ import annotations

from datetime import date, timedelta


def time_split(store, start: str, end: str, ratio: float = 0.6) -> tuple[tuple[str, str], tuple[str, str]]:
    """时间顺序切分：IS 在前、OOS 在后，不重叠。"""
    days = store.trading_days(start, end)
    if len(days) < 4:
        raise ValueError("区间太短，无法切分")
    cut = max(1, int(len(days) * ratio))
    is_end = days[cut - 1]
    oos_start = days[cut]
    return (start, is_end), (oos_start, end)


def rolling_windows(store, start: str, end: str, n: int = 3) -> list[tuple[str, str]]:
    """等分滚动窗口（每个窗口独立回测，用于稳定性）。"""
    days = store.trading_days(start, end)
    if len(days) < n * 2:
        raise ValueError("区间太短，无法滚动")
    size = len(days) // n
    out = []
    for i in range(n):
        s = days[i * size]
        e = days[(i + 1) * size - 1] if i < n - 1 else days[-1]
        out.append((s, e))
    return out


def _run(runner, strategies, weights, start, end, settings=None):
    cls = type(runner)
    r = cls(runner.store, runner.engine, settings or runner.settings, start, end,
            runner.initial_cash)
    return r.run_portfolio(strategies, weights)["summary"]


def run_validation(runner, strategies: list[str], weights: dict | None = None,
                   rolling_n: int = 3) -> dict:
    """IS/OOS + 滚动窗口 + 费用压力（滑点/佣金 ×2）。"""
    is_r, oos_r = time_split(runner.store, runner.start, runner.end)
    out = {
        "is": _run(runner, strategies, weights, *is_r),
        "oos": _run(runner, strategies, weights, *oos_r),
        "rolling": [_run(runner, strategies, weights, s, e)
                    for s, e in rolling_windows(runner.store, runner.start, runner.end, rolling_n)],
    }
    stressed = runner.settings.model_copy(update={
        "slippage": runner.settings.slippage * 2,
        "commission": runner.settings.commission * 2,
    })
    out["cost_stress"] = _run(runner, strategies, weights, is_r[0], runner.end, settings=stressed)
    out["cost_stress"]["stress_model"] = {
        "slippage_x": 2, "commission_x": 2, "stamp_tax": "unchanged"}
    return out
