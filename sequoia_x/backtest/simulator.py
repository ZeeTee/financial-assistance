"""逐日回测模拟器：执行昨日订单、管理持仓退出、收盘估值。

顺序严格单向：
    T 日收盘 → generate_plan(as_of=T) → T+1 开盘按成交模型尝试买入
    → 每个交易日检查止损/移动止损/2R 减半/到期 → 收盘估值

持仓状态（``Position``）是唯一事实来源，``bt_equity`` 逐日追加。

策略迭代（v2）在这里落地：
- **2R 减半**：触及 2R 时先卖一半，剩余仓位止损上移到成本；
- **移动止损**：剩余仓位的止损跟随"最高收盘 − k×入场 ATR"上移；
- **冷却期**：清仓后 N 个交易日内不再买回同一只；
- **开仓节奏**：每交易日最多买入 N 只（由 planner 截断）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from sequoia_x.recommend import planner

from . import fills

INF = float("inf")


@dataclass
class Position:
    symbol: str
    name: str
    industry: str
    entry_date: str
    entry_price: float
    qty: float
    entry_qty: float
    stop: float
    target1: float
    target2: float
    horizon_days: int
    atr: float
    strategies: list[str] = field(default_factory=list)
    weight_at_entry: float = 0.0
    entry_cost: float = 0.0
    entry_cost_left: float = 0.0
    bars_held: int = 0
    partial_done: bool = False
    trail: float = 0.0

    def effective_stop(self) -> float:
        return max(self.stop, self.trail)

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "industry": self.industry,
            "entry_date": self.entry_date,
            "entry_price": round(self.entry_price, 2),
            "qty": round(self.qty, 2),
            "stop": round(self.effective_stop(), 2),
            "target1": self.target1,
            "horizon_days": self.horizon_days,
            "strategies": self.strategies,
            "bars_held": self.bars_held,
            "partial_done": self.partial_done,
        }


class Simulator:
    def __init__(self, store, signals, settings, start: str, end: str,
                 initial_cash: float | None = None, exposure_cap: float | None = None) -> None:
        self.store = store
        self.sig = signals
        self.settings = settings
        self.start = start
        self.end = end
        self.initial_cash = float(initial_cash if initial_cash is not None else settings.initial_cash)
        self.exposure_cap = exposure_cap

        self.cash = self.initial_cash
        self.positions: dict[str, Position] = {}
        self.equity_rows: list[dict] = []
        self.trades: list[dict] = []
        self.plans: dict[str, dict] = {}
        self.last_exit_idx: dict[str, int] = {}

        self._cols: pd.Index = signals.bars["close"].columns
        # 估值口径：停牌当日没有收盘价 → 用最近一次有效收盘价前向填充
        self._close_ff = signals.bars["close"].ffill()
        self._names = signals.meta["name"].to_dict() if "name" in signals.meta else {}
        self._industries = (
            signals.meta["industry"].fillna("未知").to_dict()
            if "industry" in signals.meta else {}
        )
        self._limits = signals.limit.to_dict()

    # ── 行情访问 ──

    def _idx(self, day: str) -> int:
        return int(self.sig.dates.searchsorted(pd.Timestamp(day), side="right") - 1)

    def _bar(self, symbol: str, i: int, day: str) -> fills.Bar | None:
        if symbol not in self._cols:
            return None
        j = self._cols.get_loc(symbol)
        close = self.sig.bars["close"].iat[i, j]
        if pd.isna(close) or close <= 0:
            return None
        prev = self.sig.bars["close"].iat[i - 1, j] if i > 0 else close
        return fills.Bar(
            date=day,
            open=float(self.sig.bars["open"].iat[i, j]),
            high=float(self.sig.bars["high"].iat[i, j]),
            low=float(self.sig.bars["low"].iat[i, j]),
            close=float(close),
            volume=float(self.sig.bars["volume"].iat[i, j] or 0.0),
            prev_close=float(prev) if not pd.isna(prev) else float(close),
        )

    def _close(self, symbol: str, i: int) -> float:
        """估值用收盘价：优先当日，缺失则用最近一次有效收盘价。"""
        j = self._cols.get_loc(symbol)
        v = self._close_ff.iat[i, j]
        if pd.isna(v):
            pos = self.positions.get(symbol)
            return float(pos.entry_price) if pos else 0.0
        return float(v)

    def _last_bar(self, symbol: str, i: int, lookback: int = 30) -> tuple[str, float] | None:
        """从 i 往前找最近一根真实存在的 K 线（停牌股期末平仓用）。"""
        j = self._cols.get_loc(symbol)
        for k in range(i, max(-1, i - lookback), -1):
            v = self.sig.bars["close"].iat[k, j]
            if not pd.isna(v) and v > 0:
                return str(self.sig.dates[k].date()), float(v)
        return None

    # ── 主循环 ──

    def run(self, progress=None) -> dict:
        days = self.store.trading_days(self.start, self.end)
        if not days:
            raise RuntimeError(f"区间内没有交易日：{self.start} ~ {self.end}")

        csi = self.store.load_index(
            start=(pd.Timestamp(self.start) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        )
        csi_map = dict(zip(csi["date"], csi["close"].astype(float))) if not csi.empty else {}
        last_csi = None
        pending: list[dict] = []

        for n, day in enumerate(days):
            i = self._idx(day)
            if i < 0:
                continue

            # 1) 昨日订单在今日开盘成交
            for order in pending:
                sym = order["symbol"]
                if sym in self.positions:
                    continue
                bar = self._bar(sym, i, day)
                fill = fills.buy_fill(
                    order, bar, equity=self._equity(i), cash=self.cash,
                    limit_pct=self._limits.get(sym, 0.10),
                    name=self._names.get(sym),
                    commission=self.settings.commission, slippage=self.settings.slippage,
                    min_commission=self.settings.min_commission,
                )
                if not fill:
                    continue
                amount = fill.price * fill.qty
                if amount + fill.cost > self.cash:
                    continue
                self.cash -= amount + fill.cost
                stop = float(order["stop"])
                self.positions[sym] = Position(
                    symbol=sym, name=self._names.get(sym, ""),
                    industry=self._industries.get(sym, "未知"),
                    entry_date=day, entry_price=fill.price, qty=fill.qty,
                    entry_qty=fill.qty, stop=stop,
                    target1=float(order["target1"]), target2=float(order["target2"]),
                    horizon_days=int(order["horizon_days"]),
                    # 止损由 2×ATR 推导（夹 4%~8%），反推入场时的 ATR
                    atr=max((fill.price - stop) / 2.0, 1e-6),
                    strategies=list(order.get("strategies") or []),
                    weight_at_entry=float(order["weight"]),
                    entry_cost=fill.cost, entry_cost_left=fill.cost,
                )
            pending = []

            # 2) 持仓退出（T+1：买入当日不卖）
            for sym in list(self.positions):
                pos = self.positions[sym]
                if pos.entry_date >= day:
                    pos.bars_held += 1
                    continue
                bar = self._bar(sym, i, day)
                if bar is None:
                    pos.bars_held += 1
                    continue
                limit_pct = self._limits.get(sym, 0.10)

                # 2a) 止损 / 移动止损（优先，保守口径）
                eff = pos.effective_stop()
                stop_fill = fills.sell_fill(
                    {"symbol": sym, "stop": eff, "target1": INF, "qty": pos.qty},
                    bar, limit_pct=limit_pct, commission=self.settings.commission,
                    slippage=self.settings.slippage, stamp_tax=self.settings.stamp_tax,
                    min_commission=self.settings.min_commission,
                )
                if stop_fill:
                    reason = "trail" if eff > pos.stop + 1e-9 else stop_fill.reason
                    self._exit(pos, stop_fill.price, stop_fill.qty, stop_fill.date, reason, i)
                    continue

                # 2b) 2R 减半止盈
                frac = float(getattr(self.settings, "partial_exit_fraction", 0.0) or 0.0)
                if frac > 0 and not pos.partial_done and bar.high >= pos.target1:
                    qty = pos.entry_qty * frac
                    price = bar.open if bar.open >= pos.target1 else pos.target1
                    self._exit(pos, price, qty, day, "target1_half", i)
                    if sym in self.positions:
                        p = self.positions[sym]
                        p.partial_done = True
                        if bool(getattr(self.settings, "partial_breakeven", True)):
                            p.trail = max(p.trail, p.entry_price)   # 剩余仓位保本
                    if sym not in self.positions:
                        continue

                # 2c) 到期
                pos = self.positions.get(sym)
                if pos is not None and pos.bars_held >= pos.horizon_days:
                    self._exit(pos, bar.close, pos.qty, day, "horizon", i)
                    continue

                if sym in self.positions:
                    self.positions[sym].bars_held += 1

            # 3) 收盘估值
            equity = self._equity(i)
            pos_value = sum(p.qty * self._close(sym, i) for sym, p in self.positions.items())
            csi_close = csi_map.get(day, last_csi)
            last_csi = csi_close
            self.equity_rows.append({
                "date": day,
                "equity": round(equity, 2),
                "cash": round(self.cash, 2),
                "position_value": round(pos_value, 2),
                "positions": len(self.positions),
                "exposure": round(pos_value / equity, 4) if equity > 0 else 0.0,
                "csi300": csi_close,
            })

            # 4) 收盘后更新移动止损（次日生效）
            trail_mult = float(getattr(self.settings, "trailing_atr_mult", 0.0) or 0.0)
            if trail_mult > 0:
                for sym, pos in self.positions.items():
                    c = self._close(sym, i)
                    if c > 0:
                        pos.trail = max(pos.trail, c - trail_mult * pos.atr)

            # 5) 生成给下一交易日的策略
            holdings = [
                {"symbol": s, "weight": round(p.qty * self._close(s, i) / equity, 4)}
                for s, p in self.positions.items()
            ] if equity > 0 else []
            recent = {s: i - k for s, k in self.last_exit_idx.items()}
            plan = planner.generate_plan(
                self.store, self.sig, day, self.settings,
                positions=holdings, recent_exits=recent,
            )
            self.plans[day] = plan
            pending = plan["orders"]
            if progress and (n % 10 == 0 or n == len(days) - 1):
                progress(n + 1, len(days), equity)

        # 期末清仓：回退到每只票最后一根真实 K 线
        if self.positions:
            last_day = days[-1]
            i = self._idx(last_day)
            for sym, pos in list(self.positions.items()):
                lastp = self._last_bar(sym, i)
                if lastp is None:
                    continue
                exit_date, exit_price = lastp
                self._exit(pos, exit_price, pos.qty, exit_date, "eod", i)
            if self.equity_rows:
                self.equity_rows[-1].update({
                    "equity": round(self.cash, 2),
                    "cash": round(self.cash, 2),
                    "position_value": 0.0,
                    "positions": 0,
                    "exposure": 0.0,
                })

        return {
            "equity": pd.DataFrame(self.equity_rows),
            "trades": pd.DataFrame(self.trades),
            "plans": self.plans,
        }

    # ── 辅助 ──

    def _equity(self, i: int) -> float:
        return self.cash + sum(p.qty * self._close(s, i) for s, p in self.positions.items())

    def _exit(self, pos: Position, price: float, qty: float, day: str, reason: str, i: int) -> None:
        """平掉 ``qty`` 股并记一笔腿（同一持仓可能有多笔：减半 + 余仓）。"""
        qty = min(float(qty), pos.qty)
        if qty <= 0 or price <= 0:
            return
        amount = price * qty
        cost = max(amount * self.settings.commission, self.settings.min_commission) + amount * (
            self.settings.slippage + self.settings.stamp_tax)
        # 入场成本按数量比例分摊到每条腿，保证 Σ腿 pnl = 总盈亏
        share = qty / pos.entry_qty if pos.entry_qty else 1.0
        entry_cost_alloc = pos.entry_cost * share
        pnl = amount - pos.entry_price * qty - entry_cost_alloc - cost
        risk = (pos.entry_price - pos.stop) * qty

        self.cash += amount - cost
        pos.qty -= qty
        pos.entry_cost_left = max(0.0, pos.entry_cost_left - entry_cost_alloc)
        if pos.qty <= 1e-6:
            self.positions.pop(pos.symbol, None)
            self.last_exit_idx[pos.symbol] = i

        self.trades.append({
            "symbol": pos.symbol,
            "name": pos.name,
            "industry": pos.industry,
            "strategies": ",".join(pos.strategies),
            "entry_date": pos.entry_date,
            "entry_price": round(pos.entry_price, 2),
            "qty": round(qty, 2),
            "exit_date": day,
            "exit_price": round(price, 2),
            "exit_reason": reason,
            "pnl": round(pnl, 2),
            "ret_pct": round((price / pos.entry_price - 1) * 100, 2),
            "r_multiple": round(pnl / risk, 2) if risk > 0 else 0.0,
            "cost": round(entry_cost_alloc + cost, 2),
            "hold_days": pos.bars_held,
        })
