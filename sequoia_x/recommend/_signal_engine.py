"""宽表信号引擎：一次载入、按日切片、向量化计算所有已启用信号。

架构：
- 每个信号是 ``signal_base.BaseSignal`` 子类，自动注册到 SIGNAL_REGISTRY
- SignalEngine 构建 SignalContext（预计算共享指标），然后逐个调用信号
- config.disabled_signals 控制禁用；默认全部启用
- 输出格式与旧版完全兼容：Snapshot.frame 含 hit_<name> 布尔列

设计要点：
- 宽表（index=日期, columns=股票）做 rolling，天然按票并行；
- 只使用 ``<= as_of`` 的数据，满足 PIT 要求；
- 涨跌停判定走 ``core.boards``，ST 用元数据名称。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sequoia_x.core import boards
from sequoia_x.recommend.signal_base import (
    SIGNAL_REGISTRY,
    BaseSignal,
    SignalContext,
    get_enabled_signals,
)

# 导入所有信号以触发注册
import sequoia_x.recommend.signals  # noqa: F401

PRICE_COLS = ("open", "high", "low", "close", "volume", "turnover")
LIMIT_TOL_PCT = boards.LIMIT_TOLERANCE_PCT

# 全局最大预热期（取所有信号 min_bars 的最大值）
WARMUP = max((cls.min_bars for cls in SIGNAL_REGISTRY.values()), default=130) + 10


@dataclass
class Snapshot:
    as_of: str
    frame: pd.DataFrame
    meta: pd.DataFrame | None = None
    hits: pd.DataFrame = field(init=False)

    def __post_init__(self) -> None:
        cols = [c for c in self.frame.columns if c.startswith("hit_")]
        self.hits = self.frame[cols]

    def by_strategy(self) -> dict[str, list[str]]:
        return {
            c[4:]: self.frame.index[self.frame[c].fillna(False)].tolist()
            for c in self.hits.columns
        }


class SignalEngine:
    """把 SQLite 的宽表载入内存，并在任意 ``as_of`` 上算出快照。"""

    def __init__(
        self, store, load_start: str, symbols: list[str] | None = None,
        disabled: set[str] | None = None,
        extra_strategies: list | None = None,
    ) -> None:
        self.store = store
        self.load_start = load_start
        self._symbols = symbols
        self._disabled = disabled or set()
        # 研究用额外策略（BaseStrategy，带可调参数）；生产恒为 None
        self.extra_strategies = list(extra_strategies or [])
        # 每个策略的参数覆盖：{strategy_id: {...}}
        self.strategy_params: dict[str, dict] = {}
        self._loaded = False
        self.dates: pd.DatetimeIndex = pd.DatetimeIndex([])

    # ── 载入 ──

    def prepare(self, load_start: str | None = None) -> "SignalEngine":
        start = load_start or self.load_start
        raw = self.store.load_bars(start, table="stock_daily")
        if not raw:
            raise RuntimeError(f"stock_daily 无数据（start={start}）")
        self.bars = raw
        idx = raw["close"].index
        self.dates = pd.DatetimeIndex(pd.to_datetime(idx))
        self.bars = {k: v.copy() for k, v in raw.items()}
        for k in self.bars:
            self.bars[k].index = self.dates
        if self._symbols:
            keep = [s for s in self._symbols if s in self.bars["close"].columns]
            self.bars = {k: v[keep] for k, v in self.bars.items()}

        meta = self.store.meta()
        meta = meta.loc[meta.index.intersection(self.bars["close"].columns)]
        self.meta = meta
        names = meta["name"] if "name" in meta else pd.Series("", index=meta.index)
        board_keys = {s: boards.board_of(s) for s in meta.index}
        self.limit = pd.Series(
            [
                boards.ST_LIMIT if boards.is_st_name(names.get(s)) else
                boards.LIMIT_BY_BOARD.get(board_keys[s], boards.DEFAULT_LIMIT)
                for s in meta.index
            ],
            index=meta.index, dtype="float64",
        )
        ind_raw = meta["industry"] if "industry" in meta.columns else pd.Series("", index=meta.index)
        self.industry = pd.Series(
            [(str(x)[:3] if isinstance(x, str) and x.strip() else "其他") for x in ind_raw],
            index=meta.index, dtype="object",
        )
        self._loaded = True
        return self

    # ── 切片 ──

    def _pos(self, as_of: str) -> int:
        return int(self.dates.searchsorted(pd.Timestamp(as_of), side="right") - 1)

    def available(self, as_of: str) -> bool:
        pos = self._pos(as_of)
        return pos >= WARMUP

    def _build_context(self, win: dict[str, pd.DataFrame], cols: pd.Index) -> SignalContext:
        """从窗口数据构建 SignalContext。"""
        n = len(win["close"])
        close, high, low = win["close"], win["high"], win["low"]
        open_, vol, amount = win["open"], win["volume"], win["turnover"]

        last = {k: v.iloc[-1] for k, v in win.items()}
        prev_close = close.iloc[-2] if n >= 2 else pd.Series(np.nan, index=cols)

        ma5s = close.rolling(5).mean()
        ma20s = close.rolling(20).mean()
        ma60s = close.rolling(60).mean()
        vols = vol.rolling(20).mean()
        ma5, ma20, ma60 = ma5s.iloc[-1], ma20s.iloc[-1], ma60s.iloc[-1]
        vol_ma20 = vols.iloc[-1]
        prev_ma5 = ma5s.iloc[-2] if n >= 2 else ma5 * np.nan
        prev_ma20 = ma20s.iloc[-2] if n >= 2 else ma20 * np.nan
        prev_ma60 = ma60s.iloc[-2] if n >= 2 else ma60 * np.nan
        prev_vol_ma20 = vols.iloc[-2] if n >= 2 else vol_ma20 * np.nan

        high20_prev = high.shift(1).rolling(20).max().iloc[-1]
        roll_high120 = high.rolling(120, min_periods=60).max().iloc[-1]
        high60_prev = high.shift(1).rolling(60).max().iloc[-1]

        # ATR14
        prev_c = close.shift(1)
        tr = np.maximum(
            np.maximum((high - low).to_numpy(dtype="float64"),
                       (high - prev_c).abs().to_numpy(dtype="float64")),
            (low - prev_c).abs().to_numpy(dtype="float64"),
        )
        atr14 = pd.DataFrame(tr, index=close.index, columns=close.columns).rolling(14).mean()

        tail40h = high.tail(40).max()
        tail40l = low.tail(40).min()
        tail10h = high.tail(10).max()
        tail10l = low.tail(10).min()

        pct5 = (last["close"] / close.iloc[-6] - 1) if n >= 6 else close.iloc[-1] * np.nan
        pct20 = (last["close"] / close.iloc[-21] - 1) if n >= 21 else close.iloc[-1] * np.nan
        dist_high60 = last["close"] / high.tail(60).max() - 1

        # RPS
        ret120 = (last["close"] / close.iloc[-121] - 1) if n >= 121 else pd.Series(np.nan, index=cols)
        rps = ret120.rank(pct=True) * 100

        # 行业动量
        ret20 = (last["close"] / close.shift(20).iloc[-1] - 1) if n >= 21 else pd.Series(np.nan, index=cols)
        sym_ind = self.industry.reindex(cols).fillna("其他")
        ind_mean = ret20.groupby(sym_ind).mean()
        ind_rank = ind_mean.rank(pct=True) * 100
        ind_rank_sym = sym_ind.map(ind_rank)
        within_rank = ret20.groupby(sym_ind).rank(pct=True) * 100

        # 涨跌停
        limit = self.limit.reindex(cols).fillna(boards.DEFAULT_LIMIT)
        prev2_close = close.iloc[-3] if n >= 3 else pd.Series(np.nan, index=cols)
        tol = LIMIT_TOL_PCT / 100.0
        pct_1d = last["close"] / prev_close - 1
        pct_1d_prev = prev_close / prev2_close - 1
        limit_up_prev = pct_1d_prev >= limit - tol
        limit_down_today = pct_1d <= -(limit - tol)

        prev_volume = vol.iloc[-2] if n >= 2 else pd.Series(np.nan, index=cols)

        return SignalContext(
            close=close, open=open_, high=high, low=low, volume=vol, turnover=amount,
            ma5=ma5s, ma20=ma20s, ma60=ma60s, vol_ma20=vols, atr14=atr14,
            high20_prev=high20_prev, roll_high120=roll_high120, high60_prev=high60_prev,
            tail40h=tail40h, tail40l=tail40l, tail10h=tail10h, tail10l=tail10l,
            pct1d=pct_1d, pct5=pct5, pct20=pct20, dist_high60=dist_high60, rps=rps,
            ind_rank=ind_rank_sym, within_rank=within_rank,
            limit=limit, limit_up_prev=limit_up_prev, limit_down_today=limit_down_today,
            last=last,
            prev_close=prev_close, prev_ma5=prev_ma5, prev_ma20=prev_ma20,
            prev_ma60=prev_ma60, prev_vol_ma20=prev_vol_ma20, prev_volume=prev_volume,
        )

    def snapshot(self, as_of: str) -> Snapshot:
        """算出 ``as_of`` 当天的特征与策略命中。"""
        if not self._loaded:
            self.prepare()
        pos = self._pos(as_of)
        if pos < 0:
            return Snapshot(as_of=as_of, frame=pd.DataFrame(), meta=self.meta)
        start = max(0, pos - WARMUP + 1)
        win = {k: v.iloc[start:pos + 1] for k, v in self.bars.items()}
        cols = self.bars["close"].columns

        ctx = self._build_context(win, cols)

        # 运行所有已启用信号
        signals = get_enabled_signals(self._disabled)
        hit_results: dict[str, pd.Series] = {}
        for sig in signals:
            try:
                sig.params = self.strategy_params.get(sig.name, {})
                result = sig.compute(ctx)
                hit_results[f"hit_{sig.name}"] = result.fillna(False).astype(bool)
            except Exception:
                hit_results[f"hit_{sig.name}"] = pd.Series(False, index=cols)
        # 研究用策略：同样产出 hit_* 列，参与打分与回测；生产不注入
        for strat in self.extra_strategies:
            try:
                hits = strat.compute_hits(ctx, self.strategy_params.get(strat.strategy_id, {}))
                hit_results[f"hit_{strat.strategy_id}"] = pd.Series(
                    hits, index=cols).fillna(False).astype(bool)
            except Exception:
                hit_results[f"hit_{strat.strategy_id}"] = pd.Series(False, index=cols)

        # 构建输出 frame（保持向后兼容的列顺序）
        last = ctx.last
        frame = pd.DataFrame({
            "close": last["close"],
            "open": ctx.open.iloc[-1],
            "high": last["high"],
            "low": last["low"],
            "volume": last["volume"],
            "turnover": last["turnover"],
            "atr14": ctx.atr14.iloc[-1],
            "ma5": ctx.ma5.iloc[-1],
            "ma20": ctx.ma20.iloc[-1],
            "ma60": ctx.ma60.iloc[-1],
            "vol_ma20": ctx.vol_ma20.iloc[-1],
            "high20_prev": ctx.high20_prev,
            "roll_high120": ctx.roll_high120,
            "hi40": ctx.tail40h,
            "lo40": ctx.tail40l,
            "hi10": ctx.tail10h,
            "lo10": ctx.tail10l,
            "pct5": ctx.pct5,
            "pct20": ctx.pct20,
            "pct1d": ctx.pct1d,
            "dist_high60": ctx.dist_high60,
            "rps": ctx.rps,
            "limit_pct": ctx.limit,
            **hit_results,
            "ind_rank": ctx.ind_rank,
            "ind_ret20": ctx.within_rank.map(lambda x: x),  # placeholder
            "within_rank": ctx.within_rank,
        })

        # 过滤停牌
        frame = frame[
            frame["close"].notna() & (frame["volume"].fillna(0) > 0) & (frame["close"] > 0)
        ]
        for c in [c for c in frame.columns if c.startswith("hit_")]:
            frame[c] = frame[c].fillna(False).astype(bool)
        frame["n_hits"] = frame[[c for c in frame.columns if c.startswith("hit_")]].sum(axis=1)
        return Snapshot(as_of=as_of, frame=frame, meta=self.meta)
