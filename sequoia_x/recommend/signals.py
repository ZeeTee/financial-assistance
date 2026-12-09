"""宽表信号引擎：一次载入、按日切片、向量化计算 6 个价格型策略。

设计要点：
- 宽表（index=日期, columns=股票）做 rolling，天然按票并行，不需要逐股循环；
- 只使用 ``<= as_of`` 的数据，天然满足点对点（PIT）要求；
- 涨跌停判定走 ``core.boards``，ST 用元数据里的名称，不再写死 1.095/0.905；
- 定增策略不是价格信号（依赖公告），不在回测里使用，仅实盘作为催化剂标签。

输出的 ``Snapshot.frame``：index=symbol，columns=特征 + ``hit_<strategy>`` 布尔列。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sequoia_x.core import boards

PRICE_COLS = ("open", "high", "low", "close", "volume", "turnover")
LIMIT_TOL_PCT = boards.LIMIT_TOLERANCE_PCT

# 每个策略所需的最少 K 线根数（含当日）
MIN_BARS = {
    "turtle": 21,
    "ma_volume": 22,
    "high_tight_flag": 41,
    "limit_up_shakeout": 3,
    "uptrend_limit_down": 62,
    "rps": 121,
}
WARMUP = 130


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
        return {c[4:]: self.frame.index[self.frame[c].fillna(False)].tolist()
                for c in self.hits.columns}


class SignalEngine:
    """把 SQLite 的宽表载入内存，并在任意 ``as_of`` 上算出快照。"""

    def __init__(self, store, load_start: str, symbols: list[str] | None = None) -> None:
        self.store = store
        self.load_start = load_start
        self._symbols = symbols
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
        if self._symbols:
            meta = meta.loc[meta.index.intersection(self.bars["close"].columns)]
        else:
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
            index=meta.index,
            dtype="float64",
        )
        # 行业分桶：取证监会二级代码前 3 位（如 C36），缺失归入"其他"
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

    def snapshot(self, as_of: str) -> Snapshot:
        """算出 ``as_of`` 当天的特征与策略命中。"""
        if not self._loaded:
            self.prepare()
        pos = self._pos(as_of)
        if pos < 0:
            return Snapshot(as_of=as_of, frame=pd.DataFrame(), meta=self.meta)
        start = max(0, pos - WARMUP + 1)
        win = {k: v.iloc[start:pos + 1] for k, v in self.bars.items()}
        n = len(win["close"])
        cols = self.bars["close"].columns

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
        vol_ma20_prev = vols.iloc[-2] if n >= 2 else vol_ma20 * np.nan

        high20_prev = high.shift(1).rolling(20).max().iloc[-1]
        roll_high120 = high.rolling(120, min_periods=60).max().iloc[-1]

        # ATR14：TR = max(H-L, |H-C_prev|, |L-C_prev|)，宽表上直接用 numpy 逐元素取最大
        prev_c = close.shift(1)
        tr = np.maximum(
            np.maximum((high - low).to_numpy(dtype="float64"),
                       (high - prev_c).abs().to_numpy(dtype="float64")),
            (low - prev_c).abs().to_numpy(dtype="float64"),
        )
        atr14 = pd.DataFrame(tr, index=close.index, columns=close.columns).rolling(14).mean().iloc[-1]

        tail40h = high.tail(40).max()
        tail40l = low.tail(40).min()
        tail10h = high.tail(10).max()
        tail10l = low.tail(10).min()

        pct5 = (last["close"] / close.iloc[-6] - 1) if n >= 6 else close.iloc[-1] * np.nan
        pct20 = (last["close"] / close.iloc[-21] - 1) if n >= 21 else close.iloc[-1] * np.nan
        dist_high60 = last["close"] / high.tail(60).max() - 1

        # RPS：120 日涨幅的全市场分位（0–100）
        ret120 = (last["close"] / close.iloc[-121] - 1) if n >= 121 else pd.Series(np.nan, index=cols)
        rps = ret120.rank(pct=True) * 100

        # ── 行业动量：等权行业 20 日收益的横截面分位 ──
        ret20 = (last["close"] / close.shift(20).iloc[-1] - 1) if n >= 21 else pd.Series(np.nan, index=cols)
        sym_ind = self.industry.reindex(cols).fillna("其他")
        ind_mean = ret20.groupby(sym_ind).mean()
        ind_rank = ind_mean.rank(pct=True) * 100
        ind_rank_sym = sym_ind.map(ind_rank)
        ind_ret_sym = sym_ind.map(ind_mean)
        # 行业内相对强度（同一行业内 ret20 的分位）
        within_rank = ret20.groupby(sym_ind).rank(pct=True) * 100

        limit = self.limit.reindex(cols).fillna(boards.DEFAULT_LIMIT)
        prev2_close = close.iloc[-3] if n >= 3 else pd.Series(np.nan, index=cols)
        prev1_close = prev_close
        prev1_vol = vol.iloc[-2] if n >= 2 else pd.Series(np.nan, index=cols)

        tol = LIMIT_TOL_PCT / 100.0
        pct_1d = last["close"] / prev1_close - 1
        pct_1d_prev = prev1_close / prev2_close - 1
        limit_up_prev = pct_1d_prev >= limit - tol
        limit_down_today = pct_1d <= -(limit - tol)

        hit_turtle = (
            (last["close"] > high20_prev)
            & (last["turnover"] > 1e8)
            & (last["close"] > last["open"])
            & (last["close"] > prev1_close)
        )
        hit_ma_volume = (
            (prev_ma5 < prev_ma20)
            & (ma5 > ma20)
            & (last["volume"] > vol_ma20 * 1.5)
        )
        hit_htf = (
            (tail40h / tail40l > 1.6)
            & (tail10h / tail10l < 1.15)
            & (tail10l >= tail40h * 0.8)
            & (last["volume"] < vol_ma20_prev * 0.6)
        )
        hit_shakeout = (
            limit_up_prev
            & (last["close"] < last["open"])
            & (last["volume"] > prev1_vol * 2.0)
            & (last["low"] >= prev1_close)
        )
        hit_uptrend_ld = (
            (prev_ma20 > prev_ma60)
            & limit_down_today
            & (last["volume"] > vol_ma20 * 2.0)
        )
        hit_rps = (rps >= 90) & (last["close"] >= roll_high120 * 0.9)
        # 行业动量：强行业（前 20%）+ 行业内前 30% + 站上 MA20 + 有流动性
        hit_industry = (
            (ind_rank_sym >= 80)
            & (within_rank >= 70)
            & (last["close"] > ma20)
            & (last["turnover"] >= 5e7)
        )
        # 60 日突破：越过前 60 日最高 + 放量 + 站上 MA60（比 20 日突破更慢、换手更低）
        high60_prev = high.shift(1).rolling(60).max().iloc[-1]
        hit_breakout60 = (
            (last["close"] > high60_prev)
            & (last["volume"] > vol_ma20 * 1.5)
            & (last["close"] > ma60)
            & (last["turnover"] >= 1e8)
        )

        frame = pd.DataFrame(
            {
                "close": last["close"],
                "open": open_.iloc[-1],
                "high": last["high"],
                "low": last["low"],
                "volume": last["volume"],
                "turnover": last["turnover"],
                "atr14": atr14,
                "ma5": ma5,
                "ma20": ma20,
                "ma60": ma60,
                "vol_ma20": vol_ma20,
                "high20_prev": high20_prev,
                "roll_high120": roll_high120,
                "hi40": tail40h,
                "lo40": tail40l,
                "hi10": tail10h,
                "lo10": tail10l,
                "pct5": pct5,
                "pct20": pct20,
                "pct1d": pct_1d,
                "dist_high60": dist_high60,
                "rps": rps,
                "limit_pct": limit,
                "hit_turtle": hit_turtle,
                "hit_ma_volume": hit_ma_volume,
                "hit_high_tight_flag": hit_htf,
                "hit_limit_up_shakeout": hit_shakeout,
                "hit_uptrend_limit_down": hit_uptrend_ld,
                "hit_rps": hit_rps,
                "hit_industry_momentum": hit_industry,
                "hit_breakout_60": hit_breakout60,
                "ind_rank": ind_rank_sym,
                "ind_ret20": ind_ret_sym,
                "within_rank": within_rank,
            }
        )
        # 只保留当天有成交的票（停牌 → close 缺失或 volume=0）
        frame = frame[
            frame["close"].notna() & (frame["volume"].fillna(0) > 0) & (frame["close"] > 0)
        ]
        for c in [c for c in frame.columns if c.startswith("hit_")]:
            frame[c] = frame[c].fillna(False).astype(bool)
        frame["n_hits"] = frame[[c for c in frame.columns if c.startswith("hit_")]].sum(axis=1)
        return Snapshot(as_of=as_of, frame=frame, meta=self.meta)
