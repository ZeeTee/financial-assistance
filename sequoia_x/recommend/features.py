"""特征工程管道：将技术信号、资金面、市场状态整合为标准化特征表。

输出供 LLM 消费的每只股票每日特征向量，所有数值由 Python 确定性计算，
LLM 只读不写。

用法：
    from sequoia_x.recommend.features import FeatureEngine
    fe = FeatureEngine(store, signals_engine)
    df = fe.compute("2026-12-08")
    fe.save("2026-12-08")
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd

from sequoia_x.core.config import Settings
from sequoia_x.recommend.regime import market_state as compute_market_state
from sequoia_x.recommend.scoring import parse_strategies, score_frame
from sequoia_x.recommend.store import Store

FEATURES_SCHEMA = """
CREATE TABLE IF NOT EXISTS features (
    date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    close REAL, pct1d REAL, pct5 REAL, pct20 REAL,
    atr14_pct REAL, ma5 REAL, ma20 REAL, ma60 REAL,
    vol_ratio REAL, dist_high60 REAL, rps REAL,
    ind_rank REAL, within_rank REAL,
    hit_turtle INTEGER, hit_ma_volume INTEGER, hit_rps INTEGER,
    hit_htf INTEGER, hit_shakeout INTEGER, hit_uptrend_ld INTEGER,
    hit_industry INTEGER, hit_breakout60 INTEGER,
    n_hits INTEGER, score REAL,
    fin_bal_chg5 REAL, lhb_net_ratio REAL,
    market_regime TEXT, market_breadth_up_ratio REAL, csi300_ma20_pos TEXT,
    name TEXT, industry TEXT, turnover_amt REAL,
    PRIMARY KEY (date, symbol)
);
"""


class FeatureEngine:
    """组合 SignalEngine + 资金面 + 市场状态 → 标准化特征表。"""

    def __init__(self, store: Store, signals_engine, settings: Settings | None = None):
        self.store = store
        self.sig = signals_engine
        self.settings = settings or Settings()
        with store._conn() as conn:
            conn.executescript(FEATURES_SCHEMA)

    def compute(self, as_of: str) -> pd.DataFrame:
        """计算 as_of 日的全市场特征向量。"""
        # 1. 技术信号 + 策略命中
        snap = self.sig.snapshot(as_of)
        frame = snap.frame.copy()
        if frame.empty:
            return pd.DataFrame()

        # 打分（用当前 disabled 配置）
        disabled = parse_strategies(getattr(self.settings, "disabled_strategies", ""))
        scored = score_frame(frame, disabled=disabled)
        frame["score"] = scored["score"]
        frame["n_hits"] = scored["hits"]

        # 2. 资金面：融资余额 5 日变化率
        fin_chg = self._get_fin_chg5(as_of)
        frame["fin_bal_chg5"] = fin_chg.reindex(frame.index)

        # 3. 资金面：龙虎榜净买比（当日或最近一次）
        lhb_ratio = self._get_lhb_net_ratio(as_of)
        frame["lhb_net_ratio"] = lhb_ratio.reindex(frame.index)

        # 4. 市场状态
        idx_start = (pd.Timestamp(as_of) - timedelta(days=400)).strftime("%Y-%m-%d")
        index_df = self.store.load_index(start=idx_start)
        mkt = compute_market_state(index_df, frame, as_of)
        frame["market_regime"] = mkt["regime"]
        frame["market_breadth_up_ratio"] = mkt["breadth"]["up_ratio"]
        frame["csi300_ma20_pos"] = (
            "above" if mkt.get("csi300_close") and mkt.get("ma20")
            and mkt["csi300_close"] > mkt["ma20"] else "below"
        )

        # 5. 元信息
        meta = snap.meta if snap.meta is not None else self.store.meta()
        frame["name"] = meta["name"].reindex(frame.index).fillna("")
        frame["industry"] = meta["industry"].reindex(frame.index).fillna("未知")

        # 注意：这里是"成交额"（turnover），不是流通市值。
        # 真实流通市值需要流通股本，当前数据源没有稳定字段，
        # 与其给 LLM 一个名字错误的值，不如如实叫成交额。
        frame["turnover_amt"] = frame["turnover"]

        # 6. 整理输出列
        out_cols = [
            "close", "pct1d", "pct5", "pct20",
            "atr14", "ma5", "ma20", "ma60",
            "vol_ratio", "dist_high60", "rps",
            "ind_rank", "within_rank",
            "hit_turtle", "hit_ma_volume", "hit_rps",
            "hit_high_tight_flag", "hit_limit_up_shakeout", "hit_uptrend_limit_down",
            "hit_industry_momentum", "hit_breakout_60",
            "n_hits", "score",
            "fin_bal_chg5", "lhb_net_ratio",
            "market_regime", "market_breadth_up_ratio", "csi300_ma20_pos",
            "name", "industry", "turnover_amt",
        ]
        # 重命名 hit 列以匹配 schema
        rename_map = {
            "atr14": "atr14_pct",
            "hit_high_tight_flag": "hit_htf",
            "hit_limit_up_shakeout": "hit_shakeout",
            "hit_uptrend_limit_down": "hit_uptrend_ld",
            "hit_industry_momentum": "hit_industry",
            "hit_breakout_60": "hit_breakout60",
        }
        # vol_ratio = volume / vol_ma20
        frame["vol_ratio"] = frame["volume"] / frame["vol_ma20"].replace(0, np.nan)

        available = [c for c in out_cols if c in frame.columns]
        result = frame[available].copy()
        result = result.rename(columns=rename_map)
        result.index.name = "symbol"
        result["date"] = as_of
        return result.reset_index()

    def save(self, as_of: str, df: pd.DataFrame | None = None) -> int:
        """将特征写入 SQLite features 表（幂等：同 date+symbol 覆盖）。"""
        if df is None:
            df = self.compute(as_of)
        if df.empty:
            return 0

        cols = [
            "date", "symbol", "close", "pct1d", "pct5", "pct20",
            "atr14_pct", "ma5", "ma20", "ma60",
            "vol_ratio", "dist_high60", "rps",
            "ind_rank", "within_rank",
            "hit_turtle", "hit_ma_volume", "hit_rps",
            "hit_htf", "hit_shakeout", "hit_uptrend_ld",
            "hit_industry", "hit_breakout60",
            "n_hits", "score",
            "fin_bal_chg5", "lhb_net_ratio",
            "market_regime", "market_breadth_up_ratio", "csi300_ma20_pos",
            "name", "industry", "turnover_amt",
        ]
        available = [c for c in cols if c in df.columns]
        placeholders = ",".join(["?"] * len(available))
        col_names = ",".join(available)

        rows = df[available].to_numpy().tolist()
        with self.store._conn() as conn:
            conn.executemany(
                f"INSERT OR REPLACE INTO features ({col_names}) VALUES ({placeholders})",
                rows,
            )
            conn.commit()
        return len(rows)

    # ── 资金面子查询 ──

    def _get_fin_chg5(self, as_of: str) -> pd.Series:
        """获取 as_of 日每只股票的融资余额 5 日变化率（%）。"""
        q = """
        WITH ordered AS (
            SELECT symbol, date, fin_balance,
                   LAG(fin_balance, 5) OVER (PARTITION BY symbol ORDER BY date) AS bal5
            FROM margin
            WHERE date <= ? AND fin_balance > 0
        )
        SELECT symbol, 
               CASE WHEN bal5 > 0 THEN (fin_balance - bal5) / bal5 * 100 ELSE NULL END AS chg5
        FROM ordered
        WHERE date = ?
        """
        with self.store._conn() as conn:
            df = pd.read_sql(q, conn, params=(as_of, as_of))
        if df.empty:
            return pd.Series(dtype=float)
        return df.set_index("symbol")["chg5"]

    def _get_lhb_net_ratio(self, as_of: str) -> pd.Series:
        """获取 as_of 日（或最近 5 日内）龙虎榜净买额/流通市值（%）。"""
        q = """
        SELECT symbol, net_ratio
        FROM lhb
        WHERE date <= ? AND date >= date(?, '-5 days')
          AND net_ratio IS NOT NULL
        GROUP BY symbol
        HAVING date = MAX(date)
        """
        with self.store._conn() as conn:
            df = pd.read_sql(q, conn, params=(as_of, as_of))
        if df.empty:
            return pd.Series(dtype=float)
        return df.set_index("symbol")["net_ratio"]
