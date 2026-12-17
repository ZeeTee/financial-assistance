"""存储层：股票元数据、交易日历、行情同步（后复权/不复权/指数）。"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from sequoia_x.core import boards

PRICE_FIELDS = "date,open,high,low,close,volume,amount"  # amount -> turnover 列
_INSERT_SQL = (
    "INSERT OR REPLACE INTO {table} "
    "(symbol,date,open,high,low,close,volume,turnover) VALUES (?,?,?,?,?,?,?,?)"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS stock_meta (
    symbol    TEXT PRIMARY KEY,
    code      TEXT,
    name      TEXT,
    ipo_date  TEXT,
    out_date  TEXT,
    status    TEXT,
    board     TEXT,
    is_st     INTEGER DEFAULT 0,
    industry  TEXT,
    updated   TEXT
);
CREATE TABLE IF NOT EXISTS trade_calendar (
    date TEXT PRIMARY KEY,
    is_open INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS index_daily (
    symbol TEXT NOT NULL, date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (symbol, date)
);
-- 后复权日线：信号计算口径（跨除权连续，但价格是"虚拟价"）
CREATE TABLE IF NOT EXISTS stock_daily (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol   TEXT    NOT NULL,
    date     TEXT    NOT NULL,
    open     REAL, high REAL, low REAL, close REAL,
    volume   REAL, turnover REAL,
    UNIQUE (symbol, date)
);
CREATE INDEX IF NOT EXISTS idx_symbol_date ON stock_daily (symbol, date);
-- 不复权日线：真实成交价口径（涨跌停、买卖价）
CREATE TABLE IF NOT EXISTS stock_daily_raw (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL, date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume REAL, turnover REAL,
    UNIQUE (symbol, date)
);
CREATE INDEX IF NOT EXISTS idx_raw_symbol_date ON stock_daily_raw (symbol, date);
CREATE TABLE IF NOT EXISTS rec (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    as_of TEXT NOT NULL,           -- 信号日（已收盘的交易日）
    trade_date TEXT,               -- 计划执行日
    symbol TEXT NOT NULL, name TEXT, industry TEXT,
    score REAL, strategies TEXT,
    ref_close REAL, entry_low REAL, entry_high REAL,
    stop REAL, target1 REAL, target2 REAL,
    weight REAL, horizon_days INTEGER, rating TEXT DEFAULT 'buy',
    thesis TEXT, risks TEXT, invalidation TEXT,
    status TEXT DEFAULT 'open',
    closed_on TEXT, exit_price REAL, exit_reason TEXT,
    created_at TEXT,
    UNIQUE (as_of, symbol)
);
CREATE TABLE IF NOT EXISTS rec_settlement (
    rec_id INTEGER NOT NULL, offset_days INTEGER NOT NULL,
    date TEXT, close REAL, ret_pct REAL,
    UNIQUE (rec_id, offset_days)
);
CREATE TABLE IF NOT EXISTS run_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT, as_of TEXT, trade_date TEXT,
    status TEXT, message TEXT
);

-- LLM 策略生成记录
CREATE TABLE IF NOT EXISTS llm_plan (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    as_of TEXT NOT NULL UNIQUE,
    trade_date TEXT,
    market_comment TEXT,
    orders_json TEXT,
    validated_orders_json TEXT,
    risk_warning TEXT,
    model_used TEXT,
    tokens_used INTEGER,
    raw_response TEXT,
    created_at TEXT
);

-- LLM 晚间复盘记录
CREATE TABLE IF NOT EXISTS llm_review (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL UNIQUE,
    plan_as_of TEXT,
    review_text TEXT,
    adjustments_json TEXT,
    execution_summary TEXT,
    pnl_summary TEXT,
    model_used TEXT,
    tokens_used INTEGER,
    created_at TEXT
);

-- 纸上跟踪对比表（LLM vs 纯规则）
CREATE TABLE IF NOT EXISTS paper_tracking (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    source TEXT NOT NULL,  -- 'rule' or 'llm'
    symbol TEXT,
    action TEXT,
    weight REAL,
    entry_price REAL,
    exit_price REAL,
    ret_pct REAL,
    pnl REAL,
    hit_stop INTEGER DEFAULT 0,
    hit_target INTEGER DEFAULT 0,
    hold_days INTEGER,
    UNIQUE(date, source, symbol)
);

-- 纸上组合逐日盯市收益（每个持仓在每个交易日一行）
CREATE TABLE IF NOT EXISTS daily_pnl (
    date TEXT NOT NULL,           -- 交易日
    rec_id INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    name TEXT,
    weight REAL,                  -- 推荐时的计划权重
    basis REAL,                   -- 当日收益的基准价：建仓日=开盘价，其余=前一日收盘
    close REAL,                   -- 当日收盘
    ret_pct REAL,                 -- 单票当日收益 %
    contrib_pct REAL,             -- weight * ret_pct，对组合的贡献（百分点）
    is_entry INTEGER DEFAULT 0,   -- 是否建仓当日
    PRIMARY KEY (date, rec_id)
);
CREATE INDEX IF NOT EXISTS idx_daily_pnl_date ON daily_pnl(date);

-- 每日候选池快照（优化方案 §10.1）
CREATE TABLE IF NOT EXISTS candidate_pool_run (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    as_of TEXT NOT NULL,
    trade_date TEXT,
    config_version TEXT,
    data_date TEXT,
    universe INTEGER,            -- 过滤前股票数
    qualified INTEGER,           -- 过了最低分的数量
    candidate_count INTEGER,     -- 送入 LLM 的数量
    truncated INTEGER,
    filters_json TEXT,           -- 过滤审计
    llm_model TEXT,
    prompt_version TEXT,
    llm_tokens INTEGER,
    llm_latency_ms INTEGER,
    llm_status TEXT,             -- ok / degraded / skipped / error
    llm_error TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_candidate_pool_run_as_of ON candidate_pool_run(as_of);

-- LLM 对每只候选股的判断（keep / watch / reject 全部记录，§7.2）
CREATE TABLE IF NOT EXISTS candidate_decision (
    run_id INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    decision TEXT NOT NULL,      -- keep / watch / reject
    rank INTEGER,
    confidence TEXT,
    evidence_json TEXT,
    risk_flags_json TEXT,
    reason TEXT,
    PRIMARY KEY (run_id, symbol)
);
CREATE INDEX IF NOT EXISTS idx_candidate_decision_symbol ON candidate_decision(symbol);

-- 纸上跟踪多周期结果（方案 §7.2 / §10.1 paper_signal_outcome）
-- 一行 = 一个信号日 × 一套组合 × 一只股票；rule 组只记被选中下单的，llm 组记全部候选决策
CREATE TABLE IF NOT EXISTS paper_outcome (
    signal_date TEXT NOT NULL,     -- 信号日 as_of
    trade_date TEXT,               -- 执行日（T+1）
    source TEXT NOT NULL,          -- rule / llm
    symbol TEXT NOT NULL,
    name TEXT,
    decision TEXT,                 -- rule: buy；llm: keep / watch / reject
    basis TEXT,                    -- executable（可执行，扣费用）/ signal（信号研究，毛收益）
    rule_score REAL,
    llm_rank INTEGER,
    entry_status TEXT,             -- filled / unfilled / gap_up / limit_up / suspended / no_data
    entry_price REAL,              -- 实际（或假设）入场价
    ref_close REAL,                -- 信号日收盘
    fees_pct REAL,                 -- 往返费用（百分点）
    ret_1d REAL, ret_5d REAL, ret_10d REAL, ret_20d REAL,
    excess_1d REAL, excess_5d REAL, excess_10d REAL, excess_20d REAL,
    mae REAL, mfe REAL,            -- 20 日窗口最大不利 / 有利波动
    mae_5d REAL, mfe_5d REAL,      -- 5 日窗口（不同持有期的风险不同，不能混用）
    settled_horizon INTEGER DEFAULT 0,   -- 已结算到第几个交易日（0/1/5/10/20）
    updated_at TEXT,
    PRIMARY KEY (signal_date, source, symbol)
);
CREATE INDEX IF NOT EXISTS idx_paper_outcome_trade ON paper_outcome(trade_date);
CREATE INDEX IF NOT EXISTS idx_paper_outcome_group ON paper_outcome(source, decision);

-- 历史信号回扫（方案 §8.3/§8.4）：大样本因子统计的基础
CREATE TABLE IF NOT EXISTS signal_scan (
    signal_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    signal_mask INTEGER NOT NULL,   -- 位掩码：单因子/交集/数量分组可向量化
    strategies TEXT,                -- json 列表，便于人读
    n_signals INTEGER,
    regime TEXT,
    ref_close REAL,
    ret_5d REAL, ret_10d REAL, ret_20d REAL,
    excess_5d REAL, excess_10d REAL, excess_20d REAL,
    mae_5d REAL,
    settled_horizon INTEGER DEFAULT 0,
    PRIMARY KEY (signal_date, symbol)
);
CREATE INDEX IF NOT EXISTS idx_signal_scan_date ON signal_scan(signal_date);

-- 因子统计快照（方案 §10.1 factor_stat_snapshot）
CREATE TABLE IF NOT EXISTS factor_stat_snapshot (
    as_of TEXT NOT NULL,
    window INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    factor TEXT NOT NULL,
    regime TEXT DEFAULT 'all',
    sample_count INTEGER,
    metrics_json TEXT,
    created_at TEXT,
    PRIMARY KEY (as_of, window, horizon, factor)
);

-- LLM 研究假设（方案 §8.6 / §10.1 strategy_research_note）
CREATE TABLE IF NOT EXISTS strategy_research_note (
    note_id TEXT PRIMARY KEY,       -- HYP-YYYYMMDD-NNN
    as_of TEXT,
    hypothesis TEXT,
    evidence TEXT,
    validation_plan TEXT,
    status TEXT DEFAULT 'proposed',
    test_key TEXT,                  -- 封闭测试集之一，Python 据此跑 IS/OOS
    validation_status TEXT DEFAULT 'proposed',  -- proposed/validated/rejected/inconclusive
    validated_at TEXT,
    validation_json TEXT,
    created_at TEXT
);

-- ══ 策略管理与实验（任务书 §11）══
CREATE TABLE IF NOT EXISTS strategy_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id TEXT NOT NULL,
    strategy_name TEXT,
    version TEXT NOT NULL,
    category TEXT,
    status TEXT NOT NULL DEFAULT 'DRAFT',
    description TEXT,
    created_at TEXT,
    updated_at TEXT,
    UNIQUE(strategy_id, version)
);

CREATE TABLE IF NOT EXISTS strategy_parameters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    parameter_version TEXT NOT NULL,
    params_json TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    is_default INTEGER DEFAULT 0,
    created_at TEXT,
    UNIQUE(strategy_id, strategy_version, parameter_version)
);

CREATE TABLE IF NOT EXISTS strategy_status_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id TEXT NOT NULL,
    strategy_version TEXT,
    from_status TEXT,
    to_status TEXT NOT NULL,
    operator TEXT DEFAULT 'system',
    reason TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS strategy_experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL UNIQUE,
    experiment_name TEXT,
    experiment_type TEXT NOT NULL,
    portfolio_mode TEXT DEFAULT 'signal_enhance',
    status TEXT NOT NULL DEFAULT 'PENDING',
    strategy_id TEXT,
    strategy_version TEXT,
    params_json TEXT,
    baseline_config_json TEXT,
    experiment_config_json TEXT,
    start_date TEXT,
    end_date TEXT,
    initial_cash REAL,
    benchmark TEXT DEFAULT 'sh.000300',
    cost_model_json TEXT,
    backtest_config_json TEXT,
    code_commit TEXT,
    data_snapshot TEXT,
    created_at TEXT,
    started_at TEXT,
    completed_at TEXT,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS strategy_experiment_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    portfolio_name TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL,
    period TEXT DEFAULT 'all'
);

CREATE TABLE IF NOT EXISTS strategy_signal_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id TEXT NOT NULL,
    strategy_version TEXT,
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    signal_type TEXT,
    strength REAL,
    features_json TEXT,
    params_hash TEXT,
    UNIQUE(strategy_id, strategy_version, symbol, trade_date, params_hash)
);
CREATE INDEX IF NOT EXISTS idx_sig_hist_strategy ON strategy_signal_history(strategy_id, trade_date);
CREATE INDEX IF NOT EXISTS idx_sig_hist_symbol ON strategy_signal_history(symbol, trade_date);

CREATE TABLE IF NOT EXISTS strategy_contribution (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    strategy_id TEXT,
    standalone_metrics_json TEXT,
    incremental_metrics_json TEXT,
    selection_value_json TEXT,
    overlap_metrics_json TEXT,
    contribution_summary TEXT
);

-- 全市场逐日快照（IC/RankIC/分位数需要非命中样本做对照）
CREATE TABLE IF NOT EXISTS signal_universe (
    signal_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    signal_mask INTEGER NOT NULL,
    ref_close REAL,
    close REAL, dist_high60 REAL, vol_ratio REAL, turnover_amt REAL,
    pct20 REAL, amp REAL, atr_pct REAL,
    ret_5d REAL, ret_10d REAL, ret_20d REAL,
    excess_5d REAL, excess_10d REAL, excess_20d REAL,
    PRIMARY KEY (signal_date, symbol)
);
CREATE INDEX IF NOT EXISTS idx_universe_date ON signal_universe(signal_date);

-- 评分加减分项验证（任务书 §9 / 优化方案 §9.1）
CREATE TABLE IF NOT EXISTS score_factor_stat (
    as_of TEXT NOT NULL,
    window INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    factor TEXT NOT NULL,
    bucket TEXT NOT NULL,
    n INTEGER,
    mean_ret REAL,
    mean_excess REAL,
    win_rate REAL,
    ic REAL,
    verdict TEXT,
    lift REAL,
    share REAL,
    other_excess REAL,
    weight REAL,
    created_at TEXT,
    PRIMARY KEY (as_of, window, horizon, factor, bucket)
);

-- 样本外评估报告（方案 §13.2 / 阶段5）
CREATE TABLE IF NOT EXISTS oos_report (
    as_of TEXT PRIMARY KEY,
    oos_start TEXT,
    report_json TEXT,
    recommendation TEXT,
    created_at TEXT
);
"""


def _fetch_chunk(job: tuple[str, str, str, list]) -> int:
    """多进程 worker：登录 baostock，按 symbol 批量拉取并直接写库。

    args: (db_path, table, adjustflag, tasks)
    tasks: [(symbol, bs_code, start, end), ...]
    """
    import baostock as bs

    db_path, table, adjustflag, tasks = job
    conn = sqlite3.connect(db_path, timeout=120)
    conn.execute("PRAGMA busy_timeout=120000")
    conn.execute("PRAGMA synchronous=NORMAL")
    sql = _INSERT_SQL.format(table=table)
    written = 0
    ok = False
    for attempt in (1, 2):
        try:
            lg = bs.login()
            if lg.error_code != "0":
                raise RuntimeError(lg.error_msg)
            ok = True
            break
        except Exception:
            if attempt == 2:
                return 0
    try:
        for symbol, code, start, end in tasks:
            if start > end:
                continue
            try:
                rs = bs.query_history_k_data_plus(
                    code, PRICE_FIELDS, start_date=start, end_date=end,
                    frequency="d", adjustflag=adjustflag,
                )
                if rs.error_code != "0":
                    continue
                rows = []
                while rs.next():
                    r = rs.get_row_data()
                    if not r or r[4] in ("", None):  # 停牌 / 无收盘价
                        continue
                    rows.append((symbol,) + tuple(r))
                if rows:
                    conn.executemany(sql, rows)
                    conn.commit()
                    written += len(rows)
            except Exception:
                continue
    finally:
        try:
            bs.logout()
        except Exception:
            pass
        conn.close()
    return written


class Store:
    def __init__(self, db_path: str, boards_cfg: str = "main") -> None:
        self.db_path = str(db_path)
        self.boards_cfg = boards_cfg
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            self._migrate()
        self._cal: dict[str, bool] | None = None

    def _migrate(self) -> None:
        """轻量迁移：给已存在的表补新列（SQLite 的 ADD COLUMN 不会锁表）。"""
        wanted = {
            "paper_outcome": {
                "mae_5d": "REAL", "mfe_5d": "REAL",
                "basis": "TEXT", "llm_rank": "INTEGER",
            },
            "strategy_research_note": {
                "test_key": "TEXT", "validation_status": "TEXT",
                "validated_at": "TEXT", "validation_json": "TEXT",
            },
            "score_factor_stat": {
                "lift": "REAL", "share": "REAL", "other_excess": "REAL", "weight": "REAL",
            },
            "signal_universe": {
                "ref_close": "REAL", "close": "REAL", "dist_high60": "REAL",
                "vol_ratio": "REAL", "turnover_amt": "REAL", "pct20": "REAL",
                "amp": "REAL", "atr_pct": "REAL",
            },
        }
        with self._conn() as conn:
            for table, cols in wanted.items():
                have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
                if not have:
                    continue
                for col, typ in cols.items():
                    if col not in have:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
            conn.commit()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=60)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=60000")
        return conn

    # ── 交易日历 ──

    def sync_calendar(self, start: str | None = None, end: str | None = None,
                      back: int = 900, fwd: int = 60) -> None:
        """同步交易日历。默认覆盖过去约 2.5 年，回测与预热都够用。"""
        import baostock as bs

        start = start or (date.today() - timedelta(days=back)).isoformat()
        end = end or (date.today() + timedelta(days=fwd)).isoformat()
        bs.login()
        try:
            rs = bs.query_trade_dates(start_date=start, end_date=end)
            rows = []
            while rs.next():
                d, flag = rs.get_row_data()
                rows.append((d, 1 if flag == "1" else 0))
        finally:
            bs.logout()
        with self._conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO trade_calendar (date, is_open) VALUES (?,?)", rows
            )
            conn.commit()
        self._cal = None

    def calendar(self) -> dict[str, bool]:
        if self._cal is None:
            with self._conn() as conn:
                self._cal = {
                    r["date"]: bool(r["is_open"])
                    for r in conn.execute("SELECT date, is_open FROM trade_calendar")
                }
        return self._cal

    def is_trading_day(self, d: date | str) -> bool:
        key = d.isoformat() if isinstance(d, date) else d
        cal = self.calendar()
        if key not in cal:
            self.sync_calendar()
            cal = self.calendar()
        return cal.get(key, False)

    def trading_days(self, start: str, end: str) -> list[str]:
        cal = self.calendar()
        return [d for d in sorted(cal) if start <= d <= end and cal[d]]

    def next_trading_day(self, d: date | str) -> str | None:
        key = d.isoformat() if isinstance(d, date) else d
        days = self.trading_days(key, (date.fromisoformat(key) + timedelta(days=45)).isoformat())
        later = [x for x in days if x > key]
        return later[0] if later else None

    def prev_trading_day(self, d: date | str) -> str | None:
        key = d.isoformat() if isinstance(d, date) else d
        days = self.trading_days((date.fromisoformat(key) - timedelta(days=45)).isoformat(), key)
        earlier = [x for x in days if x < key]
        return earlier[-1] if earlier else None

    def last_completed_trading_day(self, before: date | str | None = None) -> str | None:
        """``before`` 之前（不含）最近一个交易日，即"已收盘、数据齐"的那天。

        凌晨 01:00 跑任务时，当天还没有 K 线，必须用这个方法取信号日；
        直接用 ``date.today()`` 会拿到空数据（见方案 §6.2 的"午夜陷阱"）。
        """
        key = before or date.today()
        if isinstance(key, str):
            key = date.fromisoformat(key)
        start = (key - timedelta(days=45)).isoformat()
        end = (key - timedelta(days=1)).isoformat()
        days = self.trading_days(start, end)
        if not days:
            self.sync_calendar(start=start, end=(key + timedelta(days=60)).isoformat())
            days = self.trading_days(start, end)
        return days[-1] if days else None

    # ── 数据完备性 ──

    def last_dates(self, table: str = "stock_daily") -> dict[str, str]:
        """每个 symbol 在表里的最后一天。"""
        with self._conn() as conn:
            return {
                r["symbol"]: r["last"]
                for r in conn.execute(
                    f"SELECT symbol, MAX(date) AS last FROM {table} GROUP BY symbol"
                )
            }

    def stale_symbols(self, as_of: str, table: str = "stock_daily") -> list[str]:
        """最后一天不是 ``as_of`` 的 symbol（停牌 / 退市 / 数据缺口）。

        策略里 ``df.iloc[-1]`` 会把陈旧 K 线当作"今日"，因此选股前必须剔除。
        """
        return [s for s, d in self.last_dates(table).items() if d != as_of]

    def coverage(self, table: str = "stock_daily") -> tuple[str | None, int]:
        """(最新日期, 股票数)。用于任务开始前的数据就绪断言。"""
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT MAX(date) AS d, COUNT(DISTINCT symbol) AS n FROM {table}"
            ).fetchone()
        return (row["d"], row["n"]) if row else (None, 0)

    # ── 元数据 ──

    def sync_meta(self, with_industry: bool = True) -> int:
        import baostock as bs

        bs.login()
        try:
            rs = bs.query_stock_basic()
            rows = []
            while rs.next():
                code, name, ipo, out, typ, status = rs.get_row_data()
                if typ != "1":  # 只要股票，不要指数
                    continue
                symbol = code.split(".")[-1]
                if not boards.in_boards(symbol, self.boards_cfg):
                    continue
                rows.append((
                    symbol, code, name, ipo, out, status,
                    boards.board_label(symbol), 1 if boards.is_st_name(name) else 0, None,
                    datetime.now().isoformat(timespec="seconds"),
                ))
            industry: dict[str, str] = {}
            if with_industry:
                try:
                    irs = bs.query_stock_industry()
                    while irs.next():
                        _, code, _, ind, _cls = irs.get_row_data()
                        if ind:
                            industry[code.split(".")[-1]] = ind
                except Exception:
                    pass
        finally:
            bs.logout()

        for i, row in enumerate(rows):
            rows[i] = row[:8] + (industry.get(row[0]), row[9])
        with self._conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO stock_meta "
                "(symbol,code,name,ipo_date,out_date,status,board,is_st,industry,updated) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
            conn.commit()
        return len(rows)

    def universe(self) -> list[str]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT symbol FROM stock_meta "
                "WHERE status='1' AND is_st=0 AND (out_date IS NULL OR out_date='') "
                "ORDER BY symbol"
            ).fetchall()
        return [r["symbol"] for r in rows]

    def meta(self) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql("SELECT * FROM stock_meta", conn).set_index("symbol")

    # ── 行情同步 ──

    def _sync_table(self, table: str, adjustflag: str, end: str,
                    symbols: list[str], default_start: str, workers: int = 8) -> int:
        from multiprocessing import Pool

        with self._conn() as conn:
            last = {
                r["symbol"]: r["last"]
                for r in conn.execute(
                    f"SELECT symbol, MAX(date) AS last FROM {table} GROUP BY symbol"
                )
            }
        tasks = []
        for s in symbols:
            l = last.get(s)
            start = default_start if not l else (date.fromisoformat(l) + timedelta(days=1)).isoformat()
            if start <= end:
                code = ("sh." if s.startswith("6") else "sz.") + s
                tasks.append((s, code, start, end))
        if not tasks:
            return 0
        n_workers = max(1, min(workers, len(tasks)))
        chunks = [tasks[i::n_workers] for i in range(n_workers)]
        jobs = [(self.db_path, table, adjustflag, c) for c in chunks]
        with Pool(n_workers) as pool:
            counts = pool.map(_fetch_chunk, jobs)
        return int(sum(counts))

    def sync_bars(self, end: str, symbols: list[str] | None = None,
                  start: str = "2024-01-01", workers: int = 8) -> int:
        """后复权日线，写入 stock_daily。"""
        return self._sync_table(
            "stock_daily", "1", end, symbols or self.universe(), start, workers
        )

    def sync_raw(self, end: str, symbols: list[str] | None = None,
                 start: str | None = None, workers: int = 8) -> int:
        """不复权日线（真实价位），写入 stock_daily_raw。默认回看 90 个自然日。"""
        if start is None:
            start = (date.fromisoformat(end) - timedelta(days=90)).isoformat()
        return self._sync_table(
            "stock_daily_raw", "3", end, symbols or self.universe(), start, workers
        )

    def sync_index(self, end: str, symbol: str = "sh.000300", start: str = "2024-01-01") -> int:
        import baostock as bs

        with self._conn() as conn:
            row = conn.execute(
                "SELECT MAX(date) FROM index_daily WHERE symbol=?", (symbol,)
            ).fetchone()
            last = row[0] if row else None
        s = (date.fromisoformat(last) + timedelta(days=1)).isoformat() if last else start
        if s > end:
            return 0
        rows = []
        bs.login()
        try:
            rs = bs.query_history_k_data_plus(
                symbol, "date,open,high,low,close,volume", start_date=s, end_date=end,
                frequency="d", adjustflag="3",
            )
            while rs.next():
                r = rs.get_row_data()
                if r and r[4] not in ("", None):
                    rows.append((symbol, r[0], r[1], r[2], r[3], r[4], r[5]))
        finally:
            bs.logout()
        with self._conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO index_daily "
                "(symbol,date,open,high,low,close,volume) VALUES (?,?,?,?,?,?,?)",
                rows,
            )
            conn.commit()
        return len(rows)

    def sync_through(self, end: str, symbols: list[str] | None = None,
                     bars_start: str = "2024-01-01", raw_days: int = 120,
                     workers: int = 8) -> dict[str, int]:
        """把后复权与不复权日线都补齐到 ``end``（含）。

        缺口按 symbol 各自计算（``start = 该 symbol 的最后一天 + 1``），
        所以机器停机几天后重跑也能一次补齐，不需要手工 backfill。
        """
        syms = symbols or self.universe()
        raw_start = (date.fromisoformat(end) - timedelta(days=raw_days)).isoformat()
        hfq = self._sync_table("stock_daily", "1", end, syms, bars_start, workers)
        raw = self._sync_table("stock_daily_raw", "3", end, syms, raw_start, workers)
        return {"hfq": hfq, "raw": raw}

    # ── 新浪通道（baostock 被限流/拉黑时的主路径）──

    @staticmethod
    def _sina_code(symbol: str) -> str:
        return ("sh" if symbol.startswith("6") else "sz") + symbol

    def sync_bars_sina(self, end: str, symbols: list[str] | None = None,
                       sleep: float = 0.2, progress=None, retries: int = 3,
                       force: bool = False, incremental: bool = True) -> int:
        """用 akshare 的新浪接口拉后复权全历史，逐只覆盖写入 stock_daily。

        - 串行 + 间隔，避免新浪按 IP 限流（官方文档明确"多次获取容易封禁"）；
        - 每只先 ``DELETE`` 再整段写入，保证同一 symbol 的历史同源、复权基准一致；
        - 已经是 ``end`` 的 symbol 直接跳过，支持断点续跑。
        """
        import time

        import akshare as ak

        syms = symbols or self.universe()
        with self._conn() as conn:
            last = {
                r["symbol"]: (r["last"] or "")
                for r in conn.execute("SELECT symbol, MAX(date) AS last FROM stock_daily GROUP BY symbol")
            }
        todo = list(syms) if force else [s for s in syms if last.get(s, "") < end]
        if not todo:
            return 0

        written = 0
        failures = 0
        for n, symbol in enumerate(todo, 1):
            have = last.get(symbol, "")
            # 增量：只回看一小段窗口，避免每天重拉全历史（约 0.5s/只 → 18 分钟）
            window_start = None
            if incremental and not force and have:
                window_start = (date.fromisoformat(have) - timedelta(days=10)).strftime("%Y%m%d")
            df = None
            for attempt in range(retries):
                try:
                    kwargs = {"symbol": self._sina_code(symbol), "adjust": "hfq"}
                    if window_start:
                        kwargs.update(start_date=window_start, end_date=end.replace("-", ""))
                    df = ak.stock_zh_a_hist_sina(**kwargs)
                    break
                except Exception:
                    if attempt == retries - 1:
                        break
                    time.sleep(3 * (attempt + 1))
            if df is None or df.empty:
                failures += 1
                # 连续失败多半是被限流，退避一分钟再继续
                if failures >= 5:
                    time.sleep(60)
                    failures = 0
                continue
            failures = 0

            df = df[df["date"].astype(str) <= end]
            if df.empty:
                continue
            rows = []
            for r in df.itertuples(index=False):
                try:
                    close = float(r.close)
                except (TypeError, ValueError):
                    continue
                if not close or close <= 0:
                    continue
                try:
                    vol = float(r.volume or 0.0)
                except (TypeError, ValueError):
                    vol = 0.0
                rows.append((
                    symbol, str(r.date)[:10],
                    float(r.open or 0.0), float(r.high or 0.0), float(r.low or 0.0),
                    close, vol, float(r.amount or 0.0),
                ))
            if not rows:
                continue
            with self._conn() as conn:
                if not window_start:
                    # 全量：先清空，保证同一 symbol 的历史同源、复权基准一致
                    conn.execute("DELETE FROM stock_daily WHERE symbol=?", (symbol,))
                conn.executemany(_INSERT_SQL.format(table="stock_daily"), rows)
                conn.commit()
            written += len(rows)
            if progress:
                progress(n, len(todo), written, symbol)
            time.sleep(sleep)
        return written

    # ── 读取 ──

    def load_bars(self, start: str, table: str = "stock_daily") -> dict[str, pd.DataFrame]:
        """一次性读入宽表：{'close': DataFrame(date×symbol), ...}。"""
        with self._conn() as conn:
            df = pd.read_sql(
                f"SELECT symbol,date,open,high,low,close,volume,turnover FROM {table} "
                "WHERE date >= ?",
                conn, params=(start,),
            )
        if df.empty:
            return {}
        for c in ("open", "high", "low", "close", "volume", "turnover"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["close"])
        df = df[df["close"] > 0]
        out = {}
        for col in ("open", "high", "low", "close", "volume", "turnover"):
            out[col] = df.pivot(index="date", columns="symbol", values=col).sort_index()
        return out

    def load_index(self, symbol: str = "sh.000300", start: str = "2024-01-01") -> pd.DataFrame:
        with self._conn() as conn:
            df = pd.read_sql(
                "SELECT date,open,high,low,close,volume FROM index_daily "
                "WHERE symbol=? AND date>=? ORDER BY date",
                conn, params=(symbol, start),
            )
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.dropna(subset=["close"])

    def max_date(self, table: str = "stock_daily") -> str | None:
        with self._conn() as conn:
            row = conn.execute(f"SELECT MAX(date) FROM {table}").fetchone()
        return row[0] if row else None

    def log_run(self, as_of: str, trade_date: str, status: str, message: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO run_log (run_at, as_of, trade_date, status, message) "
                "VALUES (?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), as_of, trade_date, status, message),
            )
            conn.commit()

    # ── 推荐台账（纸上跟踪）──

    def save_recommendations(self, plan: dict) -> int:
        """把一份计划里的买入标的写入 rec 表（幂等：同 (as_of, symbol) 覆盖）。"""
        as_of = plan.get("as_of")
        trade_date = plan.get("trade_date")
        rows = []
        for o in plan.get("orders") or []:
            rows.append((
                as_of, trade_date, o["symbol"], o.get("name"), o.get("industry"),
                o.get("score"), ",".join(o.get("strategies") or []),
                o.get("ref_close"), o.get("entry_low"), o.get("entry_high"),
                o.get("stop"), o.get("target1"), o.get("target2"),
                o.get("weight"), o.get("horizon_days"), o.get("rating", "buy"),
                datetime.now().isoformat(timespec="seconds"),
            ))
        if not rows:
            return 0
        with self._conn() as conn:
            conn.executemany(
                "INSERT INTO rec (as_of,trade_date,symbol,name,industry,score,strategies,"
                "ref_close,entry_low,entry_high,stop,target1,target2,weight,horizon_days,"
                "rating,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(as_of,symbol) DO UPDATE SET "
                "trade_date=excluded.trade_date, score=excluded.score, "
                "stop=excluded.stop, target1=excluded.target1, weight=excluded.weight",
                rows,
            )
            conn.commit()
        return len(rows)

    def _day_index(self) -> dict[str, int]:
        """交易日 → 序号，用于按"几个交易日之后"结算。"""
        cal = self.calendar()
        days = [d for d in sorted(cal) if cal[d]]
        return {d: i for i, d in enumerate(days)}

    def settle(self, as_of: str, offsets: tuple[int, ...] = (5, 10, 20)) -> dict:
        """按 5/10/20 个交易日结算所有未结算的推荐，并更新 open → stopped/target。

        收益口径：结算日收盘价 / 推荐时的参考收盘价 - 1（不含成本，
        因为纸上跟踪的目的是评估信号质量，不是模拟账户）。
        """
        idx = self._day_index()
        if as_of not in idx:
            return {"settled": 0, "closed": 0}
        i_now = idx[as_of]

        with self._conn() as conn:
            recs = [dict(r) for r in conn.execute(
                "SELECT * FROM rec WHERE as_of <= ?", (as_of,)
            )]

        settled = 0
        closed = 0
        with self._conn() as conn:
            for r in recs:
                i0 = idx.get(r["as_of"])
                if i0 is None:
                    continue
                for k in offsets:
                    target_i = i0 + k
                    if target_i > i_now:
                        continue
                    target_date = None
                    for d, ii in idx.items():
                        if ii == target_i:
                            target_date = d
                            break
                    if not target_date:
                        continue
                    row = conn.execute(
                        "SELECT 1 FROM rec_settlement WHERE rec_id=? AND offset_days=?",
                        (r["id"], k),
                    ).fetchone()
                    if row:
                        continue
                    bar = conn.execute(
                        "SELECT close FROM stock_daily WHERE symbol=? AND date=?",
                        (r["symbol"], target_date),
                    ).fetchone()
                    if not bar or not r["ref_close"]:
                        continue
                    close = float(bar["close"])
                    conn.execute(
                        "INSERT OR IGNORE INTO rec_settlement (rec_id,offset_days,date,close,ret_pct) "
                        "VALUES (?,?,?,?,?)",
                        (r["id"], k, target_date, close,
                         round((close / float(r["ref_close"]) - 1) * 100, 2)),
                    )
                    settled += 1

                # 用最新收盘价更新持仓状态
                if r["status"] == "open":
                    bar = conn.execute(
                        "SELECT close FROM stock_daily WHERE symbol=? AND date<=? "
                        "ORDER BY date DESC LIMIT 1",
                        (r["symbol"], as_of),
                    ).fetchone()
                    if not bar:
                        continue
                    close = float(bar["close"])
                    reason = None
                    if r["stop"] and close <= float(r["stop"]):
                        reason = "stop"
                    elif r["target1"] and close >= float(r["target1"]):
                        reason = "target"
                    daily_close = conn.execute(
                        "SELECT close FROM stock_daily WHERE symbol=? AND date=?",
                        (r["symbol"], as_of),
                    ).fetchone()
                    if reason is None and daily_close and r["stop"] and float(daily_close["close"]) <= float(r["stop"]):
                        reason = "stop"
                    if reason:
                        conn.execute(
                            "UPDATE rec SET status=?, closed_on=?, exit_price=?, exit_reason=? WHERE id=?",
                            (reason, as_of, close, reason, r["id"]),
                        )
                        closed += 1
            conn.commit()
        return {"settled": settled, "closed": closed}

    def rec_stats(self, since: str | None = None) -> dict:
        """推荐质量统计：按 5/10/20 日结算 + 按策略胜率。"""
        where = "WHERE r.as_of >= ?" if since else ""
        params = (since,) if since else ()
        with self._conn() as conn:
            rows = [dict(x) for x in conn.execute(
                f"SELECT r.id, r.symbol, r.name, r.as_of, r.strategies, r.status, r.score, "
                f"s.offset_days, s.ret_pct FROM rec r "
                f"LEFT JOIN rec_settlement s ON s.rec_id = r.id {where}",
                params,
            )]
        by_offset: dict[int, list[float]] = {}
        for r in rows:
            if r["offset_days"] is None or r["ret_pct"] is None:
                continue
            by_offset.setdefault(int(r["offset_days"]), []).append(float(r["ret_pct"]))

        def _agg(vals: list[float]) -> dict:
            if not vals:
                return {"n": 0, "avg": 0.0, "win_rate": 0.0, "best": 0.0, "worst": 0.0}
            return {
                "n": len(vals),
                "avg": round(sum(vals) / len(vals), 2),
                "win_rate": round(sum(1 for v in vals if v > 0) / len(vals) * 100, 1),
                "best": round(max(vals), 2),
                "worst": round(min(vals), 2),
            }

        strat: dict[str, list[float]] = {}
        for r in rows:
            if r["offset_days"] != 10 or r["ret_pct"] is None:
                continue
            for s in (r["strategies"] or "").split(","):
                if s.strip():
                    strat.setdefault(s.strip(), []).append(float(r["ret_pct"]))

        return {
            "by_offset": {str(k): _agg(v) for k, v in sorted(by_offset.items())},
            "by_strategy_10d": {k: _agg(v) for k, v in sorted(strat.items())},
            "total_recs": len({r["id"] for r in rows}),
        }

    # ── 纸上组合逐日盯市 ──

    def compute_daily_pnl(self, d: str) -> dict:
        """计算纸上组合在交易日 ``d`` 的逐票收益与组合当日收益，写入 daily_pnl。

        纸上组合模型（与 rec 台账一致）：
        - 每条推荐 = 一个仓位，权重 = rec.weight；
        - 建仓：执行日（trade_date）开盘价落在 [entry_low, entry_high] 内才算成交；
        - 持有到 settle 标记 stop/target 的那一天（closed_on）；
        - 当日收益：建仓日 = 收盘/开盘 - 1；其余 = 收盘/前一日收盘 - 1；
        - 组合当日收益 ≈ Σ weight × 单票当日收益（忽略复利漂移）。

        幂等：同一天重算会先删后插，所以 15:30 的部分数据可以被 01:00 的完整数据覆盖。
        手工标记为 closed 的推荐不计入（那是人工清仓，不是跟踪中的仓位）。
        """
        prev = self.prev_trading_day(d)
        if not prev:
            return {"date": d, "positions": 0, "day_ret": 0.0, "updated": 0}

        with self._conn() as conn:
            recs = [dict(r) for r in conn.execute(
                "SELECT * FROM rec WHERE trade_date <= ? "
                "AND (status='open' OR (status IN ('stop','target') AND closed_on = ?))",
                (d, d),
            )]
            rows = []
            skipped = {"no_bar": 0, "unfilled": 0}
            for r in recs:
                sym = r["symbol"]
                bar_d = conn.execute(
                    "SELECT open, close FROM stock_daily WHERE symbol=? AND date=?",
                    (sym, d),
                ).fetchone()
                if not bar_d or not bar_d["close"]:
                    skipped["no_bar"] += 1
                    continue
                is_entry = (r["trade_date"] == d)
                if is_entry:
                    # 建仓日：开盘价必须落在买入区间内
                    lo, hi = r.get("entry_low") or 0, r.get("entry_high") or 0
                    op = float(bar_d["open"] or 0)
                    if hi and not (float(lo) <= op <= float(hi)):
                        skipped["unfilled"] += 1
                        continue
                    basis = op
                else:
                    bar_p = conn.execute(
                        "SELECT close FROM stock_daily WHERE symbol=? AND date=?",
                        (sym, prev),
                    ).fetchone()
                    if not bar_p or not bar_p["close"]:
                        skipped["no_bar"] += 1
                        continue
                    basis = float(bar_p["close"])
                if not basis or basis <= 0:
                    skipped["no_bar"] += 1
                    continue
                close = float(bar_d["close"])
                ret = (close / basis - 1) * 100
                weight = float(r.get("weight") or 0)
                rows.append((
                    d, int(r["id"]), sym, r.get("name"), weight, basis, close,
                    round(ret, 4), round(weight * ret, 4), int(is_entry),
                ))

            conn.execute("DELETE FROM daily_pnl WHERE date=?", (d,))
            conn.executemany(
                "INSERT OR REPLACE INTO daily_pnl "
                "(date, rec_id, symbol, name, weight, basis, close, ret_pct, contrib_pct, is_entry) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
            conn.commit()

        rets = [x[7] for x in rows]
        return {
            "date": d,
            "positions": len(rows),
            "day_ret": round(sum(x[8] for x in rows), 4),
            "winners": sum(1 for v in rets if v > 0),
            "losers": sum(1 for v in rets if v < 0),
            "entries": sum(1 for x in rows if x[9]),
            "skipped": skipped,
        }

    def daily_pnl_series(self, limit: int = 60) -> list[dict]:
        """按交易日聚合的纸上组合收益序列（含累计）。"""
        with self._conn() as conn:
            rows = [dict(r) for r in conn.execute(
                "SELECT date, COUNT(*) AS n, SUM(contrib_pct) AS day_ret, "
                "SUM(CASE WHEN ret_pct > 0 THEN 1 ELSE 0 END) AS winners, "
                "SUM(CASE WHEN ret_pct < 0 THEN 1 ELSE 0 END) AS losers, "
                "SUM(is_entry) AS entries "
                "FROM daily_pnl GROUP BY date ORDER BY date DESC LIMIT ?",
                (limit,),
            )]
            latest = conn.execute("SELECT MAX(date) AS d FROM daily_pnl").fetchone()["d"]
            detail = [dict(r) for r in conn.execute(
                "SELECT symbol, name, weight, basis, close, ret_pct, contrib_pct, is_entry "
                "FROM daily_pnl WHERE date=? ORDER BY contrib_pct DESC",
                (latest,),
            )] if latest else []
        out, equity = [], 1.0
        for r in reversed(rows):  # 时间正序，按日复利
            equity *= 1 + float(r["day_ret"] or 0) / 100
            out.append({
                **r,
                "day_ret": round(float(r["day_ret"] or 0), 4),
                "cum_ret": round((equity - 1) * 100, 4),
            })
        return {"dates": out, "latest": latest, "detail": detail}

    # ── 纸上跟踪：多周期收益与归因（方案 §7）──

    HORIZONS = (1, 5, 10, 20)
    BENCHMARK = "sh.000300"

    def _fees_pct(self, settings=None) -> float:
        """往返成本（百分点）：双边佣金 + 印花税 + 双边滑点。"""
        if settings is None:
            from sequoia_x.core.config import get_settings

            settings = get_settings()
        return (2 * settings.commission + settings.stamp_tax + 2 * settings.slippage) * 100

    def seed_paper_outcomes(self, signal_date: str, trade_date: str, rule_plan: dict,
                            decisions: list[dict] | None = None, settings=None) -> int:
        """为某信号日写入 rule / llm 两套跟踪行（入场状态当场判定）。

        - rule 组 = 计划里的订单，**可执行口径**：开盘价必须落在买入区间内才算成交，
          并排除一字涨停（买不进）；
        - llm 组 = 全部候选决策（keep/watch/reject），**信号研究口径**：
          假设按执行日开盘价买入，用来回答「LLM 保留/排除的股票后来怎么走」。

        幂等：已存在且已结算过的行不覆盖收益，只更新入场信息。
        """
        fees = self._fees_pct(settings)
        rows = []

        def _status(sym: str, lo: float, hi: float, executable: bool):
            with self._conn() as conn:
                bar = conn.execute(
                    "SELECT open, high, low, close FROM stock_daily WHERE symbol=? AND date=?",
                    (sym, trade_date),
                ).fetchone()
                prev = conn.execute(
                    "SELECT close FROM stock_daily WHERE symbol=? AND date<? "
                    "ORDER BY date DESC LIMIT 1", (sym, trade_date),
                ).fetchone()
            if not bar:
                return "no_data", None
            op = float(bar["open"] or 0)
            if op <= 0:
                return "no_data", None
            # 一字涨停：全天一个价且相对前收上涨 → 买不进
            if bar["high"] == bar["low"] == op and prev and op > float(prev["close"]):
                return "limit_up", op
            if executable:
                if hi and op > hi:
                    return "gap_up", op
                if lo and op < lo:
                    return "unfilled", op
            return "filled", op

        for o in (rule_plan.get("orders") or []):
            sym = str(o["symbol"])
            status, px = _status(sym, float(o.get("entry_low") or 0),
                                 float(o.get("entry_high") or 0), executable=True)
            rows.append((signal_date, trade_date, "rule", sym, o.get("name"),
                         "buy", "executable", o.get("score"), None, status,
                         px if status == "filled" else None,
                         o.get("ref_close"), fees))

        for d in (decisions or []):
            sym = str(d["symbol"])
            status, px = _status(sym, 0.0, 0.0, executable=False)
            rows.append((signal_date, trade_date, "llm", sym, d.get("name"),
                         d.get("decision"), "signal", d.get("rule_score"),
                         d.get("rank"), status,
                         px if status == "filled" else None,
                         d.get("ref_close"), 0.0))

        if not rows:
            return 0
        with self._conn() as conn:
            for r in rows:
                conn.execute(
                    "INSERT INTO paper_outcome (signal_date, trade_date, source, symbol, name, "
                    "decision, basis, rule_score, llm_rank, entry_status, entry_price, ref_close, fees_pct) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(signal_date, source, symbol) DO UPDATE SET "
                    "entry_status=excluded.entry_status, entry_price=excluded.entry_price, "
                    "name=excluded.name, decision=excluded.decision, llm_rank=excluded.llm_rank",
                    r,
                )
            conn.commit()
        return len(rows)

    def settle_paper_outcomes(self, as_of: str) -> dict:
        """结算到 ``as_of``（只用已成熟窗口，绝不看未来）。

        对每条未满 20 日跟踪的记录：算出已成熟 horizon 的净收益、同期基准超额、
        持有期 MAE/MFE。可反复调用，`settled_horizon` 只增不减。
        """
        from datetime import datetime as _dt

        horizons = self.HORIZONS
        with self._conn() as conn:
            rows = [dict(r) for r in conn.execute(
                "SELECT * FROM paper_outcome WHERE settled_horizon < ? AND trade_date <= ?",
                (max(horizons), as_of),
            )]
        if not rows:
            return {"settled": 0, "rows": 0}

        # 基准：执行日开盘 → 各 horizon 收盘
        with self._conn() as conn:
            bench = [dict(r) for r in conn.execute(
                "SELECT date, open, close FROM index_daily WHERE symbol=? AND date<=? ORDER BY date",
                (self.BENCHMARK, as_of),
            )]
        bench_open = {r["date"]: float(r["open"] or 0) for r in bench}
        bench_close = {r["date"]: float(r["close"] or 0) for r in bench}

        updated = 0
        with self._conn() as conn:
            for rec in rows:
                trade_date = rec["trade_date"]
                if not trade_date:
                    continue
                days = self.trading_days(trade_date, as_of)
                if not days:
                    continue
                matured = min(max(horizons), len(days))
                if matured <= int(rec["settled_horizon"] or 0):
                    continue
                last = days[matured - 1]
                with self._conn() as c2:
                    bars = c2.execute(
                        "SELECT date, high, low, close FROM stock_daily "
                        "WHERE symbol=? AND date>=? AND date<=? ORDER BY date",
                        (rec["symbol"], trade_date, last),
                    ).fetchall()
                by_date = {b["date"]: b for b in bars}
                entry = rec["entry_price"]
                if not entry or not by_date:
                    conn.execute(
                        "UPDATE paper_outcome SET settled_horizon=?, updated_at=? "
                        "WHERE signal_date=? AND source=? AND symbol=?",
                        (matured, _dt.now().isoformat(timespec="seconds"),
                         rec["signal_date"], rec["source"], rec["symbol"]),
                    )
                    continue

                fee = float(rec["fees_pct"] or 0) if rec["basis"] == "executable" else 0.0
                b_open = bench_open.get(trade_date)
                updates: dict[str, float] = {}
                for k in horizons:
                    if k > matured:
                        break
                    day = days[k - 1]
                    bar = by_date.get(day)
                    if not bar or not bar["close"]:
                        continue
                    ret = (float(bar["close"]) / entry - 1) * 100 - fee
                    updates[f"ret_{k}d"] = round(ret, 3)
                    if b_open and b_open > 0 and bench_close.get(day):
                        bret = (bench_close[day] / b_open - 1) * 100
                        updates[f"excess_{k}d"] = round(ret - bret, 3)

                def _extremes(days_slice) -> tuple[float | None, float | None]:
                    w = [by_date[d] for d in days_slice if d in by_date]
                    lows = [float(b["low"]) for b in w if b["low"]]
                    highs = [float(b["high"]) for b in w if b["high"]]
                    return (
                        round((min(lows) / entry - 1) * 100, 3) if lows else None,
                        round((max(highs) / entry - 1) * 100, 3) if highs else None,
                    )

                if matured >= 5:
                    m5, f5 = _extremes(days[:5])
                    if m5 is not None:
                        updates["mae_5d"] = m5
                    if f5 is not None:
                        updates["mfe_5d"] = f5
                if matured >= 20:
                    m20, f20 = _extremes(days[:20])
                    if m20 is not None:
                        updates["mae"] = m20
                    if f20 is not None:
                        updates["mfe"] = f20

                updates["settled_horizon"] = matured
                updates["updated_at"] = _dt.now().isoformat(timespec="seconds")
                cols = ", ".join(f"{k}=?" for k in updates)
                conn.execute(
                    f"UPDATE paper_outcome SET {cols} WHERE signal_date=? AND source=? AND symbol=?",
                    (*updates.values(), rec["signal_date"], rec["source"], rec["symbol"]),
                )
                updated += 1
            conn.commit()
        return {"settled": updated, "rows": len(rows)}

    def decisions_for(self, as_of: str) -> list[dict]:
        """某信号日的 LLM 候选决策（含名称/评分，供 seed 使用）。"""
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(
                """
                SELECT d.symbol, d.decision, d.rank, d.confidence, d.reason,
                       p.name, p.ref_close, p.score AS rule_score
                FROM candidate_decision d
                JOIN candidate_pool_run r ON r.run_id = d.run_id
                LEFT JOIN rec p ON p.as_of = r.as_of AND p.symbol = d.symbol
                WHERE r.as_of = ?
                ORDER BY CASE d.decision WHEN 'keep' THEN 0 WHEN 'watch' THEN 1 ELSE 2 END, d.rank
                """,
                (as_of,),
            )]

    def paper_outcome_stats(self, horizon: int = 5, since: str | None = None) -> dict:
        """按 source × decision 汇总多周期表现（方案 §7.5）。"""
        col = f"ret_{horizon}d"
        exc = f"excess_{horizon}d"
        where = [f"{col} IS NOT NULL"]
        params: list = []
        if since:
            where.append("signal_date >= ?")
            params.append(since)
        mae_col, mfe_col = ("mae_5d", "mfe_5d") if horizon <= 5 else ("mae", "mfe")
        sql = f"""
            SELECT source, decision, COUNT(*) n,
                   AVG({col}) avg_ret, AVG({exc}) avg_excess,
                   SUM(CASE WHEN {col} > 0 THEN 1 ELSE 0 END) wins,
                   AVG(CASE WHEN {col} > 0 THEN {col} END) avg_win,
                   AVG(CASE WHEN {col} <= 0 THEN {col} END) avg_loss,
                   AVG({mae_col}) avg_mae, AVG({mfe_col}) avg_mfe
            FROM paper_outcome WHERE {' AND '.join(where)}
            GROUP BY source, decision ORDER BY source, decision
        """
        with self._conn() as conn:
            groups = [dict(r) for r in conn.execute(sql, params)]
            fills = dict(conn.execute(
                "SELECT source, "
                "ROUND(AVG(CASE WHEN entry_status='filled' THEN 1.0 ELSE 0 END)*100, 1) "
                "FROM paper_outcome WHERE trade_date IS NOT NULL GROUP BY source"
            ).fetchall())
        out = []
        for g in groups:
            n = int(g["n"] or 0)
            wins = int(g["wins"] or 0)
            avg_win = float(g["avg_win"] or 0)
            avg_loss = float(g["avg_loss"] or 0)
            out.append({
                "source": g["source"], "decision": g["decision"], "n": n,
                "avg_ret": round(float(g["avg_ret"] or 0), 3),
                "avg_excess": round(float(g["avg_excess"] or 0), 3),
                "win_rate": round(wins / n * 100, 1) if n else 0.0,
                "avg_win": round(avg_win, 3),
                "avg_loss": round(avg_loss, 3),
                "pl_ratio": round(abs(avg_win / avg_loss), 2) if avg_loss else None,
                "avg_mae": round(float(g["avg_mae"] or 0), 3),
                "avg_mfe": round(float(g["avg_mfe"] or 0), 3),
                "fill_rate": fills.get(g["source"]),
            })
        return {"horizon": horizon, "since": since, "groups": out}

    # ── 候选池与 LLM 决策持久化 ──

    def save_candidate_pool(self, pool, trade_date: str, data_date: str | None,
                            llm_status: str = "pending", ranking=None,
                            error: str | None = None) -> int:
        """保存候选池快照 + LLM 决策。返回 run_id。"""
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO candidate_pool_run "
                "(as_of, trade_date, config_version, data_date, universe, qualified, "
                "candidate_count, truncated, filters_json, llm_model, prompt_version, "
                "llm_tokens, llm_latency_ms, llm_status, llm_error, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    pool.as_of, trade_date, pool.config_version, data_date,
                    int(pool.filters.get("before", pool.universe) or 0),   # universe = 过滤前
                    int(pool.filters.get("after", pool.universe) or 0),    # qualified = 硬过滤后（最低分之前）
                    len(pool.candidates), pool.truncated,
                    json.dumps(pool.filters, ensure_ascii=False),
                    getattr(ranking, "model_used", None) if ranking else None,
                    getattr(ranking, "prompt_version", None) if ranking else None,
                    getattr(ranking, "tokens_used", None) if ranking else None,
                    getattr(ranking, "latency_ms", None) if ranking else None,
                    llm_status, error,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
            run_id = int(cur.lastrowid)
            if ranking is not None:
                conn.executemany(
                    "INSERT OR REPLACE INTO candidate_decision "
                    "(run_id, symbol, decision, rank, confidence, evidence_json, risk_flags_json, reason) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    ranking.to_rows(run_id),
                )
            conn.commit()
        return run_id

    def latest_candidate_pool(self, as_of: str | None = None) -> dict | None:
        """最近一次（或指定日期）候选池运行 + 决策明细。"""
        with self._conn() as conn:
            if as_of:
                run = conn.execute(
                    "SELECT * FROM candidate_pool_run WHERE as_of=? ORDER BY run_id DESC LIMIT 1",
                    (as_of,),
                ).fetchone()
            else:
                run = conn.execute(
                    "SELECT * FROM candidate_pool_run ORDER BY run_id DESC LIMIT 1").fetchone()
            if not run:
                return None
            out = dict(run)
            if out.get("filters_json"):
                try:
                    out["filters"] = json.loads(out["filters_json"])
                except json.JSONDecodeError:
                    pass
            out["decisions"] = [dict(r) for r in conn.execute(
                "SELECT symbol, decision, rank, confidence, reason, risk_flags_json "
                "FROM candidate_decision WHERE run_id=? ORDER BY "
                "CASE decision WHEN 'keep' THEN 0 WHEN 'watch' THEN 1 ELSE 2 END, rank",
                (out["run_id"],),
            )]
            return out

    def decision_outcomes(self, min_date: str | None = None) -> list[dict]:
        """LLM 决策 vs 后续表现（研究用：被 reject 的股票后来怎么样）。"""
        where = "WHERE r.as_of >= ?" if min_date else ""
        params = (min_date,) if min_date else ()
        with self._conn() as conn:
            return [dict(x) for x in conn.execute(
                f"""
                SELECT r.as_of, d.symbol, d.decision, d.rank,
                       b5.close  AS close5, b10.close AS close10, b20.close AS close20,
                       p.open    AS entry_open
                FROM candidate_decision d
                JOIN candidate_pool_run r ON r.run_id = d.run_id
                LEFT JOIN stock_daily p  ON p.symbol = d.symbol
                     AND p.date = r.trade_date
                LEFT JOIN stock_daily b5  ON b5.symbol = d.symbol
                     AND b5.date = (SELECT date FROM trade_calendar
                                    WHERE is_open=1 AND date > r.as_of
                                    ORDER BY date LIMIT 1 OFFSET 4)
                LEFT JOIN stock_daily b10 ON b10.symbol = d.symbol
                     AND b10.date = (SELECT date FROM trade_calendar
                                     WHERE is_open=1 AND date > r.as_of
                                     ORDER BY date LIMIT 1 OFFSET 9)
                LEFT JOIN stock_daily b20 ON b20.symbol = d.symbol
                     AND b20.date = (SELECT date FROM trade_calendar
                                     WHERE is_open=1 AND date > r.as_of
                                     ORDER BY date LIMIT 1 OFFSET 19)
                {where}
                """,
                params,
            )]

    def open_recs(self, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM rec WHERE status='open' ORDER BY as_of DESC LIMIT ?", (limit,)
            )]
