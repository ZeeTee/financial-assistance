"""A 股板块与涨跌停判定（单一事实来源）。

为什么要这个模块：板块决定涨跌幅限制，而涨跌幅限制决定了"涨停/跌停"这类
策略条件的判定阈值。仓库里原来把 10% 写死成 1.095 / 0.905，对创业板（20%）、
科创板（20%）、北交所（30%）、ST（5%）全部失真。

口径说明：
- 涨停价 = round(昨收 × (1 + 限制比例), 2)，交易所按四舍五入到分；
- 因此用"涨跌幅 + 容差"判定比用绝对价更稳：``pct >= limit - 0.2``；
- 后复权序列是"真实价 × 乘性因子"，日内因子恒定，所以**涨跌幅完全等价**，
  本模块的判定在 hfq 与 raw 两个口径下都能用。
"""

from __future__ import annotations

MAIN_PREFIXES = ("600", "601", "603", "605", "000", "001", "002", "003")
GEM_PREFIXES = ("300", "301", "302")
STAR_PREFIXES = ("688", "689")
BSE_PREFIXES = ("430", "920", "83", "87", "88")

BOARD_LABELS = {
    "main": "主板",
    "gem": "创业板",
    "star": "科创板",
    "bse": "北交所",
    "unknown": "未知",
}

# 各板块的涨跌幅比例（不含 ST / 新股特殊规则）
LIMIT_BY_BOARD = {"main": 0.10, "gem": 0.20, "star": 0.20, "bse": 0.30}
ST_LIMIT = 0.05
DEFAULT_LIMIT = 0.10

# 涨跌幅判定容差（百分点）：覆盖交易所四舍五入到分带来的误差
LIMIT_TOLERANCE_PCT = 0.2


def board_of(symbol: str) -> str:
    """6 位代码 → 板块 key（main/gem/star/bse/unknown）。"""
    s = (symbol or "").strip()
    if s.startswith(STAR_PREFIXES):
        return "star"
    if s.startswith(GEM_PREFIXES):
        return "gem"
    if s.startswith(MAIN_PREFIXES):
        return "main"
    if s.startswith(BSE_PREFIXES):
        return "bse"
    return "unknown"


def board_label(symbol: str) -> str:
    """6 位代码 → 中文板块名（写进 stock_meta.board）。"""
    return BOARD_LABELS[board_of(symbol)]


def is_main_board(symbol: str) -> bool:
    """沪深主板：沪市 600/601/603/605，深市 000/001/002/003。"""
    return board_of(symbol) == "main"


def is_st_name(name: str | None) -> bool:
    """名称里带 ST / *ST / 退（退市整理期）都算风险警示。"""
    if not name:
        return False
    up = str(name).upper()
    return "ST" in up or "退" in str(name)


def limit_pct(symbol: str, name: str | None = None) -> float:
    """该股票当日的涨跌幅限制比例。ST 优先于板块。"""
    if is_st_name(name):
        return ST_LIMIT
    return LIMIT_BY_BOARD.get(board_of(symbol), DEFAULT_LIMIT)


# ── 股票池配置 ──
# BOARDS=main（默认，只做沪深主板）| main+gem（加创业板）| all（含科创/北交所）
BOARD_SETS = {
    "main": ("main",),
    "main+gem": ("main", "gem"),
    "all": ("main", "gem", "star", "bse"),
}


def boards_set(cfg: str | None) -> tuple[str, ...]:
    """把 ``BOARDS`` 配置解析成板块集合；未知取值按 main 处理。"""
    return BOARD_SETS.get((cfg or "main").strip().lower(), BOARD_SETS["main"])


def in_boards(symbol: str, cfg: str | None = "main") -> bool:
    return board_of(symbol) in boards_set(cfg)


def limit_up_price(prev_close: float, symbol: str, name: str | None = None) -> float:
    return round(prev_close * (1 + limit_pct(symbol, name)), 2)


def limit_down_price(prev_close: float, symbol: str, name: str | None = None) -> float:
    return round(prev_close * (1 - limit_pct(symbol, name)), 2)


def _pct(prev_close: float, close: float) -> float:
    if not prev_close:
        return 0.0
    return (close / prev_close - 1.0) * 100.0


def is_limit_up(prev_close: float, close: float, symbol: str, name: str | None = None) -> bool:
    """按涨跌幅判定涨停（对 hfq / raw 均适用）。"""
    limit = limit_pct(symbol, name) * 100.0
    return _pct(prev_close, close) >= limit - LIMIT_TOLERANCE_PCT


def is_limit_down(prev_close: float, close: float, symbol: str, name: str | None = None) -> bool:
    limit = limit_pct(symbol, name) * 100.0
    return _pct(prev_close, close) <= -(limit - LIMIT_TOLERANCE_PCT)


def is_one_word_board(open_: float, high: float, low: float, prev_close: float,
                      symbol: str, name: str | None = None) -> bool:
    """一字板：开盘即涨停且全天没有波动，买不到 / 卖不掉。"""
    if not (open_ == high == low):
        return False
    return is_limit_up(prev_close, open_, symbol, name)
