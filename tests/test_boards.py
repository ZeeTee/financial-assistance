"""板块与涨跌停规则测试（纯逻辑，不依赖网络）。"""

import pytest

from sequoia_x.core import boards


@pytest.mark.parametrize(
    "symbol,expected",
    [
        ("600000", "main"),
        ("601318", "main"),
        ("603259", "main"),
        ("605117", "main"),
        ("000001", "main"),
        ("001979", "main"),
        ("002415", "main"),  # 原中小板，已并入深市主板
        ("003816", "main"),
        ("300750", "gem"),
        ("301236", "gem"),
        ("302132", "gem"),
        ("688981", "star"),
        ("689009", "star"),
        ("430047", "bse"),
        ("920001", "bse"),
        ("", "unknown"),
        ("999999", "unknown"),
    ],
)
def test_board_of(symbol: str, expected: str) -> None:
    assert boards.board_of(symbol) == expected


def test_board_label() -> None:
    assert boards.board_label("600000") == "主板"
    assert boards.board_label("688981") == "科创板"


def test_limit_pct_by_board() -> None:
    assert boards.limit_pct("600000") == pytest.approx(0.10)
    assert boards.limit_pct("300750") == pytest.approx(0.20)
    assert boards.limit_pct("688981") == pytest.approx(0.20)


def test_st_overrides_board() -> None:
    assert boards.limit_pct("600000", "ST浦发") == pytest.approx(0.05)
    assert boards.limit_pct("600000", "*ST浦发") == pytest.approx(0.05)
    assert boards.limit_pct("300750", "ST宁德") == pytest.approx(0.05)
    # 退市整理期同样按风险警示处理
    assert boards.limit_pct("600001", "退市钢联") == pytest.approx(0.05)


def test_is_st_name() -> None:
    assert boards.is_st_name("ST海航") is True
    assert boards.is_st_name("*ST基础") is True
    assert boards.is_st_name("退市中新") is True
    assert boards.is_st_name("浦发银行") is False
    assert boards.is_st_name(None) is False
    assert boards.is_st_name("") is False


def test_limit_prices_round_to_cent() -> None:
    assert boards.limit_up_price(10.00, "600000") == 11.00
    assert boards.limit_down_price(10.00, "600000") == 9.00
    # 创业板 20%
    assert boards.limit_up_price(10.00, "300750") == 12.00
    # 交易所四舍五入到分
    assert boards.limit_up_price(7.77, "600000") == round(7.77 * 1.10, 2)


def test_is_limit_up_uses_pct_not_price() -> None:
    # 沪深主板 10%：9.99 → 10.99 是涨停（+10.01%）
    assert boards.is_limit_up(9.99, 10.99, "600000") is True
    # 创业板 20% 的 10.99 不算涨停
    assert boards.is_limit_up(9.99, 10.99, "300750") is False
    # ST 5%
    assert boards.is_limit_up(10.00, 10.50, "600000", "ST浦发") is True
    assert boards.is_limit_up(10.00, 10.50, "600000") is False
    # 未涨停
    assert boards.is_limit_up(10.00, 10.90, "600000") is False


def test_is_limit_down() -> None:
    assert boards.is_limit_down(10.00, 9.00, "600000") is True
    assert boards.is_limit_down(10.00, 9.10, "600000") is False
    assert boards.is_limit_down(10.00, 8.00, "300750") is True
    assert boards.is_limit_down(10.00, 9.50, "600000", "ST浦发") is True


def test_is_one_word_board() -> None:
    # 一字涨停：开=高=低=涨停价
    assert boards.is_one_word_board(11.0, 11.0, 11.0, 10.0, "600000") is True
    # 涨停但盘中有波动 → 不是一字板
    assert boards.is_one_word_board(11.0, 11.0, 10.8, 10.0, "600000") is False
    # 平盘无波动但不是涨停
    assert boards.is_one_word_board(10.0, 10.0, 10.0, 10.0, "600000") is False


def test_boards_set_and_in_boards() -> None:
    assert boards.boards_set("main") == ("main",)
    assert boards.boards_set("main+gem") == ("main", "gem")
    assert boards.boards_set(None) == ("main",)
    assert boards.boards_set("不存在的配置") == ("main",)

    assert boards.in_boards("600000", "main") is True
    assert boards.in_boards("300750", "main") is False
    assert boards.in_boards("300750", "main+gem") is True
    assert boards.in_boards("688981", "main+gem") is False
    assert boards.in_boards("688981", "all") is True
