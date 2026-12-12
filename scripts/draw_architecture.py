#!/usr/bin/env python3
"""把分层架构图渲染成 PNG（docs/architecture.png）。

用法：.venv/bin/python scripts/draw_architecture.py
依赖：matplotlib + pillow；中文字体用系统里的 NotoSansSC。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FONT_CANDIDATES = [
    "/root/dshworkspace/ai-news-daily/assets/fonts/NotoSansSC.ttf",
    "/root/dshworkspace/toutiao-publisher/.runtime/root/usr/share/fonts/google-noto-cjk/NotoSansCJKsc-Regular.otf",
]
FONT_PATH = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
if FONT_PATH is None:
    raise SystemExit("找不到中文字体")

FP = FontProperties(fname=FONT_PATH)


def fp(size: float, weight: str = "normal") -> FontProperties:
    f = FontProperties(fname=FONT_PATH)
    f.set_size(size)
    if weight == "bold":
        f.set_weight("bold")
    return f


# 配色（浅色底 + 深色边）
C = {
    "src": ("#E8F1FB", "#2B6CB0"),
    "collect": ("#E9F7EF", "#2F855A"),
    "store": ("#FFF7E6", "#B7791F"),
    "compute": ("#F3E8FF", "#6B46C1"),
    "bt": ("#FDE8E8", "#C53030"),
    "out": ("#E6FFFA", "#2C7A7B"),
    "chip": ("#FFFFFF", "#9AA5B1"),
}


def box(ax, x, y, w, h, title, lines=(), kind="chip", title_size=13, line_size=10.5):
    face, edge = C[kind]
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.6",
        linewidth=1.6, edgecolor=edge, facecolor=face, zorder=2))
    cx = x + w / 2
    if lines:
        ax.text(cx, y + h - 1.0, title, ha="center", va="top",
                fontproperties=fp(title_size, "bold"), color=edge, zorder=3)
        body = "\n".join(lines)
        ax.text(cx, y + h - 4.6, body, ha="center", va="top",
                fontproperties=fp(line_size), color="#333", zorder=3, linespacing=1.5)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center",
                fontproperties=fp(title_size, "bold"), color=edge, zorder=3)


def arrow(ax, x1, y1, x2, y2, color="#556"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
        linewidth=1.8, color=color, zorder=1))


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 11.5), dpi=150)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # 标题
    ax.text(50, 99, "Sequoia-X · A 股持股推荐系统架构", ha="center", va="top",
            fontproperties=fp(22, "bold"), color="#1A202C")
    ax.text(50, 96.0, "量化规则算数 · LLM 解释取舍 · 回测与实盘共用 generate_plan()",
            ha="center", va="top", fontproperties=fp(12), color="#666")

    # ── 层 1：数据源 ──
    box(ax, 4, 85, 28, 9, "新浪", ["后复权日线（主数据）", "stock_zh_a_hist_sina"], "src")
    box(ax, 36, 85, 28, 9, "baostock", ["交易日历 / 元数据 / 沪深300", "（小请求，未被风控）"], "src")
    box(ax, 68, 85, 28, 9, "东财数据中心", ["龙虎榜 / 两融 / 大宗 / 公告", "datacenter-web API"], "src")

    # ── 层 2：采集层 ──
    box(ax, 4, 72, 92, 9, "采集层  scripts/",
        ["seed_data.py 初始化 · fetch_history.py 全量回填 · nightly.sh 夜间编排",
         "analyze_lhb.py / analyze_margin.py 因子研究回填"], "collect")

    # ── 层 3：存储层 ──
    box(ax, 4, 53, 92, 15, "存储层  SQLite  data/sequoia_v2.db", [], "store")
    chips = [
        ("行情", "stock_daily 1252万\nindex / calendar / meta"),
        ("特征", "features 1.5万\n每日每票 33 列"),
        ("资金面", "margin 281万\nlhb 5.2万"),
        ("台账", "rec\nrec_settlement"),
        ("LLM", "llm_plan / llm_review\npaper_tracking"),
        ("回测", "bt_run / plan\ntrade / equity"),
    ]
    cw = 14.2
    for i, (t, body) in enumerate(chips):
        x = 6 + i * (cw + 1.0)
        box(ax, x, 55.5, cw, 9, t, body.split("\n"), "chip", title_size=11.5, line_size=9)
    ax.text(50, 54.2, "横切：Store（读写/同步/幂等） · core/boards.py（板块与涨跌停唯一事实来源）",
            ha="center", va="center", fontproperties=fp(9.5), color="#8a6d1f")

    # ── 层 4：计算层 ──
    box(ax, 4, 26, 92, 23, "计算层  sequoia_x/", [], "compute")
    box(ax, 6, 39.5, 20, 6.5, "signals.py", ["8 信号 · 宽表向量化"], "chip", 11.5, 9)
    box(ax, 29, 39.5, 20, 6.5, "features.py", ["33 列特征（LLM 食材）"], "chip", 11.5, 9)
    box(ax, 52, 39.5, 20, 6.5, "scoring.py", ["打分选股 ≥1.0 前8"], "chip", 11.5, 9)
    box(ax, 75, 39.5, 19, 6.5, "regime+sizing", ["闸门 / ATR 定仓"], "chip", 11.5, 9)
    arrow(ax, 26, 42.7, 29, 42.7)
    arrow(ax, 49, 42.7, 52, 42.7)
    arrow(ax, 72, 42.7, 75, 42.7)
    box(ax, 6, 30.5, 43, 6.5, "planner.generate_plan()", ["回测与实盘唯一共用入口"], "chip", 12, 9.5)
    box(ax, 52, 30.5, 42, 6.5, "llm_strategy.py", ["Prompt→LLM→JSON→校验（数值以 Python 为准）"], "chip", 12, 9.5)
    arrow(ax, 27, 39.5, 27, 37)
    arrow(ax, 73, 39.5, 73, 37)

    # ── 层 5：回测 / 输出 ──
    box(ax, 4, 4, 44, 18, "回测层  backtest/",
        ["fills.py 成交模型（T+1/一字板/限价）",
         "simulator.py 逐日推进模拟器",
         "metrics.py 收益/回撤/归因",
         "run.py CLI · verify_backtest.py 四项自检"], "bt", 13, 10)
    box(ax, 52, 4, 44, 18, "输出层",
        ["report.py Markdown 日报 · notify 飞书推送",
         "web/app.py FastAPI 14 端点",
         "web/static 7-tab 看板（ECharts）",
         "反向代理 /tools/sequoia-x/app/"], "out", 13, 10)

    # 层间箭头
    arrow(ax, 50, 85, 50, 81)
    arrow(ax, 50, 72, 50, 68)
    arrow(ax, 50, 53, 50, 49)
    arrow(ax, 26, 26, 26, 22)
    arrow(ax, 74, 26, 74, 22)

    # 页脚
    ax.text(50, 1.5, "每日 01:00 nightly.sh：同步→特征→规则策略→LLM 增强→台账→复盘→滚动回测",
            ha="center", va="center", fontproperties=fp(10), color="#888")

    out = ROOT / "docs" / "architecture.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out} ({out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
