"""每日交易计划引擎（沪深主板）。

数据口径：
- stock_daily     : baostock 后复权日线，用于信号计算（复权连续、跨除权可用）
- stock_daily_raw : baostock 不复权日线（近 90 个自然日），用于真实价位/成交判定
- index_daily     : 沪深300 等指数日线

模块：
    store    — 元数据、交易日历、行情同步、推荐台账
    signals  — 宽表特征 + 7 策略信号 + 共振打分
    planner  — 市场状态闸门、仓位/止损/目标、持仓动作
    report   — Markdown 日报
"""
