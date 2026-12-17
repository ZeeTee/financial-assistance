"""策略管理与组合优化（任务书 §3–§15）。

模块：
- core        统一接口 / 信号结构 / 状态机 / 注册中心 / 参数版本
- builtin     研究用策略（带参数，生产不加载）
- analytics   IC / RankIC / 分位 / 重叠 / 组合指标
- experiments 实验管理与四层贡献
- parameter_search / validation / report
"""

from .core import (  # noqa: F401
    ACTIVE, ALL_STATUSES, ARCHIVED, DRAFT, DISABLED, EXPERIMENTAL, PAPER,
    ALLOWED_TRANSITIONS, BaseStrategy, IllegalTransition, SignalStrategyAdapter,
    StrategyRegistry, StrategySignal, adapt_all_signals,
)
