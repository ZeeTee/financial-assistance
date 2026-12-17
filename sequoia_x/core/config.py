"""配置管理模块：通过 pydantic-settings 从环境变量或 .env 文件加载系统配置。"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    db_path: str = "data/sequoia_v2.db"
    start_date: str = "2024-01-01"
    feishu_webhook_url: str  # 必填字段，缺失时抛出 ValidationError
    strategy_webhooks: dict[str, str] = {}

    # 股票池：main（默认，沪深主板）| main+gem | all
    boards: str = "main"
    # 单笔账户风险占净值比例（风险预算法）
    risk_per_trade: float = 0.005
    # 单票 / 单行业权重上限
    max_single_weight: float = 0.15
    max_stop_pct: float = 0.15  # 止损上限（ATR动态计算，此为上限）
    max_industry_weight: float = 0.35
    # 最多同时持仓数
    max_positions: int = 8
    # 入选最低分（scoring 的 score）
    entry_min_score: float = 1.0
    # 回测/实盘初始资金
    initial_cash: float = 100_000.0
    # ── 策略基线（阶段 0：基线冻结）──
    # 策略权重覆盖（JSON: {"rps": 1.2, "turtle": 0.8}）；空=使用注册表默认权重。
    # 仅实验/权重实验使用；生产默认留空，避免影响既有口径。
    strategy_weights: str = ""
    # 线上实际启用的信号集合 = 注册表全部信号 − disabled_strategies。
    #
    # 默认值对应历史 3 年回测验证过的基线（bt_run #25, v1_3y, +13.48%），
    # 即 6 个原始信号：rps / turtle / ma_volume / htf / shakeout / uptrend_ld。
    # 其余 10 个信号保留在注册表里供研究，但未经验证前不参与正式推荐
    # （2026 回测：industry_momentum + breakout_60 隔离回测为负；新增 8 个信号尚无回测记录）。
    #
    # 想启用实验信号做研究：在 .env 设置 DISABLED_STRATEGIES=""（全开）或指定名单，
    # 并把 CONFIG_VERSION 改成新版本号，保证实验可追溯。
    disabled_strategies: str = (
        "industry_momentum,breakout_60,macd_cross,boll_squeeze,vol_price_div,"
        "rsi_bounce,kdj_cross,obv_trend,gap_up,mean_revert"
    )
    # 策略配置版本：任何影响选股/风控的改动都要改它，并写入每次运行记录
    # v1.1：市场闸门改为 warn（只提示不拦截）
    config_version: str = "baseline-v1.1"
    # ── 市场闸门模式 ──
    # block = 闸门直接限制总仓位（deep_bear 0% = 强制空仓，历史基线口径）
    # warn  = 闸门只提示不拦截，敞口交给 sizing 的风险预算（当前实盘口径）
    # 复现历史回测：MARKET_GATE_MODE=block
    market_gate_mode: str = "warn"
    # warn 模式下的常规仓位上限：闸门低于此值时抬到该值，高于它时不变
    # （默认 80% = bull 档位的上限，避免把正常档位也放大）
    market_gate_warn_exposure_pct: float = 80.0
    # ── LLM 二次筛选（阶段 1）──
    # LLM 不生成订单，只对统一候选池输出 keep/watch/reject；Python 用 sizing 重新生成计划
    llm_ranking_enabled: bool = True
    llm_candidate_limit: int = 25      # 送入 LLM 的候选池大小
    llm_keep_limit: int = 8            # 最终计划最多采纳多少个 keep
    llm_timeout_seconds: float = 45.0
    # LLM 失败（超时/非法输出）时是否回退到纯规则策略
    llm_fail_open_to_rule: bool = True
    llm_prompt_version: str = "rank-v1"
    # 每交易日最多新开仓数量（0=不限）
    max_new_per_day: int = 0
    # 同一标的清仓后的再买入冷却（交易日）
    reentry_cooldown_days: int = 0
    # 2R 减半止盈：比例与分批
    partial_exit_r: float = 2.0
    partial_exit_fraction: float = 0.0
    # 移动止损：最高收盘 - k × 入场 ATR（0=不启用）
    # 实测：2×ATR 移动止损会把到期 +12.5% 的赢家砍在 +2.1%，默认关闭
    trailing_atr_mult: float = 0.0
    # 2R 减半后是否把剩余仓位止损上移到成本（保本，但容易砍掉大行情）
    partial_breakeven: bool = True
    # 成本闸门：预期收益（2R）至少是往返成本的 N 倍（0=不启用）
    min_profit_cost_ratio: float = 0.0

    # 交易成本（单边）：佣金 + 滑点
    commission: float = 0.00025
    # A 股单笔最低佣金 5 元（小资金时实际费率更高）
    min_commission: float = 5.0
    slippage: float = 0.001
    stamp_tax: float = 0.0005

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # <--- 加上这一行！让 Pydantic 放行未定义的变量
    )

    @classmethod
    def settings_customise_sources(cls, settings_cls, **kwargs):  # type: ignore[override]
        """扩展配置源，支持从环境变量中扫描 STRATEGY_WEBHOOK_ 前缀的键。"""
        from pydantic_settings import EnvSettingsSource
        import os

        sources = super().settings_customise_sources(settings_cls, **kwargs)

        # 扫描环境变量，将 STRATEGY_WEBHOOK_<KEY> 收集到 strategy_webhooks
        prefix = "STRATEGY_WEBHOOK_"
        webhooks: dict[str, str] = {}
        for key, value in os.environ.items():
            if key.upper().startswith(prefix):
                strategy_key = key[len(prefix):].lower()
                webhooks[strategy_key] = value

        # 注入到初始化数据中（通过 init_kwargs source）
        if webhooks:
            original_init = kwargs.get("init_settings")
            # 直接在 env 层注入，通过 model_post_init 处理
            os.environ.setdefault("_STRATEGY_WEBHOOKS_PARSED", "1")
            # 存储解析结果供 model_validator 使用
            cls._parsed_strategy_webhooks = webhooks

        return sources

    def model_post_init(self, __context: object) -> None:
        """初始化后合并 STRATEGY_WEBHOOK_ 前缀的环境变量到 strategy_webhooks。"""
        import os

        prefix = "STRATEGY_WEBHOOK_"
        webhooks: dict[str, str] = dict(self.strategy_webhooks)
        for key, value in os.environ.items():
            if key.upper().startswith(prefix):
                strategy_key = key[len(prefix):].lower()
                webhooks[strategy_key] = value

        # 使用 object.__setattr__ 绕过 pydantic 的不可变保护
        object.__setattr__(self, "strategy_webhooks", webhooks)

    def get_webhook_url(self, webhook_key: str) -> str:
        """
        根据 webhook_key 返回对应的 Webhook URL。

        优先从 strategy_webhooks 查找，找不到则 fallback 到 feishu_webhook_url。

        Args:
            webhook_key: 策略标识，如 'ma_volume'、'breakout'。

        Returns:
            对应的 Webhook URL 字符串。
        """
        return self.strategy_webhooks.get(webhook_key.lower(), self.feishu_webhook_url)


_settings: Settings | None = None


def get_settings() -> Settings:
    """返回全局 Settings 单例。

    首次调用时从环境变量或 .env 文件加载配置。
    若必填字段（feishu_webhook_url）缺失，抛出 pydantic_core.ValidationError。

    Returns:
        Settings: 全局唯一的配置实例。

    Raises:
        pydantic_core.ValidationError: 当必填字段缺失或字段类型不匹配时抛出。
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
