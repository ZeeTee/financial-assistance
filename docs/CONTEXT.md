# 项目上下文压缩包（供新会话快速恢复）

> 生成于 2026-12-12，commit `8212a9a`，分支 `main`。需要完整细节时读 [full-documentation.md](full-documentation.md)。

## 0. 一句话

**Sequoia-X**：沪深主板 A 股推荐系统，每日 01:00 自动出"买/卖/持有"策略，20:30 收盘结算，晚间复盘并更新看板。
**LLM 是候选股分析员，不是交易执行者**：只在统一候选池里做 keep/watch/reject，所有价格/仓位由 Python 算。
规则组 A 与 LLM 增强组 B 双轨并行，供影子对比。

> 优化方案原文：`docs/optimization-plan.md`（15 节 + 附录）。已实施阶段 0（基线冻结）+ 阶段 1（LLM 二次筛选）。

## 1. 架构图

![架构图](architecture.png)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              数据源（外网）                                    │
│   新浪（后复权日线）  baostock（日历/元数据/沪深300）  东财数据中心（龙虎榜/两融）│
└───────────┬───────────────────────┬────────────────────────────┬─────────────┘
            │                       │                            │
            ▼                       ▼                            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        采集层 scripts/                                        │
│  seed_data.py（初始化）  fetch_history.py（全量回填）  nightly.sh（夜间编排）   │
│  analyze_lhb.py / analyze_margin.py（因子研究回填）                            │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                    存储层 SQLite  data/sequoia_v2.db                          │
│                                                                              │
│  行情      stock_daily 1252万 · index_daily · trade_calendar · stock_meta      │
│  特征      features 1.5万（每日每票 33 列）                                     │
│  资金面    margin 281万 · lhb 5.2万                                            │
│  台账      rec · rec_settlement                                               │
│  LLM       llm_plan · llm_review · paper_tracking                             │
│  回测      bt_run 26 · bt_plan · bt_trade · bt_equity                         │
│                                                                              │
│  横切：Store（读写/同步/幂等）· core/boards.py（板块与涨跌停唯一事实来源）      │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                       计算层 sequoia_x/                                       │
│                                                                              │
│  signals.py   宽表向量化，8 个信号（turtle/ma_volume/rps/htf/shakeout/        │
│               uptrend_ld + industry_momentum/breakout_60 默认关闭）            │
│       ↓                                                                      │
│  features.py  信号 + 资金面 + 市场状态 → 33 列特征（LLM 的"食材"）              │
│       ↓                                                                      │
│  scoring.py   加权打分 + 加分/减分 → 选股（≥1.0 分，前 8，同行业≤2）           │
│  regime.py    市场闸门（bull 80% / weak_bull 50% / bear 30% / deep_bear 0%）  │
│  sizing.py    ATR 止损 + 风险预算定仓（单票≤15%）                              │
│       ↓                                                                      │
│  planner.py   generate_plan()  ← 回测与实盘唯一共用入口                        │
│       ↓                                                                      │
│  llm_strategy.py  Prompt → LLM → JSON → 校验层（数值以 Python 为准）           │
└───────────┬──────────────────────────────────────────────┬───────────────────┘
            ▼                                              ▼
┌───────────────────────────────┐          ┌──────────────────────────────────┐
│   回测层 backtest/             │          │   输出层                          │
│ fills.py     成交模型          │          │ report.py   Markdown 日报         │
│ simulator.py 逐日推进模拟器    │          │ notify/feishu.py  推送            │
│ metrics.py   收益/回撤/归因    │          │ web/app.py  FastAPI 14 端点       │
│ run.py       CLI 入口          │          │ web/static/index.html  7-tab 看板 │
│ verify_backtest.py 四项自检    │          │ 反向代理 /tools/sequoia-x/app/    │
└───────────────────────────────┘          └──────────────────────────────────┘
```

## 2. 每日时序

```
01:00  cron → nightly.sh
       │
       ├─ daily.py
       │    ① 交易日判断（非交易日 exit 0）
       │    ② 增量同步（新浪逐票补齐，3 次重试 + 降级标注）
       │    ③ 特征计算（复用一次，~10s）
       │    ④ 规则策略 generate_plan(positions=未平仓) → plan.json + rec 台账
       │    ⑤ LLM 策略 → llm_plan 表（失败则自动降级）
       │    ⑥ paper_tracking 记录 buy 决策（rule / llm 两套）
       │    ⑦ 持仓审查（hold/reduce/close）→ LLM 增强 → 飞书推送
       │    ⑦ 台账结算 5/10/20 日  → 飞书推送
       │
       ├─ evening_review.py（复盘上一交易日已执行的计划）
       │    ① 默认按「最近已收盘交易日」= 执行日 找计划，as_of 取其前一交易日
       │    ② 拉 T+1 实际行情，按开盘价判定成交
       │    ③ 只对成交单算收益（close/open），按 source 分开写回
       │    ④ 纸上跟踪：seed + settle 多周期（paper_outcome，T+1/5/10/20）
       │    ⑤ LLM 归因 → llm_review 表
       │
       └─ 滚动回测（近 3 个月，~5 分钟）→ bt_* 表 → 看板

20:30  cron → close_settle.sh（当天收盘后）
       ① 先探测 3 只票确认数据源已发布，再同步当天行情（覆盖率 <90% 告警）② 台账结算 ③ 复盘当天执行（不调 LLM）
       ④ 纸上组合逐日盈亏 → daily_pnl ⑤ 飞书「收盘播报」（每天推，空仓也推）
       与 01:00 互斥（flock）；写库幂等，01:00 用完整数据覆盖

收益计算时点：
- 当日就能看到（20:30）：止损/止盈状态、推荐 5/10/20 日结算、当日成交收益、逐日盯市
- 次日 01:00 修正：同一批数字用完整行情重算；LLM 归因只在这一批做
- 周五的收益周五 20:30 就有；周六日两个任务都直接退出
```

## 3. 模块职责速查

| 路径 | 职责 | 关键点 |
|---|---|---|
| `core/boards.py` | 板块判定、涨跌停幅度 | 按 pct 判定，不硬编码 1.095 |
| `core/config.py` | Settings 全部可调参数 | `.env` 驱动 |
| `recommend/store.py` | SQLite 读写、增量同步 | 唯一键保证重跑幂等 |
| `recommend/signals.py` | 8 信号宽表计算 | 只用 `date <= as_of` |
| `recommend/features.py` | 33 列特征 | `turnover_amt` 是成交额不是市值 |
| `recommend/scoring.py` | 打分选股 | 权重见文档 §4.3 |
| `recommend/regime.py` | 市场闸门 + 宽度 | 空仓时宽度不加分 |
| `recommend/sizing.py` | 止损/目标/仓位 | 单票≤15%，<5% 丢弃 |
| `recommend/planner.py` | `build_candidate_pool()` | **规则与 LLM 共用的唯一候选池入口**（limit=0 完整 / >0 截断） |
| `recommend/planner.py` | `generate_plan()` | 规则策略（回测/实盘共用） |
| `recommend/planner.py` | `generate_llm_enhanced_plan()` | 用 LLM keep 结果 + Python sizing 生成计划 |
| `recommend/planner.py` | `review_positions()` | 持仓审查（hold/reduce/close） |
| `recommend/store.py` | `compute_daily_pnl()` | 纸上组合逐日盯市（daily_pnl） |
| `recommend/store.py` | `seed_paper_outcomes()` / `settle_paper_outcomes()` | 多周期跟踪（paper_outcome，rule 可执行 + llm 信号研究） |
| `recommend/store.py` | `paper_outcome_stats()` | 按 source×decision 归因（keep vs reject） |
| `recommend/factor_analytics.py` | `scan_signal_outcomes()` / `calculate_factor_stats()` | 历史信号回扫 + 因子统计（位掩码分组，只用成熟样本） |
| `recommend/research.py` | `analyze_factor_performance()` / `validate_hypotheses()` | LLM 提≤3条可验证假设，Python 校验编号 |
| `recommend/oos.py` | `run_test()` / `validate_pending()` / `build_report()` | 预注册 IS/OOS 验证 + 样本外评估 + 上线建议（不改配置） |
| `strategy/core.py` | `StrategyRegistry` / `bootstrap_registry` | 策略统一接口/状态机/参数版本（生产仍读 settings） |
| `strategy/experiments.py` | `ExperimentManager` / `ExperimentRunner` | 四类实验 + 四层贡献（复用 Simulator） |
| `strategy/parameter_search.py` / `validation.py` / `report.py` | 参数网格 / IS-OOS 切分 / Markdown 报告 |
| `strategy/score_factors.py` | `compute_score_factor_stats()` | 评分加减分项逐项验证（分桶+规则 lift） |
| `recommend/llm_ranker.py` | `LLMRanker.rank_candidates()` | **LLM 二次筛选**：keep/watch/reject + evidence + 受控 risk_flags |
| `recommend/llm_strategy.py` | 复盘 / 持仓审查 | 旧 generate_plan 保留但 daily.py 已不用 |
| `backtest/*` | 模拟器与自检 | T+1、一字板、停牌前向填充 |
| `web/*` | 看板与 API | 14 端点、7 tab |
| `daily.py` / `scripts/evening_review.py` | 晨间/晚间入口 | cron 注入 `.env` + key |

## 4. 当前默认值

```
股票池   沪深主板（main），ST 参与交易但仓位受限
初始资金 100,000        单票上限 15%      最多持仓 8
每笔风险 0.5%          止损 2×ATR（4%~8%）目标 2R/3R
成本     佣金 0.025% · 印花税 0.05% · 滑点 0.1% · 最低佣金 5 元
闸门     MARKET_GATE_MODE=warn（默认，只提示不拦截）/ block（历史口径，deep_bear 强制空仓）
         warn 上限 MARKET_GATE_WARN_EXPOSURE_PCT=80（不低于闸门建议值，也不放大 bull）
信号     默认启用 = 6 个基线信号（rps/turtle/ma_volume/htf/shakeout/uptrend_ld，bt_run #25 验证过）
         其余 10 个注册但默认关闭（DISABLED_STRATEGIES）；CONFIG_VERSION=baseline-v1.0
LLM      二次筛选：LLM_RANKING_ENABLED=true, CANDIDATE_LIMIT=25, KEEP_LIMIT=8, 超时 45s，失败回退规则
LLM      deepseek-v4.1-flash-1017 @ token-plan.maas.qianwenaiapi.com
```

## 5. 已验证结论（别再重复试）

| 假设 | 结果 |
|---|---|
| 行业动量、60 日突破作为新信号 | ❌ 隔离回测为负 −3.4k ~ −7.9k，默认关闭 |
| 2R 减半止盈 + 移动止损 | ❌ 把 +12.5% 的赢家砍成 +2.1% |
| 提高入选门槛（min_score 2.0） | ⚠️ 参数孤岛：2.0→+6.0%，1.8→−3.3%，2.2→−5.2% |
| 龙虎榜"净买额/流通市值" | ❌ 信息全在隔夜跳空，开盘买入后排序反转 |
| 融资余额 5 日变化率 | ❌ 134.8 万事件，Q5−Q1 的 T+1 超额 −0.01% |
| 三年整体（2023-12~2026-12） | +13.48%，年化 4.31%，回撤 −22.53%，超额 −1.20% |
| 2026 年内 | +17.29% vs 沪深300 −15.34%，靠低仓位躲跌 |

| 闸门 warn（只提示） | ⚠️ 2026-12 使用者要求：deep_bear 也出单（实测 8 笔 / 70.9% 敞口）。
  历史 3 年基线是 block 口径，两者不可直接比较；复现旧结果需 MARKET_GATE_MODE=block |
| LLM 作为交易单生成器 | ❌ 会让模型输出价格/仓位，违背职责边界；已改为二次筛选 |
| LLM 二次筛选（rank-v2） | ✅ 实测 25 只候选 → keep 8 / watch 13 / reject 4，能识别「信号同源」，置信度随数据缺失下调 |
| max_tokens=4096 的 25 只候选 | ❌ `finish_reason=length` 输出截断 → 非法 JSON；需 8192 + 要求精简 |
| 自由文本风险标签 | ⚠️ 模型不按枚举写，需中文别名映射回受控词表（`RISK_FLAG_ALIASES`） |

**核心判断**：现有信号体系是"低 Beta 筛选器"，不是稳定 alpha。

## 6. 运行与部署

```bash
# 出策略 / 复盘 / 回测
.venv/bin/python daily.py --as-of 2026-12-08
.venv/bin/python scripts/evening_review.py --date 2026-12-08
.venv/bin/python -m sequoia_x.backtest.run --start 2023-12-01 --end 2026-12-08 \
    --initial-cash 100000 --name test

# 测试（100 个）
PYTHONPATH=/root/Financial-assistant/.tmp .venv/bin/python -m pytest -q -p hyp_local_profile

# 看板
pm2 start .venv/bin/uvicorn --name sequoia-dashboard --interpreter none -- \
    sequoia_x.web.app:app --host 127.0.0.1 --port 8787

# 已部署
crontab: 0 1 * * * /bin/bash .../scripts/nightly.sh
工具箱:  http://127.0.0.1:8080/tools/sequoia-x/app/
```

## 7. 待办

- [ ] 产品口径改成"候选池 + 依据"，去掉收益暗示（LLM 的 thesis 已经在做这件事）
- [ ] 30 个交易日后核对 `paper_tracking` 的 rule vs llm 对比，决定 LLM 去留
- [ ] 飞书 webhook 仍是占位符
- [ ] 若继续找 alpha：方向应是"事件驱动 + 可成交时点"，而非再堆资金面因子

## 8. 易踩坑

1. **计划文件按 `trade_date` 命名**，复盘要用 `next_trading_day(as_of)` 找，代码已处理但改逻辑时别破坏。
2. **`paper_tracking` 必须按 `source` 区分**，否则 rule 与 llm 互相覆盖。
3. **后复权价是虚拟价**（茅台 11756），但 pct 类规则精确，别用价格绝对值做跨股比较。
4. **`turnover_amt` 是成交额**，不是流通市值。
5. **baostock 已被风控拉黑**，日线只能走新浪；指数/日历可继续用 baostock 小请求。
6. **cron 不加载 `.bashrc`**，`nightly.sh` 必须显式 source `.env` 并注入 API key。
7. **`build_candidate_pool(limit=None)` = 用配置默认 25，`limit=0` = 不截断**。规则路径必须传 0，否则被悄悄截到 25 只。
8. **快照里没有 `atr14_pct/vol_ratio/turnover_amt`**（只有 atr14/volume/turnover），`to_payload()` 现算；否则给 LLM 发全 None。
9. **新浪日 K 线 15:30 还没发布**，收盘结算必须排在 20:30；脚本会先探测 3 只票再决定是否同步。
10. **函数内不要重复 `import` 模块级已导入的名字**（如 `planner`），否则整个函数里它变成未赋值的局部变量 → UnboundLocalError。
11. **因子统计只用成熟样本**：`signal_scan.ret_*` 为 NULL 表示 horizon 未到，不能进统计；
    回扫前瞻收益用 pos+k <= as_of 判定，别用日历日偏移。
12. **OOS 切分必须时间顺序**：IS 在前 OOS 在后不重叠；验证标准预注册在 oos.CRITERIA，
    不事后挑切点。上线建议只是建议，翻配置必须人工。
13. **实验策略不能进生产**：研究策略只在 `SignalEngine.extra_strategies` 注入，
    不要注册进 `SIGNAL_REGISTRY`；A/B 必须同 settings 派生（只变 disabled/weights）。
14. **闸门看 `effective_max_exposure_pct` 而不是 `max_exposure_pct`**。前者才是下单用的值；
    后者是闸门建议值，只用于展示/审计。改闸门逻辑时两处都要看（generate_plan 与 generate_llm_enhanced_plan）。
