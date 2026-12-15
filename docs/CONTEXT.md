# 项目上下文压缩包（供新会话快速恢复）

> 生成于 2026-12-12，commit `8212a9a`，分支 `main`。需要完整细节时读 [full-documentation.md](full-documentation.md)。

## 0. 一句话

**Sequoia-X**：沪深主板 A 股推荐系统，每日 01:00 自动出"买/卖/持有"策略，晚间复盘并更新看板；
量化规则负责算数，LLM 负责解释与取舍，双轨并行供 30 天对比。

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
       │    ④ LLM 归因 → llm_review 表
       │
       └─ 滚动回测（近 3 个月，~5 分钟）→ bt_* 表 → 看板

20:30  cron → close_settle.sh（当天收盘后）
       ① 先探测 3 只票确认数据源已发布，再同步当天行情（覆盖率 <90% 告警）② 台账结算 ③ 复盘当天执行（不调 LLM）
       ④ 纸上组合逐日盈亏 → daily_pnl ⑤ 飞书「收盘播报」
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
| `recommend/planner.py` | `generate_plan()` | **回测/实盘唯一入口** |
| `recommend/planner.py` | `review_positions()` | 持仓审查（hold/reduce/close） |
| `recommend/store.py` | `compute_daily_pnl()` | 纸上组合逐日盯市（daily_pnl） |
| `recommend/llm_strategy.py` | LLM 生成 + 校验 + 复盘 | 数值以 Python 为准 |
| `backtest/*` | 模拟器与自检 | T+1、一字板、停牌前向填充 |
| `web/*` | 看板与 API | 14 端点、7 tab |
| `daily.py` / `scripts/evening_review.py` | 晨间/晚间入口 | cron 注入 `.env` + key |

## 4. 当前默认值

```
股票池   沪深主板（main），ST 参与交易但仓位受限
初始资金 100,000        单票上限 15%      最多持仓 8
每笔风险 0.5%          止损 2×ATR（4%~8%）目标 2R/3R
成本     佣金 0.025% · 印花税 0.05% · 滑点 0.1% · 最低佣金 5 元
信号     disabled = industry_momentum,breakout_60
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
