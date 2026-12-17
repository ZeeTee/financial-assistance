# Sequoia-X · A 股持股推荐系统 — 完整技术文档

> 最后更新：2026-12-12 | 版本：v1.0 + LLM 增强 | 代码：7,556 行 Python | 测试：93 个

---

## 目录

1. [系统概述](#1-系统概述)
2. [架构总览](#2-架构总览)
3. [数据层](#3-数据层)
4. [信号与特征工程](#4-信号与特征工程)
5. [策略引擎](#5-策略引擎)
6. [回测引擎](#6-回测引擎)
7. [LLM 集成](#7-llm-集成)
8. [看板与 API](#8-看板与-api)
9. [每日自动化流水线](#9-每日自动化流水线)
10. [因子研究记录](#10-因子研究记录)
11. [部署与运维](#11-部署与运维)
12. [已知局限与风险](#12-已知局限与风险)

---

## 1. 系统概述

Sequoia-X 是一套**沪深主板 A 股持股推荐系统**，覆盖从数据采集、信号计算、策略生成、回测验证、LLM 分析到可视化展示的完整链路。

### 核心能力

| 能力 | 说明 |
|---|---|
| **数据采集** | 新浪后复权日线（3054 只 / 1252 万根）、baostock 元数据/指数、东财龙虎榜/两融/大宗/公告 |
| **信号计算** | 8 个技术策略 + 行业动量 + 资金面因子，宽表向量化，~10s/天 |
| **策略生成** | 规则引擎（打分/闸门/仓位）+ LLM 增强（deepseek-v4.1-flash），双轨并行 |
| **回测验证** | 逐日推进、T+1、限价成交、止损/目标/到期、四项自检、无未来函数测试 |
| **晚间复盘** | 计划 vs 实际对比、LLM 归因分析、明日调整建议 |
| **可视化** | FastAPI + ECharts 六页看板 + LLM 策略 tab，可接入自建工具箱 |
| **纸上跟踪** | 规则 vs LLM 决策对比，30 天累计统计胜率/收益 |

### 设计原则

1. **Python 算数，LLM 说话**：所有数值（价格/仓位/止损）由确定性代码计算，LLM 只做文本推理
2. **回测与实盘共用 `generate_plan`**：避免"回测赚钱、实盘不赚"的双逻辑陷阱
3. **点对点（PIT）严格**：信号只用 `<= as_of` 的数据，无未来函数
4. **优雅降级**：LLM 失败 → 回退纯规则；数据缺失 → 标注降级策略

---

## 2. 架构总览

![Sequoia-X 分层架构图](architecture.png)

> 精确版由 `scripts/draw_architecture.py` 生成（`docs/architecture.png`）；另有一张 wan2.7-image-pro 生成的插画版 `docs/architecture_wan.png`（文字以精确版为准）。下面为等价的文本版。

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

### 模块依赖关系

```
core/boards.py          ← 板块/涨跌停规则（单一事实来源）
core/config.py          ← Settings（所有可调参数）
    ↓
data/engine.py          ← DataEngine（SQLite 读写、同步）
recommend/store.py      ← Store（扩展表：meta/calendar/index/lhb/margin/rec/llm_*）
    ↓
recommend/signals.py    ← SignalEngine（宽表向量化信号）
recommend/features.py   ← FeatureEngine（信号 + 资金面 + 市场状态 → 33列特征）
recommend/scoring.py    ← 打分 + 选股
recommend/regime.py     ← 市场闸门 + 宽度
recommend/sizing.py     ← 风险预算仓位 + 成本闸门
recommend/planner.py    ← generate_plan()（回测/实盘共用入口）
recommend/report.py     ← Markdown 日报渲染
recommend/llm_strategy.py ← LLM 策略生成 + 校验 + 复盘
    ↓
backtest/fills.py       ← 成交模型（限价/止损/目标/到期/T+1/一字板）
backtest/simulator.py   ← 逐日模拟器（分批止盈/移动止损/冷却）
backtest/metrics.py     ← 指标计算（收益/回撤/夏普/归因）
backtest/store.py       ← 回测落库（bt_*）
backtest/run.py         ← CLI 入口
    ↓
web/app.py              ← FastAPI 路由（14 个端点）
web/queries.py          ← SQL → JSON 查询层
web/static/index.html   ← 单页看板（ECharts）
```

---

## 3. 数据层

### 3.1 数据源

| 数据 | 来源 | 接口 | 历史范围 | 更新频率 |
|---|---|---|---|---|
| 日线（后复权） | 新浪 | `stock_zh_a_hist_sina` | 上市至今 | 每日增量 |
| 元数据 | baostock | `query_stock_basic` + `query_stock_industry` | 当前快照 | 每日 |
| 交易日历 | baostock | `query_trade_dates` | 2022~2027 | 每日 |
| 沪深300 | baostock | `query_history_k_data_plus` | 2023-06 至今 | 每日 |
| 龙虎榜 | 东财数据中心 | `stock_lhb_detail_em` | 2023-12 至今 | 每日 |
| 融资融券 | 东财数据中心 | `stock_margin_detail_sse/szse` | 2023-12 至今 | 每日 |
| 定增公告 | 东财数据中心 | `stock_qbzf_em` | 近期 | 每日 |

> ⚠️ baostock 在 8 进程并发拉取后被风控拉黑（错误 `10001011`），日线已切换到新浪通道。

### 3.2 数据库表结构

| 表 | 行数 | 说明 |
|---|---|---|
| `stock_daily` | 12,527,151 | 后复权日线（主数据） |
| `stock_meta` | 3,490 | 代码/名称/IPO/板块/ST/行业 |
| `trade_calendar` | 1,496 | 交易日历 |
| `index_daily` | 853 | 沪深300 日线 |
| `features` | 15,262 | 每日每票 33 列特征向量 |
| `lhb` | 52,371 | 龙虎榜明细 |
| `margin` | 2,814,741 | 融资融券明细 |
| `rec` / `rec_settlement` | 15 / 45 | 推荐台账 + 5/10/20日结算 |
| `llm_plan` | 1 | LLM 策略记录 |
| `llm_review` | 1 | LLM 复盘记录 |
| `paper_tracking` | 0 | 规则 vs LLM 纸上跟踪（T+1 单日） |
| `paper_outcome` | — | **多周期跟踪**：rule/llm 两套 × T+1/5/10/20 + 超额 + MAE/MFE |
| `candidate_pool_run` / `candidate_decision` | — | 候选池快照 + LLM 逐票决策（keep/watch/reject） |
| `signal_scan` | — | **历史信号回扫**：命中位掩码 + T+5/10/20 前瞻收益（大样本） |
| `factor_stat_snapshot` | — | 因子统计快照（窗口×horizon×因子×状态） |
| `strategy_research_note` | — | LLM 研究假设（HYP-日期-序号，待验证） |
| `oos_report` | — | 样本外评估报告 + 上线建议（不自动改配置） |
| `strategy_registry` / `strategy_parameters` | — | 策略注册（状态/版本）+ 参数版本与哈希 |
| `strategy_status_history` | — | 状态变更留痕 |
| `strategy_experiments` / `strategy_experiment_metrics` | — | 实验主表与指标（A/B/delta） |
| `strategy_contribution` | — | 四层贡献结果 |
| `signal_universe` | — | 全市场逐日快照（IC/RankIC 需要非命中对照） |
| `score_factor_stat` | — | **评分加减分项验证**：分桶收益 + 每条规则的 lift/判定 |
| `bt_run/trade/equity/plan` | 25/1985/4726/4726 | 回测数据 |

### 3.3 数据口径

- **后复权**：价格是虚拟价（茅台 11756 而非 1532），但乘性因子日内恒定 → 涨跌幅/止损/涨跌停判定正确
- **幸存者偏差**：不含退市股历史
- **ST 状态**：只有当前值，无历史快照
- **行业分类**：证监会二级（81 类），100% 覆盖

---

## 4. 信号与特征工程

### 4.1 技术信号（`signals.py`）

6 个价格型策略 + 2 个实验性信号（默认关闭），全部宽表向量化计算：

### 架构：可插拔信号框架

每个信号是 `signal_base.BaseSignal` 的独立子类，自动注册到全局 `SIGNAL_REGISTRY`。
新增信号只需在 `signals/` 下加一个文件、继承 `BaseSignal`、实现 `compute(ctx)` —— 无需改动任何核心代码。

```python
class MySignal(BaseSignal):
    name = "my_signal"
    weight = 0.9
    min_bars = 20
    description = "我的自定义信号"

    def compute(self, ctx: SignalContext) -> pd.Series:
        return (ctx.close.iloc[-1] > ctx.ma20.iloc[-1]) & ...
```

配置：`.env` 中 `DISABLED_STRATEGIES=...` 控制启用集合。

**默认启用 = 历史 3 年回测验证过的 6 个基线信号**（`rps / turtle / ma_volume / htf / shakeout / uptrend_ld`，对应 `bt_run #25` v1_3y +13.48%）。其余 10 个信号保留在注册表里供研究，但未经验证前不参与正式推荐——这是方案 §2.1「基线冻结」的要求：线上跑的必须是验证过的集合，不能默认全开。

配置版本号 `CONFIG_VERSION`（当前 `baseline-v1.0`）会写入每个计划和候选池快照，保证可追溯。

### 16 个信号一览

| 信号 | 权重 | 条件 | 来源 |
|---|---|---|---|
| `rps` | 1.2 | 120日涨幅分位≥90 + 距120日高<10% | 原有 |
| `turtle` | 1.0 | 突破20日高 + 成交额>1亿 + 阳线 + 真涨 | 原有 |
| `ma_volume` | 1.0 | MA5上穿MA20 + 量>1.5倍均量 | 原有 |
| `industry_momentum` | 1.1 | 行业20日收益前20% + 行业内前30% | 原有（**默认关闭**，隔离回测为负） |
| `breakout_60` | 1.0 | 突破60日高 + 放量 + 站上MA60 | 原有（**默认关闭**，隔离回测为负） |
| `htf` | 0.9 | 40日振幅大后10日收敛 + 缩量 | 原有 |
| `shakeout` | 0.8 | 昨日涨停 + 今日阴线放量 + 不破昨收 | 原有 |
| `uptrend_ld` | 0.7 | 上升趋势(MA20>MA60)中放量跌停 | 原有 |
| `macd_cross` (**默认关闭**) | 0.9 | MACD金叉(DIF上穿DEA) + 柱由负转正 | 新增（**默认关闭**，尚无回测记录） |
| `boll_squeeze` (**默认关闭**) | 0.9 | 布林带宽度创20日新低 + 收盘突破上轨 | 新增（**默认关闭**，尚无回测记录） |
| `obv_trend` (**默认关闭**) | 0.8 | OBV的MA20连续上升 + 价格站上MA20 | 新增（**默认关闭**，尚无回测记录） |
| `vol_price_div` (**默认关闭**) | 0.8 | 价格创20日新低 + 成交量低于前次低点 | 新增（**默认关闭**，尚无回测记录） |
| `rsi_bounce` (**默认关闭**) | 0.8 | RSI(14)从<30回升至≥30 + 站上MA20 | 新增（**默认关闭**，尚无回测记录） |
| `gap_up` (**默认关闭**) | 0.8 | 向上跳空>2% + 收盘填补>50% + 放量 | 新增（**默认关闭**，尚无回测记录） |
| `kdj_cross` (**默认关闭**) | 0.7 | KDJ金叉(K上穿D) + J值<30(超卖区) | 新增（**默认关闭**，尚无回测记录） |
| `mean_revert` (**默认关闭**) | 0.7 | 价格<MA20−2σ + RSI<25(极端超卖) | 新增（**默认关闭**，尚无回测记录） |

### 4.2 特征向量（`features.py`）

每日每票 33 列标准化特征，供 LLM 消费：

```
技术面(15): close, pct1d/5/20, atr14_pct, ma5/20/60, vol_ratio,
            dist_high60, rps, ind_rank, within_rank
策略命中(8): hit_turtle/ma_volume/rps/htf/shakeout/uptrend_ld/industry/breakout60
聚合(2):    n_hits, score
资金面(2):  fin_bal_chg5, lhb_net_ratio
市场状态(3): market_regime, market_breadth_up_ratio, csi300_ma20_pos
元信息(3):  name, industry, float_mktcap
```

### 4.3 打分体系（`scoring.py`）

```
score = Σ(命中信号 × 权重) + 量价加减分

权重: rps=1.2, turtle=1.0, ma_volume=1.0, htf=0.9, shakeout=0.8, uptrend_ld=0.7
加分: 贴近60日高(+0.3), 温和放量(+0.2), 成交额≥2亿(+0.2), 20日涨>0(+0.1)
减分: 20日涨>40%(-0.3), 振幅>15%(-0.2), 股价<2元(-0.5)
```

权重从信号注册表动态读取（`signal_base.get_signal_weights`），上表是默认启用的 6 个；
其余 10 个信号各有权重但默认在 `DISABLED_STRATEGIES` 里，不参与打分。

入选门槛：`score ≥ 1.0`。**规则路径**：`build_candidate_pool(limit=0)` 取完整合格集合 → 同行业最多 2 只 → 剩余槽位；
**LLM 路径**：`build_candidate_pool()` 截断到 25 只 → LLM keep/watch/reject → Python 再施加同样的行业/槽位约束（见 §7）。

---

## 5. 策略引擎

### 5.1 市场闸门（`regime.py`）

| 条件 | 仓位上限 |
|---|---|
| close > MA20 > MA60 | 80%（bull） |
| close > MA20, MA20 < MA60 | 50%（weak_bull） |
| close < MA20 | 30%（bear） |
| close < MA60 且 MA20 < MA60 | 0%（deep_bear） |

宽度修正：上涨占比 <35% → 减半；>65% → +10pp。空仓时不被宽度抬高。

**闸门模式**（`MARKET_GATE_MODE`，2026-12 起默认 `warn`）：

| 模式 | 行为 |
|---|---|
| `block` | 闸门**直接限制**总仓位：上表就是硬上限，deep_bear 0% = 强制空仓（历史回测口径） |
| `warn` | 闸门**只提示不拦截**：低于常规上限（`MARKET_GATE_WARN_EXPOSURE_PCT`，默认 80%）时抬到该值，高于它的档位不受影响 |

`warn` 下 `max_exposure_pct`（闸门建议值）始终保留用于展示与审计，真正参与下单的是
`effective_max_exposure_pct`；计划里附带 `gate_note` 说明"建议 X% / 实际 Y%"。

> 这是对优化方案 §6.3「LLM 无权提高总仓位上限」的一处**有意偏离**，由使用者明确要求：
> 闸门不再把筛选结果清零，只作为风险提示。风险敞口仍由 sizing 的风险预算约束
> （单票 ≤15%、同行业 ≤2 只、槽位 ≤max_positions）。复现历史基线请设 `MARKET_GATE_MODE=block`。

### 5.2 仓位计算（`sizing.py`）

```python
stop_pct  = clamp(2 × ATR14 / close, 4%, 8%)
weight    = min(risk_per_trade / stop_pct, max_single_weight)  # 0.5% / stop_pct, ≤15%
entry     = [close × 0.985, close × 1.02]
target1   = close + 2 × (close - stop)   # 2R
target2   = close + 3 × (close - stop)   # 3R
```

- 总权重归一到闸门上限
- 单票 < 5% 丢弃（碎单成本过高）
- 成本闸门：2R 预期收益 < 3× 往返成本 → 不做（默认关闭）

### 5.3 v2 迭代机制（默认全部关闭）

经 8 组对照实验验证，以下机制均未稳定改善收益，默认关闭但保留代码：

| 机制 | 参数 | 实验结论 |
|---|---|---|
| 2R 减半止盈 | `partial_exit_fraction` | 砍掉大赢家（+12.5% → +2.1%） |
| 移动止损 | `trailing_atr_mult` | 同上 |
| 清仓冷却 | `reentry_cooldown_days` | 省成本但错过机会 |
| 每日开仓上限 | `max_new_per_day` | 降低换手但收益未改善 |
| 高确信度门槛 | `entry_min_score` | 参数孤岛，±0.2 翻 11pp |

详见 [strategy-v2.md](strategy-v2.md)。

### 5.4 持仓审查（持有/减仓/清仓）

每日晨间策略生成后，系统自动审查所有未平仓持仓：

```
planner.review_positions()
  ├─ 重新计算当前信号命中（买入理由是否仍成立）
  ├─ 计算持仓盈亏、距止损/目标距离
  └─ 规则判定 action: hold / reduce / close
        ↓
llm_strategy.generate_hold_review()
  ├─ LLM 综合市场 regime + 个股状态给出独立判断
  ├─ 可能升级/降级规则判定（如 bear 市盈利票也建议减仓）
  └─ 输出 confidence(high/medium/low) + 理由
        ↓
飞书推送橙色卡片「📋 持仓审查」
```

**规则判定逻辑**：

| 条件 | Action | 说明 |
|---|---|---|
| 所有原始信号丢失 | close | 买入理由完全不成立 |
| 亏损>5% + 信号减弱 | reduce | 止损前的主动风控 |
| 距止损<3% | hold (预警) | 接近机械止损线 |
| 盈利 + 信号仍在 | hold | 趋势延续 |

**LLM 增强**：在规则判定基础上，结合市场环境做二次判断。例如 bear regime 下即使盈利也可能建议减仓锁利。

---

## 6. 回测引擎

### 6.1 成交模型（`fills.py`）

**买入**（T 日信号 → T+1 执行）：
- 停牌/一字涨停 → 放弃
- 开盘 > entry_high → 放弃
- 否则以开盘价成交，单笔 ≤ 当日成交量 1%

**卖出**（止损优先）：
- 开盘 ≤ stop → 以开盘价卖（跳空）
- 盘中 low ≤ stop → 以 stop 卖
- 开盘 ≥ target → 以开盘价卖
- 盘中 high ≥ target → 以 target 卖
- 同日触止损+目标 → 按止损（保守）
- 一字跌停 → 卖不掉，顺延
- 到期 → 收盘价卖

**成本**：佣金万2.5 + 印花税千0.5 + 滑点0.1% + 最低佣金5元

### 6.2 模拟器特性（`simulator.py`）

- 分批止盈（2R 减半 + 余仓移动止损）
- 清仓冷却期
- 每日开仓上限
- 估值用前向填充收盘价（停牌不置零）
- 期末按最后有效 K 线平仓

### 6.3 自检（`verify_backtest.py`）

1. **对账**：期末权益 = 初始 + Σpnl（容差按笔数）
2. **成交价合法性**：每笔 ∈ [low, high]
3. **T+1**：卖出日 > 买入日
4. **无负现金**

### 6.4 三年回测结果（2023-12 ~ 2026-12，10万本金）

| 指标 | 数值 |
|---|---|
| 总收益 | +13.48%（年化 +4.31%） |
| 最大回撤 | −22.53%（293 天） |
| 夏普 | 0.23 |
| 成交 | 327 笔腿，胜率 32.7%，盈亏比 1.13 |
| 平均仓位 | 36.4% |
| 沪深300 | +14.68%，超额 −1.20%，Beta 0.38 |

年度：2024 −7.05%、2025 +2.56%、2026 +17.29%。

完整记录：[records/v1_3y/](../records/v1_3y/summary.md)

---

## 7. LLM 集成

> 2026-12 按《选股质量提升与 LLM 策略研究详细优化方案》重构：LLM 从「生成交易计划」
> 变为「候选股分析员」——只做 keep/watch/reject 二次筛选，不再输出任何交易数字。

### 7.1 架构

```
SignalEngine.snapshot(as_of)
        ↓
planner.build_candidate_pool()      ← 规则策略与 LLM 策略共用的唯一入口
        │  硬过滤（ST/次新/流动性/一字板）→ 评分 → 最低分 → 按分排序
        │  规则路径：limit=0（完整合格集合）
        │  LLM 路径：limit=25（截断，附过滤审计）
        ↓
LLMRanker.rank_candidates()         ← 只输出 keep / watch / reject
        │  + rank（相对排序，不是概率）
        │  + evidence（必须引用输入字段）
        │  + risk_flags（受控词表）
        ↓
校验层（llm_ranker._validate）
        │  未知代码丢弃 · 重复代码保留首条 · 非法枚举降为 watch
        │  漏项默认 watch（绝不默认 keep）· 中文风险标签映射回受控词表
        ↓
planner.generate_llm_enhanced_plan()
        │  只从原始候选池取股票 → 行业集中度 → 槽位
        │  sizing.build_orders() 重新计算止损/目标/仓位/买入区间
        ↓
candidate_pool_run + candidate_decision 落库 → 飞书推送
```

### 7.1b 职责边界（方案 §6.1）

| 决策项 | 谁负责 |
|---|---|
| 候选股是否值得保留 | LLM 分析 + Python 白名单校验 |
| 候选股相对排序 | LLM；Python 做确定性约束 |
| 买入区间 / 止损 / 止盈 / 单票仓位 | **Python（sizing）** |
| 总仓位 / 行业集中度 / 持仓数量 | **Python（planner + 市场闸门）** |

**风控不变量**（`tests/test_llm_ranking.py::TestRiskInvariants` 覆盖）：LLM 无权提高单票或总仓位上限、
无权绕过任何硬过滤、无权改变 ATR/止损算法；同一股票不会因模型重复输出而重复下单；
订单永远 ⊆ 候选池；单票 ≤15%、同行业 ≤2 只、槽位 ≤max_positions 始终由 Python 施加。
`block` 模式下 deep_bear 0% 时即使 LLM 说 keep 也是 0 笔订单；`warn` 模式（当前默认）下
闸门只提示，订单照常生成但敞口仍受风险预算约束。

### 7.1c 失败降级（方案 §5.5）

| 异常 | 处理 |
|---|---|
| 超时 / 服务不可用 / 非法 JSON | 重试 2 次；仍失败 → `llm_status=degraded`，规则策略照常运行 |
| 未知股票代码 | 丢弃并记录 warning |
| 重复股票代码 | 保留先出现的一条 |
| 非法 decision 枚举 | 降为 watch |
| 漏掉候选股 | 默认 watch，不得默认 keep |
| 候选池为空 | 不调用 LLM，`llm_status=skipped` |
| 输出被截断（`finish_reason=length`） | 视为非法 JSON → 降级（已通过提高 max_tokens 到 8192 + 要求精简输出缓解） |

### 7.2 API 配置

```
端点: https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1
模型: deepseek-v4.1-flash-1017（默认）
备选: qwen3.7-plus, qwen3.8-flash, qwen3.7-max
Key:  DSH credentials → QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY
格式: OpenAI 兼容（response_format=json_object）
```

### 7.3 安全护栏

| 风险 | 防护 |
|---|---|
| LLM 编造价格 | stop/target/entry 全部由 Python 计算，LLM 值被覆盖 |
| LLM 超配 | weight 封顶 max_single_weight，总和归一 |
| LLM 调用失败 | try/except → 降级到纯规则策略 |
| LLM 输出非法 JSON | 直接解析 + ```json 块提取双重容错 |
| 审计 | raw_response 完整存入 llm_plan 表 |

### 7.4 晚间复盘

```
evening_review.py
  ├─ 读取当日规则计划 + LLM 计划
  ├─ 拉取次日实际行情（OHLC）
  ├─ 匹配：filled / hit_stop / hit_target / ret_pct
  ├─ 更新 paper_tracking 表
  └─ LLM 复盘：
      • 哪些决策正确/错误
      • 未预见的风险
      • 明日调整建议
```

实测效果：LLM 成功发现了"持仓与仓位上限矛盾"的风控隐患。

### 7.5 多周期跟踪与归因（`paper_outcome`，阶段 2）

优化方案 §7 要求：不能只记成交的股票，要记**全部候选决策**，并用**可执行口径**算收益。
`paper_outcome` 一行 = 一个信号日 × 一套组合 × 一只股票：

| 维度 | rule 组 | llm 组 |
|---|---|---|
| 记录范围 | 计划里的订单 | 全部候选（keep / watch / reject） |
| 入场判定 | **可执行**：开盘价须在 `[entry_low, entry_high]` 内，一字涨停买不进 | **信号研究**：按执行日开盘价假设买入 |
| 费用 | 扣往返成本（佣金+印花税+滑点 ≈0.3%） | 不扣（毛收益） |
| 用途 | 组合真实可执行表现 | 回答「LLM 保留/排除的股票后来怎么走」 |

**字段**：`ret_1d/5d/10d/20d`、`excess_*`（同期沪深300 超额）、`mae/mfe`（20 日窗口）与
`mae_5d/mfe_5d`（5 日窗口）、`entry_status`（filled / gap_up / unfilled / limit_up / suspended / no_data）。

**结算规则**：只用已成熟窗口——第 k 个交易日的收益必须等那天收盘数据入库后才写，
`settled_horizon` 只增不减，回退 as_of 不会抹掉已有结果。

**归因查询**（`Store.paper_outcome_stats`）按 `source × decision` 汇总样本数、净收益、
超额、胜率、盈亏比、平均盈亏、MAE/MFE、成交率。这是判断「LLM 筛选是否真的有区分度」
的唯一依据——如果 keep 与 reject 的 T+5/T+20 收益没有差别，就不该上线 LLM 增强。

看板「🤖 LLM」tab 有「候选决策归因」表，可切换 T+1/5/10/20。

### 7.6 历史因子统计与每周研究（`factor_analytics` / `research`，阶段 3）

优化方案 §8：**Python 算确定性统计，LLM 只解释**。 persisted 的 rec/paper_outcome 样本太薄
（每组达不到 50），所以用 `signal_scan` **回扫历史信号**提供大样本：

- `scan_signal_outcomes()`：对过去 N 个交易日重算信号命中，用引擎内存行情算前瞻收益
  （T+5/10/20 + 同期超额 + 5日MAE）。信号组合存**位掩码**，单因子/双因子交集/数量桶可向量化的分组。
  只有 horizon 已成熟（pos+k <= as_of）才写收益；逐日提交，中断不丢数据。
- `settle_signal_scan()`：补结算近期未成熟行。
- `calculate_factor_stats()`：按 窗口(60/120/250) × horizon × 因子 分组，输出
  样本数/均值/中位数/胜率/超额/盈亏比/MAE/95%置信区间/`low_sample`(n<50)。
  因子维度：单信号、双信号交集、信号数量桶(1/2/≥3)、市场状态、单信号×状态。
- `save_factor_snapshot()` / `latest_factor_summary()`：落库 + 给每日 LLM 排序的紧凑摘要
  （只取样本达标的分组）。`daily.py` 已把真实摘要传入 `rank_candidates(factor_stats=...)`。
- `research.analyze_factor_performance()`：LLM 读统计提**≤3 条可验证假设**
  （statement/evidence/validation_plan），Python 校验编号 `HYP-YYYYMMDD-NNN` 落
  `strategy_research_note`。**假设不改交易参数**，验证通过才考虑上线。

**每周任务** `scripts/weekly_research.py`（cron 周六 10:00）：增量回扫 → 统计 → LLM 假设 → 飞书周报。
首次回扫 250 天约 17 分钟；之后每周只扫新增交易日（秒级）。LLM 失败时统计仍落库（降级不阻塞）。

看板「🤖 LLM」tab 新增「历史因子统计」（窗口/horizon/状态可切换）与「研究假设」两个面板。

### 7.7 假设验证生命周期与样本外闸门（`oos`，阶段 4+5）

**阶段 4（假设可追踪）**：LLM 提假设时从**封闭测试集** `TEST_KEYS` 选一个 `test_key`
（signal_count_monotonic / factor_regime_stability / event_vs_state）。Python 按**预注册标准**
（`CRITERIA`，实验前写死）跑 IS/OOS，把 `validation_status` 更新为
validated / rejected / inconclusive，结果存 `validation_json`。**绝不自动改生产配置。**

**阶段 5（样本外评估）**：`oos.split_windows` 做**时间顺序切分**（IS=前120交易日、OOS=最近60，
不重叠、不用未来信息）。`build_report` 汇总：
- 三个预注册测试的 IS/OOS 判定；
- 组合层 A/B：`paper_outcome` 的 rule(可执行) vs llm keep/watch/reject 的 T+5 超额；
- 稳定性：分月/分 regime + keep 月度超额符号一致性；
- 成交/费用压力：成交率、未成交/一字板计数、额外 +0.2pp 成本后的收益与胜率。

**上线建议**（预注册阈值）：keep 超额比 rule 高 ≥0.5pp、比 reject 高 ≥2pp、样本≥50、
月度符号一致≥60% 且≥2 个月 → `enable_llm_enhanced`；keep 明显更差 → `disable_llm_enhanced`；
样本不足 → `insufficient_evidence`；其余 → `keep_shadow_only`。**建议仅供人工决策。**

任务：每周研究顺带验证假设并生成报告；`scripts/oos_eval.py`（cron 每月 1 日 09:00）独立出报告+飞书。
看板 LLM tab 新增「样本外评估 / 上线闸门」面板。

---

## 8. 看板与 API

### 8.1 技术栈

- **后端**：FastAPI + uvicorn（127.0.0.1:8787）
- **前端**：单页 HTML + 本地 ECharts（1MB vendored）
- **数据**：SQLite 直查，无缓存层

### 8.2 API 端点

| 端点 | 说明 |
|---|---|
| `GET /api/runs` | 回测运行列表 |
| `GET /api/overview?run=N` | KPI + 净值曲线 + 回撤 + 分月 + 归因 |
| `GET /api/trades?run=N&strategy=&industry=` | 成交明细（可筛选） |
| `GET /api/plan_dates?run=N` | 计划日期列表 |
| `GET /api/plan?as_of=&run=N` | 某日计划详情 |
| `GET /api/live` | 实盘：最新计划 + 未平仓推荐 + 结算统计 |
| `GET /api/stats` | 推荐台账统计（5/10/20日） |
| `GET /api/llm/plans?limit=N` | LLM 策略列表 |
| `GET /api/llm/plan?as_of=` | LLM 策略详情（含校验标记） |
| `GET /api/llm/reviews?limit=N` | 复盘列表 |
| `GET /api/llm/review?date=` | 复盘详情 |
| `GET /api/paper-tracking?days=N` | 纸上跟踪明细 |
| `GET /api/paper-tracking/stats` | 规则 vs LLM 对比统计 |
| `GET /api/paper-outcomes/stats?horizon=5&since=` | 候选决策归因（rule / keep / watch / reject） |
| `GET /api/paper-outcomes?signal_date=&limit=` | 多周期跟踪明细（含未成交与被拒绝的股票） |
| `GET /api/factor-stats?window=&horizon=&regime=&min_n=` | 历史因子统计快照 |
| `GET /api/research-notes?limit=` | LLM 研究假设列表 |
| `GET /api/oos-report` | 最新样本外评估报告 + 上线建议 |
| `GET /api/strategies?status=&keyword=` | 策略列表 |
| `GET /api/strategies/{id}` | 策略详情 + 参数 + 状态历史 |
| `PATCH /api/strategies/{id}/status` | 变更状态（校验流转，记历史） |
| `POST /api/experiments` | 创建实验（single/incremental/ablation/weight/parameter） |
| `POST /api/experiments/{id}/run` | 后台执行实验 |
| `GET /api/experiments?limit=&status=` | 实验列表 |
| `GET /api/experiments/{id}` | 实验详情 |
| `GET /api/experiments/{id}/metrics` | 实验指标（baseline/experiment/delta） |
| `GET /api/experiments/{id}/contribution` | 四层贡献 |
| `GET /api/experiments/{id}/report` | Markdown 报告 |
| `POST /api/experiments/{id}/cancel` | 取消（运行中不可取消） |
| `POST /api/experiments/parameter-search` | 参数实验 |
| `GET /api/score-factors?window=&horizon=` | 评分加减分项验证结果 |
| `POST /api/score-factors/refresh` | 重算评分项验证 |
| `GET /api/pnl/daily?limit=N` | 纸上组合逐日盯市收益（含累计 + 最新持仓明细） |
| `GET /api/health` | 健康检查 |

### 8.3 看板页面

| Tab | 内容 |
|---|---|
| 概览 | KPI 卡片、净值 vs 沪深300、回撤面积图、分月收益 |
| 交易明细 | 可按策略/行业筛选，CSV 导出 |
| 每日策略 | 选日期查看 plan（买入区间/止损/目标/权重） |
| 归因 | 策略贡献柱状图、行业饼图、最赚/最亏各5笔 |
| 实盘/纸上 | 最新计划、未平仓推荐、5/10/20日结算统计 |
| 🤖 LLM 策略 | 规则vsLLM对比、LLM策略详情（含校验标记）、复盘记录 |
| 参数与假设 | 成本、滑点、成交规则、偏差声明 |

### 8.4 SQLite 数据浏览器

只读浏览本地库，页面 `/db`（API 前缀 `/api/db`），工具箱入口 `/tools/sqlite-browser/`。

| 端点 | 说明 |
|---|---|
| `GET /api/db/info` | 库路径、大小、日志模式、表数量、是否需要 token |
| `GET /api/db/tables` | 表名 + 行数 + 列数（行数 120s 缓存，启动时后台预热） |
| `GET /api/db/schema?table=` | 列定义、索引、建表 DDL |
| `GET /api/db/rows?table=&limit=&offset=&order=&desc=&q=` | 分页；`q` 对全部文本列 LIKE |
| `POST /api/db/query` | SQL 控制台（单条 SELECT/WITH/EXPLAIN） |
| `GET /api/db/export.csv?table=` | 整表导出 CSV（≤5 万行） |

**安全边界**：

- 连接用 `file:...?mode=ro` + `PRAGMA query_only=ON`，物理不可写
- 表名必须命中 `sqlite_master` 白名单（`sqlite_*` 内部表不可见），列名双引号转义
- SQL 控制台只允许单条 `SELECT`/`WITH`/`EXPLAIN`，拦截 `;` 多语句与 attach/pragma/写操作关键字
- 所有查询装 `progress_handler` 超时（普通查询 10s、导出 30s、计数 1.5s），结果上限 500 行
- 可选口令：设置环境变量 `DB_EXPLORER_TOKEN` 后，所有 API 需带 `?token=` 或 `X-DB-Token`

**性能**：`stock_daily` 1250 万行不用 `COUNT(*)` 全表扫——计数走索引（约 0.1s）并缓存；
启动时后台线程预热全部表计数，首个请求从 13s 降到 20ms 量级。首次打开大表分页用 `LIMIT/OFFSET`，
`OFFSET` 很深时会变慢，属预期（可改用 `WHERE id > ?` 游标分页，当前未做）。

### 8.4 工具箱集成

通过反向代理挂载到自建工具箱：

```
/tools/sequoia-x/       → 入口页（KPI 摘要 + 链接）
/tools/sequoia-x/app/   → 完整看板（反向代理 → 127.0.0.1:8787）
```

实现：`integrations/toolbox/server/proxy.ts`（流式转发，同源 CSP）。

---

## 9. 每日自动化流水线

### 9.1 晨间（01:00）

```bash
scripts/nightly.sh
  ├─ daily.py
  │   ├─ 交易日判断（非交易日 exit 0）
  │   ├─ 增量同步（新浪，逐票补齐）
  │   ├─ 特征计算（3052只 × 33列）
  │   ├─ 规则策略 → plan.json + report.md + rec 表
  │   ├─ LLM 增强策略 → llm_plan 表
  │   ├─ 纸上跟踪记录 → paper_tracking 表
  │   ├─ 台账结算（5/10/20日）
  │   └─ 飞书推送
  ├─ evening_review.py（复盘上一交易日已执行的计划 + LLM 归因 + 用完整数据重算每日盈亏）
  └─ 滚动回测（最近3个月，~5分钟）
```

**收益计算时点**：交易日 T 的收盘行情在 T+1 凌晨 01:00 才同步进库，所以：

| 收益 | 口径 | 计算时间 |
|---|---|---|
| 推荐 5/10/20 日结算 | 结算日收盘 / 推荐日参考收盘 − 1（不含费用） | 推荐后第 5/10/20 个交易日之后的 01:00 |
| 止损/止盈判定 | 收盘 ≤ 止损价 或 收盘 ≥ 目标1（只看收盘） | 同上 |
| 当日执行收益 | 执行日收盘 / 执行日开盘 − 1（仅成交单） | **执行日 20:30**（初步），次日 01:00 修正 |
| 持仓当日收益（逐日盯市） | 见 §9.1b 口径表 | **当日 20:30**（初步），次日 01:00 修正 |
| 持仓浮动盈亏 | 最新收盘 / 推荐参考价 − 1（累计） | 每个交易日 01:00 |
| 回测每日净值 | 逐日模拟器 | 每个交易日 01:00 |

周五的收益在下周一 01:00 计算（周六日 `daily.py` 判定非交易日直接退出，不同步行情）。

### 9.1b 收盘结算（20:30）

夜间批次要到次日才有上一交易日的数据；收盘结算在**当天**收盘后先把「算数」做完：

```bash
scripts/close_settle.sh  →  close_settle.py
  ① 探测数据源是否已发布当天 K 线 → 同步当天日线，统计覆盖率（<90% 告警但不中止）
  ② 台账结算：推荐 5/10/20 日收益 + 止损/止盈状态
  ③ 复盘当天执行的计划：成交判定 → paper_tracking 当日收益（不调 LLM）
  ④ 纸上组合逐日盈亏 → daily_pnl
  ⑤ 飞书「收盘播报」（**每个交易日都推**，空仓也推，含今日计划与市场状态）
```

> 时间为什么是 20:30 而不是收盘后：新浪的日 K 线在 15:30 还没发布
> （实测 15:30–15:55 同步到 0 根，22:29 已有数据），所以排到晚上。
> 脚本会先探测 3 只票，没发布就直接退出，不会空跑 20 多分钟。

**分工**：20:30 只做数值，LLM 归因留给 01:00（数据更完整，且不重复花 token）。
空仓日也会推一张卡片，内容是「空仓 + 今日计划笔数 + 市场状态」，作为系统在跑的确认。
所有写库都是幂等的：20:30 用部分数据算一遍，01:00 用完整数据覆盖。

**纸上组合逐日盈亏的口径**（`daily_pnl` 表）：

| 项 | 定义 |
|---|---|
| 仓位 | 每条推荐 = 一个仓位，权重 = 计划权重 |
| 建仓 | 执行日开盘价落在 `[entry_low, entry_high]` 内才算成交，否则不建仓 |
| 持有到 | `settle` 标记止损/止盈的那一天（`closed_on`） |
| 当日收益 | 建仓日 = 收盘/开盘 − 1；其余 = 收盘/前一日收盘 − 1 |
| 组合当日收益 | Σ 权重 × 单票当日收益（百分点，忽略复利漂移） |
| 累计收益 | 按日复利 Π(1 + r) |
| 不计入 | 手工标记 `closed` 的推荐（人工清仓，不是跟踪中的仓位） |

看板「实盘 / 纸上」tab 有每日收益柱状图 + 累计曲线 + 最新持仓明细；API：`GET /api/pnl/daily?limit=60`。

### 9.2 部署方式

**systemd timer**（推荐）：
```bash
sudo cp deploy/nightly.service deploy/nightly.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now nightly.timer
```

**cron**：
```cron
0 1 * * *   /path/to/scripts/nightly.sh        >> log/cron.log 2>&1        # 每日计划+复盘+回测
30 20 * * * /path/to/scripts/close_settle.sh   >> log/cron_close.log 2>&1  # 收盘结算+空仓播报
0 10 * * 6  /path/to/scripts/weekly_research.sh>> log/cron_research.log 2>&1 # 每周因子研究+假设验证
0 9 1 * *   /path/to/scripts/oos_eval.sh       >> log/cron_oos.log 2>&1      # 每月样本外评估
```

### 9.3 看板服务

```bash
# pm2（推荐，自动重启）
pm2 start .venv/bin/uvicorn --name sequoia-dashboard --interpreter none \
    -- sequoia_x.web.app:app --host 127.0.0.1 --port 8787
pm2 save

# 或 systemd
sudo cp deploy/sequoia-dashboard.service /etc/systemd/system/
sudo systemctl enable --now sequoia-dashboard
```

---

## 10. 因子研究记录

### 10.1 龙虎榜净买因子

- **数据**：52,371 条，2023-12 ~ 2026-12
- **因子**：净买额 / 流通市值 × 100%
- **结论**：❌ 不可交易。信息全在隔夜跳空里，次日开盘买入后排序反转。
- 详细：[records/factor_lhb/summary.md](../records/factor_lhb/summary.md)

### 10.2 融资余额变化率因子

- **数据**：2,814,741 条，2023-12 ~ 2026-12
- **因子**：融资余额 5 日变化率
- **结论**：❌ 无效。Q5−Q1 的 T+1 超额仅 −0.01%，五分位间无单调关系。
- 详细：[records/factor_margin/summary.md](../records/factor_margin/summary.md)

### 10.3 策略迭代实验

8 组对照实验（2026全年，10万本金），无一稳定超过基线：

| 变体 | 收益 | 回撤 | 夏普 |
|---|---|---|---|
| 基线 | **−0.70%** | −15.03% | **−0.19** |
| 全特性 v2 | −5.78% | −10.08% | −1.41 |
| 低回撤 v3b | −1.94% | −8.28% | −0.50 |
| 高门槛 v4 | +6.01%* | −8.90% | 0.45 |

*v4 的 +6.01% 是参数孤岛（±0.2 → −3.3%/−5.2%），2025样本外超额 −15.16%。

详细：[strategy-v2.md](strategy-v2.md)

---

## 10.5 策略管理与组合优化（任务书 §4–§15）

目标：新增一个策略后，系统能回答「它自身有效吗、加入组合后整体变好了吗、它与现有策略互补吗」，
且**实验与生产严格隔离**。核心原则：不推翻现有架构、复用现有回测、实验策略不自动上线。

### 10.5.1 模块

| 文件 | 职责 |
|---|---|
| `sequoia_x/strategy/core.py` | `BaseStrategy` / `StrategySignal` / 状态机 / `StrategyRegistry` / 参数版本 / `bootstrap_registry` |
| `sequoia_x/strategy/builtin.py` | 研究用策略（`breakout_quality`），**不注册到 SIGNAL_REGISTRY**，生产不加载 |
| `sequoia_x/strategy/analytics.py` | IC / Rank IC / 命中对比 / 分 regime 分月 / Jaccard 重叠 / 组合指标 |
| `sequoia_x/strategy/experiments.py` | `ExperimentSpec` / `ExperimentRunner` / `ExperimentManager`（四类实验 + 落库） |
| `sequoia_x/strategy/parameter_search.py` | 网格（有上限）、IS/OOS、邻域稳定性 |
| `sequoia_x/strategy/validation.py` | 时间切分、滚动窗口、费用×2 压力 |
| `sequoia_x/strategy/report.py` | Markdown 报告 + metrics/config/equity/trades 落盘 |
| `scripts/strategy_experiment.py` | CLI：创建并运行（验收流程） |
| `scripts/run_experiment.py` | 执行已创建实验（API 后台调用） |

### 10.5.2 统一接口与状态

所有策略实现 `BaseStrategy`：`get_default_params / validate_params / generate_signals / get_metadata`，
输出统一 `StrategySignal`（`signal_type` 只能是 BUY/WATCH/NONE，`strength` 统一 0–100）。
现有 16 个信号通过 `SignalStrategyAdapter` 适配，**信号逻辑零改动**。

状态机：`DRAFT → EXPERIMENTAL → PAPER → ACTIVE → DISABLED/ARCHIVED`，非法流转抛
`IllegalTransition`，全部变更写 `strategy_status_history`。生产推荐仍由
`settings.disabled_strategies` 驱动（不破坏每日流程），注册中心通过
`sync_from_config` 对齐并报告漂移；**实验策略不会自动变成 ACTIVE**。

参数：默认参数落 `strategy_parameters`（`p001`），每套参数有 `params_hash`（sha256 前 16 位），
历史实验可回溯当时参数。

### 10.5.3 四类实验

| 类型 | 做什么 | 关键输出 |
|---|---|---|
| `single` | 单策略独立回测 + 信号统计 | 组合收益/回撤/夏普 + IC/RankIC/命中对比 |
| `incremental` | 基线 A vs 基线+新策略 B | 收益/回撤/夏普差 + 增量选股价值 + 重叠 |
| `ablation` | 基线 A vs 移除某策略 B | 该策略是否真有增量 |
| `weight` | 同策略集不同权重 | 权重敏感性 |
| `parameter` | 参数网格 + IS/OOS + 邻域 | 次优组合、稳定性，不只报最优 |

**组合模式**：第一版只实现 `signal_enhance`（新策略只参与候选筛选/排序/评分，
仓位与交易规则不变），并在实验记录中显式标注 `portfolio_mode`，不与独立组合模式混比。

**统一口径**：所有 A/B 共用同一 `settings` 派生配置——股票池、区间、资金、成交模型、
成本、闸门、风险预算、槽位完全一致；策略集通过 `disabled_strategies` 注入，
权重通过 `strategy_weights`（JSON）注入。两项都不改变生产默认值。

### 10.5.4 四层贡献（§7）

1. **独立预测能力**：`signal_universe` 全市场快照上按日算 IC / Rank IC / IC_IR，
   命中 vs 未命中的 T+5/10/20 均值与 lift、命中胜率，另给分 regime、分月。
2. **组合增量收益**：`compare_metrics` 输出 baseline/experiment/delta；
   回撤改善用绝对值 `abs(base_dd) - abs(exp_dd)`，避免负号混淆。
3. **增量选股价值**：逐日对比两套 `plans` 的持仓，
   `replacement_alpha = mean(新增股票 T+5) − mean(被替换股票 T+5)`。
4. **互补性**：`Jaccard`、`P(B|A)`、同时命中数；高相关不等于无用，需结合未来收益看。

### 10.5.5 报告与产物

`reports/experiments/<strategy_id>/<experiment_id>/` 下生成
`summary.md`、`metrics.json`、`config.json`、`equity*.csv`、`trades.csv`。
报告含：基本信息（含 commit / 数据快照 / 成本模型）、单策略表现、组合增量、增量选股、
互补性、稳定性与压力、结论（保留 / 观察 / 拒绝，人工勾选）。

### 10.5.6 使用

```bash
# 单策略（研究策略带参数）
.venv/bin/python scripts/strategy_experiment.py --type single \
    --strategy breakout_quality --start 2026-09-01 --end 2026-12-16 \
    --params '{"breakout_period":20,"volume_ratio":1.5,"min_rps":85,"max_atr_pct":0.08}'
# 加入组合（基线默认=当前 ACTIVE 集合）
.venv/bin/python scripts/strategy_experiment.py --type incremental --strategy breakout_quality
# 剔除 / 权重 / 参数网格
.venv/bin/python scripts/strategy_experiment.py --type ablation --strategy rps
.venv/bin/python scripts/strategy_experiment.py --type weight --weight rps=1.2 --weight turtle=0.8
.venv/bin/python scripts/strategy_experiment.py --type parameter --strategy breakout_quality \
    --ranges '{"breakout_period":[10,20,30],"min_rps":[75,85]}' --max-combos 6
```

看板新增「🧪 策略研究」：策略注册表（搜索/筛选/看参数/改状态）、新建实验、实验列表与详情。

### 10.5.7 实测（2026-09-01 ~ 2026-12-16，deep_bear 区间）

| 实验 | 结果 |
|---|---|
| 单策略 `breakout_quality`（默认参数） | 64 笔，收益 -6.04%，回撤 -9.77%，夏普 -2.05，**超额 +7.32%**（基准 -13.36%） |
| 加入组合（基线 6 个 ACTIVE + 该策略） | 收益 -8.60% → -8.80%（-0.20pp）、回撤 -10.11% → -11.21%（恶化 1.10pp）、夏普 -3.20 → -3.36 |
| 增量选股价值 | 新增 21 只 / 被替换 20 只，新增均值 -1.77% vs 被替换 -0.37%，**替换 alpha -1.40%** |

结论：该策略在本区间**没有组合增量价值**（负替换 alpha、回撤恶化），
按准入规则不应进入 PAPER。

带样本外验证的实测（同区间，默认参数）：全区间 -6.04%（64 笔）、
IS -4.84%、OOS -3.36%、成本×2 -7.12%、滚动三段 -1.83%/-0.90%/+0.59%——
收益在样本外与压力测试下方向一致为负，不是单窗口偶然。这正是平台要回答的问题——单策略"能选出股票"
不等于"加入后系统变好"。

### 10.5.8 评分加减分项验证（优化方案 §9）

`score_frame` 里有 8 条加减分逻辑，此前从未被验证过。`strategy/score_factors.py`
在全市场样本上逐条检验（特征已随回扫写入 `signal_universe`）：

- **分桶收益**：距60日高点、量比、成交额、20日涨幅、10日振幅、ATR占比，
  按交易日等权聚合 T+5 超额与胜率，并算日度 Rank IC；
- **规则效果**：每条规则「命中 vs 未命中」的超额差（lift）；
- **判定**：方向与权重一致且 lift ≥0.15pp → 保留；方向相反 → 标记；|lift|<0.05 → 无信息（可删）。

看板「🧪 策略研究」有「评分项验证」面板（可切换窗口/周期、一键重算），
CLI：`.venv/bin/python scripts/score_factor_check.py --window 120 --horizon 5`；
每周研究任务会自动刷新一份快照。

**实测（截至 2026-12-16，近 120 交易日，T+5 超额）**：

| 规则 | 权重 | 命中占比 | 应用−未应用 | 判定 |
|---|---:|---:|---:|---|
| 贴近60日高点 | +0.3 | 4.8% | **-0.35pp** | 方向相反 |
| 靠近60日高点 | +0.1 | 18.5% | **-0.39pp** | 方向相反 |
| 温和放量 | +0.2 | 10.1% | **-0.33pp** | 方向相反 |
| 成交额≥2亿 | +0.2 | 35.8% | **-0.36pp** | 方向相反 |
| 20日上涨 | +0.1 | 38.2% | **-0.38pp** | 方向相反 |
| 20日涨>40% | -0.3 | 0.9% | -2.20pp | 保留 |
| 振幅>15% | -0.2 | 39.4% | -0.15pp | 保留 |
| 股价<2元 | -0.5 | ≈0% | -0.02pp | 无信息 |

近 250 日复核：放量、成交额、20日上涨三条**仍为负**（-0.56/-0.50/-0.34pp），
贴近高点转为无信息，说明前三条在该样本内较稳健。

口径与限制：本区间以 deep_bear 为主，未按市场状态拆分；单一样本窗口不足以直接改生产权重。
按任务书 §22.5，**不允许据此直接调整生产打分**——需走「假设 → 样本外验证 → 人工确认」流程。

### 10.5.9 实验自动包含样本外与压力测试

`ExperimentManager.run` 对 single/incremental/ablation/weight 类型会自动追加：

| 项 | 内容 |
|---|---|
| IS / OOS | 时间顺序 6:4 切分，分别回测 |
| 滚动窗口 | 等分 3 段独立回测 |
| 成本压力 | 滑点×2 + 佣金×2 重跑 |

结果写入 `strategy_experiment_metrics`（portfolio_name = `is`/`oos`/`rolling_1..3`/`cost_stress`），
并出现在报告「稳定性与压力」章节。代价是同一次实验多跑 6 次回测；
可用 `params: {"validation": false}` 关闭，或用 `params: {"rolling_n": 2}` 减少滚动段数。

### 10.5.10 测试与边界

- 测试：`tests/test_strategy_core.py`（接口/状态机/参数）、`test_experiments_unit.py`
  （指标/网格/切分/报告/落库）、`test_strategy_api.py`（API 与状态流转）。
- 已知限制：独立策略组合模式（模式二）未实现；block bootstrap 未做；
  研究策略目前只有 `breakout_quality`；单次实验需加载引擎（约 2–4 分钟），
  长区间建议后台运行。
- 禁止项（任务书 §22.5）已落实：不改历史成交假设、不用未来数据、不只报最优参数、
  不把样本内当样本外、不让 LLM 评分当统计证据、不自动切换生产策略、不覆盖历史实验。

## 11. 部署与运维

### 11.1 首次部署

```bash
# 1. 克隆 & 安装
git clone git@github.com:ZeeTee/financial-assistance.git
cd financial-assistance
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

# 2. 配置
cp .env.example .env
# 编辑 .env：填 FEISHU_WEBHOOK_URL

# 3. 初始化数据（约35分钟）
.venv/bin/python scripts/seed_data.py        # 日历 + 元数据 + 指数
.venv/bin/python scripts/fetch_history.py    # 全市场日线

# 4. 验证
.venv/bin/python daily.py --dry-run          # 出今日策略（不落库）
.venv/bin/python -m pytest                   # 93 个测试

# 5. 启动看板
.venv/bin/uvicorn sequoia_x.web.app:app --host 127.0.0.1 --port 8787
```

### 11.2 日常运维

```bash
# 手动出策略
.venv/bin/python daily.py --as-of 2026-12-08

# 手动复盘
.venv/bin/python scripts/evening_review.py --date 2026-12-08

# 回测
.venv/bin/python -m sequoia_x.backtest.run --start 2026-01-01 --end 2026-12-08 \
    --initial-cash 100000 --name my_run

# 自检
.venv/bin/python scripts/verify_backtest.py --run-id <id>

# 导出记录
.venv/bin/python scripts/export_run.py --run-id <id> --out records/my_run
```

### 11.3 文件清单

```
daily.py                          晨间任务入口
scripts/
  seed_data.py                    初始化数据
  fetch_history.py                全市场日线回填
  nightly.sh                      夜间编排
  evening_review.py               晚间复盘
  close_settle.py/.sh             收盘结算（20:30）
  analyze_lhb.py                  龙虎榜因子研究
  analyze_margin.py               两融因子研究
  compute_features.py             批量特征计算
  export_run.py                   回测记录导出
  verify_backtest.py              回测自检
sequoia_x/
  core/boards.py                  板块/涨跌停规则
  core/config.py                  Settings
  data/engine.py                  DataEngine
  recommend/
    store.py                      存储层（18张表）
    signals.py                    宽表信号引擎
    features.py                   特征工程管道
    scoring.py                    打分选股
    regime.py                     市场闸门
    sizing.py                     仓位计算
    planner.py                    generate_plan()
    report.py                     Markdown 渲染
    llm_strategy.py               LLM 策略 + 校验 + 复盘
  backtest/
    fills.py                      成交模型
    simulator.py                  逐日模拟器
    metrics.py                    指标计算
    store.py                      回测落库
    run.py                        CLI
  web/
    app.py                        FastAPI（14端点）
    queries.py                    SQL→JSON
    static/index.html             看板（7 tab）
    static/db.html                SQLite 数据浏览器页面
    dbexplorer.py                 数据浏览器只读 API
    static/echarts.min.js         图表库
deploy/
  nightly.service/timer           systemd 定时任务
  sequoia-dashboard.service       看板服务
  README.md                       部署说明
integrations/toolbox/             工具箱集成
docs/
  system-overview.md              系统说明
  strategy-v2.md                  策略迭代实验
  llm-integration-plan.md         LLM 集成规划
tests/                            93 个测试
records/                          回测记录 + 因子研究
```

---

## 12. 已知局限与风险

### 12.1 策略层面

- **无正期望**：三年回测超额 −1.20%，2026 年靠低仓位躲跌才打平基准
- **信号衰减**：所有技术信号在 2025-2026 的 A 股没有稳定横截面预测力
- **参数敏感**：min_score ±0.2 导致年收益翻 11pp，过拟合风险高
- **HTF/Shakeout 长期 0 命中**：条件互斥，形同虚设

### 12.2 数据层面

- **幸存者偏差**：不含退市股
- **ST 无历史**：只有当前状态
- **baostock 被封**：日线依赖新浪，若新浪也封则断数据
- **东财限流**：push2 系列接口不可用，仅数据中心可用

### 12.3 LLM 层面

- **Token 成本**：每日 ~15k tokens（晨间 8k + 晚间 2k），DeepSeek Flash 约 ¥0.02/天
- **延迟**：单次调用 4-8 秒，网络不稳时可能超时
- **幻觉风险**：虽有校验层，但 thesis/risks 文本无法自动验证
- **API 变更**：Qwen Token Plan 是内部接口，可能随时调整

### 12.4 工程层面

- **单机部署**：无高可用，机器挂了即停
- **SQLite 并发**：写入时锁表，多进程写入需 WAL 模式
- **内存**：SignalEngine.prepare() 峰值 ~500MB，1GB 机器需注意
- **无自动下单**：纯纸上跟踪，不涉及券商接口

### 12.5 免责声明

> 本项目仅用于研究与工程实践，**不构成任何投资建议**。
> 历史回测不代表未来收益。在投入真实资金前，请先纸上跟踪足够长的周期，并自行承担所有风险。

---

## 附录 A：代码审计记录（2026-12-12）

对项目做了一次系统审计，发现并修复了 **9 个 bug**，其中 3 个会直接影响实盘跟踪数据的正确性。
全部修复均配有回归测试（`tests/test_regressions.py`，7 个用例）。

### A.1 严重（影响数据正确性）

| # | 位置 | 问题 | 影响 | 修复 |
|---|---|---|---|---|
| 1 | `daily.py` | 调用 `generate_plan()` 时未传 `positions` | 实盘每日新开仓不扣减已有持仓，可持有 >8 只，超配 | 从 `store.open_recs()` 取未平仓推荐作为持仓传入 |
| 2 | `evening_review.py` | 计划文件按 `trade_date`(T+1) 命名，复盘按 `as_of`(T) 查找 | **永远找不到计划文件**，复盘静默跳过 | 先试 `next_trading_day(as_of)`，再试 `as_of`，并校验 `as_of` 一致 |
| 3 | `evening_review.py` | `UPDATE paper_tracking` 的 WHERE 缺 `source` 过滤 | 规则单和 LLM 单互相覆盖，**对比统计失效** | WHERE 增加 `source='rule'` / `source='llm'`，LLM 单独立判定成交 |

### A.2 中等（影响逻辑正确性）

| # | 位置 | 问题 | 修复 |
|---|---|---|---|
| 4 | `llm_strategy.py` | 敞口上限用 `max_single × max_positions` = 恒为 120% | 改为使用市场闸门真实值 `max_exposure_pct`；`deep_bear` 时订单清空 |
| 5 | `llm_strategy.py` | 缩放后产生 0 权重"僵尸订单"未被过滤 | 缩放后二次过滤 `weight < 0.01` |
| 6 | `evening_review.py` | 收益用 `close / ref_close`（T 日收盘）计算 | 改为 `close / open`（T+1 开盘），与实际可成交价一致 |
| 7 | `evening_review.py` | 未成交订单（高开超区间）也记录了收益 | 未成交只进 `orders_missed`，不计收益 |

### A.3 轻微（性能 / 语义）

| # | 位置 | 问题 | 修复 |
|---|---|---|---|
| 8 | `daily.py` | `feat_engine.compute()` 被调用两次（save 内部一次 + LLM 候选一次） | 只算一次并复用，节省约 10 秒/天 |
| 9 | `features.py` | 列名 `float_mktcap` 实际存的是成交额，会误导 LLM | 重命名为 `turnover_amt`，已迁移现有表 |

### A.4 审计中确认无误的部分

- 回测引擎：成交模型、T+1、一字板、前向填充估值、期末平仓均正确
- 无未来函数：`test_no_lookahead.py` 4 个用例覆盖
- 对账：`verify_backtest.py` 四项检查在三年数据上全部 PASS
- 涨跌停分板块判定、主板股票池过滤、`sync_through` 午夜陷阱修复均有效
- 龙虎榜/两融因子研究的统计口径正确（收盘价与开盘价两种口径分别验证）

### A.5 已知但未修复（设计取舍）

| 项 | 说明 | 为何不修 |
|---|---|---|
| LLM 在 `--dry-run` 下仍会调用 | 消耗 token | 保留：dry-run 的语义是"不落库"，用户可能想预览 LLM 输出 |
| `_record_paper_tracking` 用 `entry_low` 作 entry_price | 规则单用 `ref_close`，LLM 单用 `entry_low`，口径略有差异 | 两者都是"计划价"，真正成交价由 `evening_review` 用开盘价覆盖 |
| 幸存者偏差 | 不含退市股 | 数据源限制，需换数据源才能解决 |
