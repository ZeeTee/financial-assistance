# Sequoia-X · A 股持股推荐系统

沪深主板（600/601/603/605 · 000/001/002/003）的量化选股、持仓建议、逐日回测与本地看板。
规则驱动、数据本地、结果可复算——**不做自动交易，也不是投资建议**。

> 📖 **完整技术文档**：[docs/full-documentation.md](docs/full-documentation.md)（架构、数据流、API、部署、因子研究）

> 本项目基于 [sngyai/Sequoia-X](https://github.com/sngyai/Sequoia-X)（MIT）重构扩展：
> 替换了数据源、补了板块/涨跌停规则、加了推荐引擎、回测引擎、台账结算与看板。

---

## 它做什么

每个交易日 01:00 自动：

1. 把沪深主板 3000+ 只的日线补到最近一个已收盘交易日；
2. 用 6 个价格型策略（+1 个定增事件监控）在收盘数据上出信号；
3. 按"多策略共振 + 量价加减分"打分，做 ST / 次新 / 流动性 / 一字板过滤；
4. 用沪深300 的 MA20/MA60 决定当日总仓位上限；
5. 用风险预算法给出每只票的**权重、买入区间、止损、2R/3R 目标、持有期**；
6. 生成结构化计划 + Markdown 日报 + 飞书卡片，写入推荐台账；
7. 按 5/10/20 个交易日结算历史推荐，统计胜率；
8. 滚动重跑最近 3 个月回测，供看板展示。

结果既可以在本地看板看，也可以挂到自建工具箱里（见 `integrations/toolbox/`）。

---

## 快速开始

```bash
# 1. 依赖（Python 3.10+）
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

# 2. 配置
cp .env.example .env         # 填 FEISHU_WEBHOOK_URL（可选）

# 3. 初始化数据：日历 / 元数据 / 指数 + 全市场日线（约 35 分钟）
.venv/bin/python scripts/seed_data.py
.venv/bin/python scripts/fetch_history.py

# 4. 出今日策略（--dry-run 不落库、不推送）
.venv/bin/python daily.py --dry-run

# 5. 回测
.venv/bin/python -m sequoia_x.backtest.run --start 2026-01-01 --end 2026-12-08 \
    --initial-cash 100000 --name v2
.venv/bin/python scripts/verify_backtest.py --run-id <id>

# 6. 看板
.venv/bin/uvicorn sequoia_x.web.app:app --host 127.0.0.1 --port 8787
# 浏览器打开 http://127.0.0.1:8787
```

每天 01:00 自动跑（systemd timer 或 cron）：

```bash
sudo cp deploy/nightly.service deploy/nightly.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now nightly.timer
# 或者：0 1 * * * /path/scripts/nightly.sh
```

---

## 架构

```
新浪日线 ─┐
baostock  ─┼─► SQLite (data/sequoia_v2.db)
东财公告 ─┘        │
                   ├─ recommend/store.py     元数据 / 日历 / 指数 / 日线 / 台账
                   ├─ recommend/signals.py   宽表向量化：6 个策略 + 特征
                   ├─ recommend/scoring.py   共振打分 + 量价加减分
                   ├─ recommend/regime.py    沪深300 闸门 + 市场宽度
                   ├─ recommend/sizing.py    ATR 止损 / 风险预算 / 2R·3R
                   ├─ recommend/planner.py   generate_plan（回测与实盘共用）
                   ├─ recommend/report.py    Markdown 日报
                   ├─ backtest/*             成交模型 / 逐日模拟 / 指标 / 落库
                   └─ web/*                  FastAPI + 单页看板（本地 ECharts）
```

关键设计：**回测与实盘共用同一个 `generate_plan`**，避免"回测赚钱、实盘不赚"来自两套逻辑。

---

## 目录

```
daily.py                    每日任务入口（01:00）
scripts/
  seed_data.py              日历 / 元数据 / 指数
  fetch_history.py          全市场后复权日线（新浪，断点续跑）
  nightly.sh                夜间编排：daily + 滚动回测
  verify_backtest.py        回测四项自检（对账/成交价/T+1/现金）
sequoia_x/
  core/boards.py            板块与涨跌停（主板10%/ST5%/创业板科创板20%/北交所30%）
  core/config.py            配置（股票池、风险预算、成本、迭代参数）
  recommend/                推荐引擎（store/signals/scoring/regime/sizing/planner/report）
  backtest/                 回测（fills/simulator/metrics/store/run）
  web/                      看板（app/queries/static）
  strategy/                 原有的 7 个策略类（保留，供兼容/对照）
tests/                      79+ 个测试（含无未来函数测试）
deploy/                     systemd 单元与部署说明
integrations/toolbox/       可选：挂到自建工具箱的反向代理与入口页
docs/                       系统说明与策略迭代记录
```

---

## 策略

| 策略 | 条件（摘要） | 持有期 |
|---|---|---|
| Turtle | 突破前 20 日最高 + 成交额>1亿 + 阳线 + 真涨 | 20 日 |
| MaVolume | MA5 上穿 MA20 + 量>20日均量1.5倍 | 10 日 |
| HighTightFlag | 40日振幅>1.6 → 10日振幅<1.15 + 缩量 | 10 日 |
| LimitUpShakeout | 昨日涨停 + 今日收阴放量 + 不破昨收 | 5 日 |
| UptrendLimitDown | 多头排列 + 放量跌停 | 10 日 |
| RpsBreakout | 120日涨幅全市场分位≥90 + 距120日高点<10% | 20 日 |
| PrivatePlacement | 近 7 天定增公告（事件标签，不计分） | — |

**策略迭代（v2）的结论**：做了 8 组对照实验（关闭短线策略、2R 减半、移动止损、
清仓冷却、每日开仓上限、成本闸门、提高入选门槛），**没有一组能稳定超过旧口径**。
唯一正收益的组合（+6.01%）在参数邻域（±0.2 分 → −3.3% / −5.2%）和 2025 样本外
（+6.03% vs 基准 +21.19%）都不成立，判定为过拟合。

因此**默认参数保持旧口径**，但所有机制都保留为可配置项。完整实验数据与复现命令见
[docs/strategy-v2.md](docs/strategy-v2.md)。

### 三年回测（10 万本金，2023-12-01 ~ 2026-12-08）

| 指标 | 数值 |
|---|---|
| 总收益 | **+13.48%**（年化 +4.31%） |
| 最大回撤 | −22.53% |
| 夏普 | 0.23 |
| 胜率 / 盈亏比 | 32.7% / 1.13 |
| 平均仓位 | 36.4% |
| 沪深300 | +14.68%（超额 **−1.20%**，Beta 0.38） |

年度：2024 −7.05%、2025 +2.56%、2026 +17.29%。
完整成交/权益记录：[records/v1_3y/](records/v1_3y/summary.md)。

### 2026 全年回测（10 万本金，2026-01-05 ~ 12-08）

| 变体 | 收益 | 最大回撤 | 夏普 | 盈亏比 | 笔数 |
|---|---|---|---|---|---|
| 旧口径（默认） | −0.70% | −15.03% | −0.19 | 0.97 | 82 |
| 全特性 v2 | −5.78% | −10.08% | −1.41 | 0.74 | 108 |
| 低回撤（v3b） | −1.94% | −8.28% | −0.50 | 0.92 | 97 |
| 高门槛（v4） | +6.01% | −8.90% | 0.45 | 1.23 | 77 |
| 沪深300 | −15.34% | — | — | — | — |

> 高门槛一行的 +6.01% 不可信，原因见上方。
> 另：2026-12 新增的「行业动量」「60 日突破」经隔离回测为负（新信号归因 −3.4k ~ −7.9k），
> 已默认关闭。

---

## 数据口径与已知偏差

- **后复权价格是虚拟价**（茅台 11756 而非 1532），但乘性因子日内恒定，涨跌幅、止损、涨跌停判定都正确；只有股数不真实（回测用虚拟股数）。
- **幸存者偏差**：数据源不含退市股历史。
- **ST 只有当前状态**，没有历史快照。
- **样本**：一年 240 个交易日、几十到上百笔交易，只能证伪，不能证明策略有效。
- baostock 在并发拉取长历史后会被风控拉黑（错误 `10001011`），回填请走新浪通道。

---

## 免责声明

本项目仅用于研究与工程实践，**不构成任何投资建议**。历史回测不代表未来收益。
在投入真实资金前，请先纸上跟踪足够长的周期，并自行承担所有风险。
