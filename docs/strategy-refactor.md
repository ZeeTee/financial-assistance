# 策略管理与组合优化改造 · 交付说明

对应《Sequoia-X 策略管理与组合优化系统改造任务书》§19 四阶段与 §22.4 每阶段交付要求。
执行顺序遵循 §22.3：先核对仓库 → 设计 → 接口 → 适配 → 注册/参数 → 单策略 →
增量 → 剔除 → 贡献 → 报告 → 参数/样本外 → Web → LLM → 回归。

## 1. 修改/新增文件

| 文件 | 类型 | 说明 |
|---|---|---|
| `sequoia_x/strategy/core.py` | 新增 | `BaseStrategy`、`StrategySignal`、状态机、`StrategyRegistry`、参数版本、`bootstrap_registry` |
| `sequoia_x/strategy/builtin.py` | 新增 | `BreakoutQualityStrategy`（带参数，研究用，不进生产） |
| `sequoia_x/strategy/analytics.py` | 新增 | IC/RankIC/IC_IR/命中对比/分 regime/分月/Jaccard/组合指标/compare |
| `sequoia_x/strategy/experiments.py` | 新增 | `ExperimentSpec`、`ExperimentRunner`、`ExperimentManager`、四层贡献、落库 |
| `sequoia_x/strategy/parameter_search.py` | 新增 | 参数网格（上限）、IS/OOS、邻域稳定性 |
| `sequoia_x/strategy/score_factors.py` | 新增 | 评分加减分项验证（分桶收益 + 规则 lift/判定） |
| `sequoia_x/strategy/validation.py` | 新增 | 时间切分、滚动窗口、费用×2 压力 |
| `sequoia_x/strategy/report.py` | 新增 | Markdown 报告与产物落盘 |
| `sequoia_x/strategy/__init__.py` | 新增 | 包导出 |
| `scripts/strategy_experiment.py` | 新增 | CLI：创建+运行五类实验 |
| `scripts/run_experiment.py` | 新增 | 执行已创建实验（API 后台调用） |
| `scripts/score_factor_check.py` | 新增 | CLI：评分项验证并打印 |
| `sequoia_x/recommend/store.py` | 修改 | 新增 7 张表 + `signal_universe`；迁移补 `ref_close` |
| `sequoia_x/recommend/factor_analytics.py` | 修改 | 回扫同时写全市场快照；`settle_signal_universe` |
| `sequoia_x/recommend/_signal_engine.py` | 修改 | 研究策略注入（`extra_strategies` / `strategy_params`），生产默认空 |
| `sequoia_x/recommend/scoring.py` | 修改 | `parse_weights` + 权重覆盖（空=注册表默认） |
| `sequoia_x/recommend/planner.py` | 修改 | 传入权重覆盖（`settings.strategy_weights`） |
| `sequoia_x/core/config.py` | 修改 | 新增 `strategy_weights`，默认空 |
| `sequoia_x/web/app.py` | 修改 | 12 个策略/实验 API |
| `sequoia_x/web/static/index.html` | 修改 | 新增「🧪 策略研究」页 |
| `tests/test_strategy_core.py` | 新增 | 15 例 |
| `tests/test_experiments_unit.py` | 新增 | 15 例 |
| `tests/test_strategy_api.py` | 新增 | 10 例 |
| `docs/full-documentation.md` | 修改 | 新增 §10.5 章节、表清单、API 表 |
| `docs/CONTEXT.md` | 修改 | 模块地图与坑位 |

## 2. 数据库变化（只增不删，向后兼容）

- `strategy_registry`（`strategy_id+version` 唯一）
- `strategy_parameters`（参数版本 + `params_hash`）
- `strategy_status_history`（状态变更留痕）
- `strategy_experiments` / `strategy_experiment_metrics`
- `strategy_contribution`
- `strategy_signal_history`（预留，带唯一索引）
- `signal_universe`（全市场逐日快照，供 IC/RankIC 对照）

迁移方式复用现有 `CREATE TABLE IF NOT EXISTS` + `_migrate()`（`ALTER TABLE ADD COLUMN`）；
重复初始化幂等，不删除、不改写历史推荐表。

## 3. API 变化

策略：`GET /api/strategies`、`GET /api/strategies/{id}`、`GET .../parameters`、
`PATCH .../status`。
实验：`POST /api/experiments`、`POST .../run`、`GET /api/experiments`、
`GET .../{id}`、`.../metrics`、`.../contribution`、`.../report`、`.../cancel`、
`POST /api/experiments/parameter-search`。

状态变更校验流转并记历史；运行中实验不可取消；实验执行走子进程，不阻塞 Web。

## 4. 对原有推荐流程的影响

- `daily.py` 仍只读 `settings.disabled_strategies`；`strategy_weights` 默认空 →
  评分与推荐结果**不变**。
- 研究策略（`breakout_quality`）**不注册**到 `SIGNAL_REGISTRY`，仅实验时注入引擎。
- 注册中心是研究侧事实来源，`sync_from_config` 对齐生产配置并报告漂移，
  但不会自动把实验策略提升为 ACTIVE。
- 回测口径未改：所有 A/B 复用同一 `Simulator` / 成交模型 / 成本。

## 5. 验收流程对照（§21）

| 步骤 | 实现 | 入口 |
|---|---|---|
| 注册策略 | `StrategyRegistry.register`（`breakout_quality` 已 EXPERIMENTAL） | 看板/`bootstrap_registry` |
| 设置参数 | `validate_params` + `save_parameters`（版本/哈希） | `GET .../parameters` |
| 单策略实验 | 独立回测 + IC/RankIC/命中对比 | `--type single` |
| 组合增量实验 | A/B + 增量选股 + 重叠 | `--type incremental` |
| 参数实验 | 网格 + IS/OOS + 邻域 | `--type parameter` |
| Markdown 报告 | `reports/experiments/<sid>/<exp>/summary.md` | `.../report` |
| 人工决定 | 报告结论勾选，不自动改配置 | 人工 |

## 6. 测试

`tests/` 新增 40 例（接口/状态机/参数/指标/网格/切分/报告/落库/API），
全套回归见提交说明。

## 7. 尚未解决 / 第一版边界

- 独立策略组合模式（§8.2 模式二）未实现，实验记录显式标注 `signal_enhance`。
- block bootstrap / 时间序列相关性修正未做（§10.3）。
- `strategy_signal_history` 只有写入接口，尚未有批量回填脚本。
- 参数实验每组合跑 IS/OOS 两次回测，长区间耗时较长，建议后台执行。
- 未实现贝叶斯优化、自动机器学习、分布式实验（§20 明确不做）。
