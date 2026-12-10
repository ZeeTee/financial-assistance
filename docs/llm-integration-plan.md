# 量化 + LLM 闭环交易系统重构规划

> 目标：每个交易日凌晨自动生成交易策略（买/卖/持有），晚间自动复核并更新看板，由大模型基于量化统计结果进行策略分析。

---

## 一、系统架构总览

```
┌─────────────────────────────────────────────────────────────┐
│                    每日自动化流水线                           │
├──────────────┬──────────────────┬───────────────────────────┤
│  01:00 晨间  │   盘中（可选）    │      20:00 晚间复核       │
├──────────────┼──────────────────┼───────────────────────────┤
│ 1.数据同步   │  实时监控持仓    │ 1.拉取当日收盘数据        │
│ 2.量化特征   │  止损/止盈预警   │ 2.匹配当日计划 vs 实际    │
│ 3.LLM 分析  │                  │ 3.计算盈亏/归因           │
│ 4.生成策略   │                  │ 4.LLM 复盘分析            │
│ 5.推送飞书   │                  │ 5.更新看板/台账           │
└──────────────┴──────────────────┴───────────────────────────┘
```

### 核心原则

1. **数值计算全在 Python**：所有价格、仓位、止损、收益率、因子值均由确定性代码计算，LLM 不参与任何算术。
2. **LLM 只做三件事**：
   - 解读量化统计结果（"融资余额增 5% 的股票 T+1 胜率 52%，建议关注"）
   - 生成自然语言策略报告（买入理由、风险提示、失效条件）
   - 晚间复盘归因（"今日亏损主因是 XX 板块回调，与预期不符"）
3. **点时严格对齐**：所有信号只用 T 日及之前数据，T+1 才能执行。
4. **可回测、可验证**：LLM 的输出结构化存储，事后可追溯每次决策的依据。

---

## 二、数据层扩展

### 2.1 已有数据

| 数据 | 来源 | 历史 | 用途 |
|---|---|---|---|
| 日线（后复权） | 新浪 | 全历史 | 技术信号、收益计算 |
| 行业分类 | baostock | 当前 | 行业轮动、分散 |
| 龙虎榜 | 东财数据中心 | 3年+ | 事件研究（已证伪） |
| 指数 | baostock | 2023-06+ | 市场闸门、基准 |

### 2.2 新增数据（本次）

| 数据 | 来源 | 回填成本 | 用途 |
|---|---|---|---|
| 融资融券明细 | 东财数据中心 | ~25分钟/3年 | 杠杆资金流向因子 |
| 大宗交易 | 东财数据中心 | ~5分钟/3年 | 折价率、机构动向 |
| 高管增减持 | 东财数据中心 | ~2分钟 | 内部人信号 |
| 北向资金 | 东财数据中心 | 即时 | 外资流向 |

### 2.3 前向积累数据

| 数据 | 原因 | 积累周期 |
|---|---|---|
| 涨停池 | 东财只保留近期 | 3-6个月 |
| 个股资金流 | 120日滚动窗口 | 6个月 |

---

## 三、量化特征工程

将所有原始数据转化为**标准化数值特征**，供 LLM 消费：

```python
# 每只股票每日的特征向量（示例）
{
    "symbol": "600519",
    "date": "2026-12-08",
    
    # 技术面
    "ma5_ma20_cross": 1,          # 金叉=1, 死叉=-1, 无=0
    "dist_high_60d": -0.023,      # 距60日高点距离
    "atr14_pct": 0.025,           # ATR/收盘价
    "vol_ratio": 1.8,             # 量比
    
    # 资金面
    "fin_bal_chg5_pct": 3.2,      # 融资余额5日变化率
    "lhb_net_ratio_pct": 0.15,    # 龙虎榜净买/流通市值
    "block_trade_premium": -0.02, # 大宗折价率
    "north_hold_chg": 0.001,      # 北向持股变化
    
    # 基本面（快照）
    "pe_ttm": 28.5,
    "roe_ttm": 0.18,
    
    # 策略命中
    "hit_turtle": true,
    "hit_rps": true,
    "score": 2.8,
    
    # 市场状态
    "market_regime": "weak_bull",
    "csi300_ma20_position": "above",
}
```

**关键**：这些特征全部由 Python 计算，存入 SQLite `features` 表，LLM 只读取不修改。

---

## 四、LLM 集成设计

### 4.1 晨间策略生成（01:00）

**输入给 LLM 的 Prompt 模板**：

```
你是 A 股交易策略分析师。以下是今日候选股票的量化特征摘要：

【市场状态】
- 沪深300: {csi300_close} (MA20={ma20}, MA60={ma60})
- 判定: {regime}，仓位上限 {max_exposure}%
- 宽度: 涨{up}/跌{down}，涨停{limit_up}

【候选股票 Top 10】（按综合评分排序）
{candidates_json}

【历史因子有效性】（最近60个交易日统计）
- 融资余额增 >3%: T+1 胜率 {win_rate}%，超额 {excess}%
- RPS>90: T+5 胜率 {win_rate}%，超额 {excess}%
- ...

请输出 JSON 格式的交易策略：
{
  "orders": [
    {
      "symbol": "...",
      "action": "buy|sell|hold",
      "weight_pct": ...,
      "entry_zone": [low, high],
      "stop": ...,
      "target": ...,
      "thesis": "一句话买入/持有理由",
      "risks": ["风险1", "风险2"],
      "invalidation": "失效条件"
    }
  ],
  "market_comment": "今日市场简评",
  "risk_warning": "需要特别注意的风险"
}

规则：
1. weight_pct 必须 ≤ {max_single_weight}，总和 ≤ {max_exposure}
2. stop/target 必须使用提供的数值，不得自行编造
3. thesis 必须引用具体特征值（如"融资余额5日增3.2%"）
4. 若无可信候选，返回空 orders 并说明原因
```

**Python 侧处理**：
1. 解析 LLM 返回的 JSON
2. **校验**：weight/stop/target 是否在合理范围、是否与量化计算一致
3. **覆盖**：若 LLM 给出的数值与 Python 计算偏差 >5%，以 Python 为准
4. 落库 `daily_plan` 表

### 4.2 晚间复核（20:00）

**输入**：
- 今日计划（晨间生成的 orders）
- 今日实际行情（OHLC、成交量）
- 持仓变动（哪些成交了、哪些没成交、哪些触发了止损）
- 当日盈亏

**Prompt**：
```
以下是今日交易执行情况：
{execution_summary}

请分析：
1. 哪些决策正确/错误？为什么？
2. 是否有未预见的风险事件？
3. 明日需要调整的策略要点
输出 JSON: {review: "...", adjustments: [...]}
```

---

## 五、数据库扩展

```sql
-- 量化特征（每日每票）
CREATE TABLE features (
    date TEXT, symbol TEXT,
    ma5_ma20_cross INTEGER, dist_high_60d REAL, atr14_pct REAL, vol_ratio REAL,
    fin_bal_chg5_pct REAL, lhb_net_ratio REAL, block_trade_premium REAL,
    hit_turtle INTEGER, hit_rps INTEGER, score REAL,
    PRIMARY KEY (date, symbol)
);

-- LLM 生成的每日策略
CREATE TABLE llm_plan (
    date TEXT PRIMARY KEY,
    market_comment TEXT,
    orders_json TEXT,      -- LLM 原始输出
    validated_orders TEXT, -- Python 校验后的最终版本
    model_used TEXT,
    tokens_used INTEGER,
    created_at TEXT
);

-- 晚间复核
CREATE TABLE llm_review (
    date TEXT PRIMARY KEY,
    execution_summary TEXT,
    review_text TEXT,
    adjustments_json TEXT,
    model_used TEXT,
    created_at TEXT
);

-- 策略效果追踪（LLM 决策 vs 纯规则决策对比）
CREATE TABLE strategy_comparison (
    date TEXT, symbol TEXT,
    rule_signal INTEGER,    -- 纯规则是否发出信号
    llm_action TEXT,        -- LLM 决策
    actual_ret_1d REAL,     -- 次日实际收益
    llm_correct INTEGER     -- LLM 判断是否正确
);
```

---

## 六、实施路线图

### Phase 1: 数据基础设施（1-2天）
- [x] 龙虎榜回填 + 因子验证（已完成，结论：不可交易）
- [ ] 两融回填 + 因子验证（进行中）
- [ ] 大宗交易 / 高管增减持回填
- [ ] 特征工程管道（每日自动计算 features 表）

### Phase 2: LLM 集成（2-3天）
- [ ] 选定 LLM 提供商（DeepSeek / OpenRouter / 本地 Ollama）
- [ ] 实现 Prompt 模板 + JSON 解析 + 校验逻辑
- [ ] 晨间策略生成 pipeline
- [ ] 晚间复核 pipeline
- [ ] 单元测试：校验逻辑、JSON 解析容错

### Phase 3: 看板升级（1-2天）
- [ ] 新增"LLM 策略"tab：展示当日 LLM 生成的策略 + 校验结果
- [ ] 新增"晚间复核"tab：展示 LLM 复盘分析
- [ ] 新增"策略对比"tab：LLM vs 纯规则的胜率/收益对比
- [ ] API 端点扩展

### Phase 4: 闭环验证（持续）
- [ ] 纸上跟踪 30 个交易日
- [ ] 统计 LLM 决策的增量价值（vs 纯规则）
- [ ] 根据反馈迭代 Prompt

---

## 七、风险控制

1. **LLM 幻觉防护**：所有数值字段（price/weight/stop）由 Python 计算，LLM 只能引用不能生成；校验层强制覆盖异常值。
2. **成本控制**：单次策略生成约 2k input + 1k output tokens，DeepSeek 成本 < ¥0.01/次；每日两次 < ¥0.02。
3. **降级机制**：LLM 调用失败/超时/解析失败 → 自动回退到纯规则策略，不影响每日运行。
4. **审计日志**：每次 LLM 调用的 prompt/response/token/cost 全部落库，可追溯。

---

## 八、与现有系统的关系

| 现有模块 | 保留/改造 | 说明 |
|---|---|---|
| `recommend/signals.py` | 保留 | 技术信号继续作为特征输入 |
| `recommend/scoring.py` | 保留 | 评分作为 LLM 参考，不再直接决定入选 |
| `recommend/planner.py` | 改造 | 增加 LLM 策略合并逻辑 |
| `backtest/simulator.py` | 保留 | 用于回测 LLM 策略的历史表现 |
| `web/` | 扩展 | 新增 LLM 相关页面 |
| `daily.py` | 改造 | 拆分为 morning/evening 两个入口 |

---

## 九、成功标准

- 晨间策略生成 < 3 分钟（含 LLM 调用）
- 晚间复核 < 2 分钟
- LLM 决策 vs 纯规则：胜率提升 ≥3pp 或 夏普提升 ≥0.1
- 连续 30 日无 LLM 导致的异常交易（止损/仓位违规）
