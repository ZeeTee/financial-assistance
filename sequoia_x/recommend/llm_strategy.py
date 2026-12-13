"""LLM 策略生成与复盘模块。

职责：
- 把量化特征 + 候选池组装成结构化 Prompt
- 调用 LLM（OpenAI 兼容 API）生成交易策略 JSON
- 校验 LLM 输出：数值字段必须与 Python 计算一致，偏差 >5% 则覆盖
- 晚间复盘：对比计划 vs 实际，生成归因分析

核心原则：Python 算数，LLM 说话。所有进入订单的数字来自确定性代码。
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime

from openai import OpenAI

logger = logging.getLogger(__name__)


@dataclass
class LLMOrder:
    """LLM 生成的单笔订单（经 Python 校验后的最终版本）。"""
    symbol: str
    name: str
    action: str  # buy / sell / hold
    weight_pct: float
    entry_low: float
    entry_high: float
    stop: float
    target1: float
    target2: float
    horizon_days: int
    thesis: str
    risks: list[str] = field(default_factory=list)
    invalidation: str = ""
    llm_raw_weight: float = 0.0  # LLM 原始输出，用于审计
    overridden: bool = False     # 是否被 Python 覆盖过


@dataclass
class LLMPlan:
    """LLM 生成的完整日度策略。"""
    as_of: str
    trade_date: str
    market_comment: str
    orders: list[LLMOrder]
    risk_warning: str
    model_used: str
    tokens_used: int
    created_at: str
    raw_response: str  # LLM 原始 JSON，供审计


@dataclass
class LLMReview:
    """晚间复盘结果。"""
    date: str
    review_text: str
    adjustments: list[str]
    model_used: str
    tokens_used: int
    created_at: str


@dataclass
class LLMHoldReview:
    """持仓审查结果。"""
    reviews: list[dict]  # 每只持仓的 LLM 增强审查
    summary: str         # 整体持仓评估
    model_used: str
    tokens_used: int
    created_at: str


class LLMStrategyEngine:
    """LLM 策略引擎：生成 + 校验 + 复盘。"""

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, max_tokens: int = 4096, temperature: float = 0.3):
        self.base_url = base_url or os.environ.get("LLM_BASE_URL", "")
        self.api_key = api_key or os.environ.get("QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "qwen3.7-plus")
        self.max_tokens = int(os.environ.get("LLM_MAX_TOKENS", str(max_tokens)))
        self.temperature = float(os.environ.get("LLM_TEMPERATURE", str(temperature)))

        if not self.base_url or not self.api_key:
            raise ValueError("LLM_BASE_URL 和 QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY 必须配置")

        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    # ── 晨间策略生成 ──

    def generate_plan(
        self,
        candidates: list[dict],
        market_state: dict,
        positions: list[dict],
        factor_stats: dict,
        settings,
    ) -> LLMPlan:
        """根据量化特征生成交易策略。

        Args:
            candidates: 候选股票特征列表（来自 FeatureEngine.compute）
            market_state: 市场状态（regime, breadth 等）
            positions: 当前持仓列表
            factor_stats: 因子历史有效性统计
            settings: Settings 对象
        """
        prompt = self._build_plan_prompt(candidates, market_state, positions, factor_stats, settings)

        response = self._call_llm(prompt)
        msg = response.choices[0].message
        parsed = self._parse_plan_response(msg.content, response.model, response.usage)

        # Python 校验层：覆盖 LLM 的数值偏差（用市场闸门的真实仓位上限）
        exposure_cap = float(market_state.get("max_exposure_pct", 80)) / 100.0
        validated_orders = self._validate_orders(
            parsed.get("orders", []), candidates, settings, exposure_cap
        )

        return LLMPlan(
            as_of=parsed.get("as_of", ""),
            trade_date=parsed.get("trade_date", ""),
            market_comment=parsed.get("market_comment", ""),
            orders=validated_orders,
            risk_warning=parsed.get("risk_warning", ""),
            model_used=response.model or self.model,
            tokens_used=(response.usage.total_tokens if response.usage else 0),
            created_at=datetime.now().isoformat(timespec="seconds"),
            raw_response=msg.content or "",
        )

    # ── 晚间复盘 ──

    def generate_review(
        self,
        plan: dict,
        execution: dict,
        pnl_summary: dict,
    ) -> LLMReview:
        """对比计划与实际执行，生成复盘分析。"""
        prompt = self._build_review_prompt(plan, execution, pnl_summary)
        response = self._call_llm(prompt)
        msg = response.choices[0].message
        parsed = self._parse_review_response(msg.content)

        return LLMReview(
            date=parsed.get("date", ""),
            review_text=parsed.get("review", ""),
            adjustments=parsed.get("adjustments", []),
            model_used=response.model or self.model,
            tokens_used=(response.usage.total_tokens if response.usage else 0),
            created_at=datetime.now().isoformat(timespec="seconds"),
        )

    # ── 持仓审查 ──

    def generate_hold_review(self, position_reviews: list[dict], market_state: dict) -> LLMHoldReview:
        """对每只持仓进行 LLM 增强审查，给出持有/减仓/清仓建议。"""
        if not position_reviews:
            return LLMHoldReview(
                reviews=[], summary="无持仓", model_used=self.model,
                tokens_used=0, created_at=datetime.now().isoformat(timespec="seconds"),
            )

        prompt = self._build_hold_prompt(position_reviews, market_state)
        response = self._call_llm(prompt)
        msg = response.choices[0].message
        raw = msg.content or ""

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            # Try extracting JSON block
            import re
            m = re.search(r"```json\s*(.*?)\s*```", raw, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(1))
                except json.JSONDecodeError:
                    parsed = {}
            else:
                parsed = {}

        llm_reviews = parsed.get("reviews", [])
        # Merge LLM analysis into rule-based reviews
        merged = []
        llm_map = {r.get("symbol"): r for r in llm_reviews}
        for pr in position_reviews:
            sym = pr["symbol"]
            llm_r = llm_map.get(sym, {})
            merged.append({
                **pr,
                "llm_action": llm_r.get("action", pr["action"]),
                "llm_reason": llm_r.get("reason", ""),
                "llm_confidence": llm_r.get("confidence", "medium"),
            })

        return LLMHoldReview(
            reviews=merged,
            summary=parsed.get("summary", ""),
            model_used=response.model or self.model,
            tokens_used=(response.usage.total_tokens if response.usage else 0),
            created_at=datetime.now().isoformat(timespec="seconds"),
        )

    def _build_hold_prompt(self, reviews: list[dict], market_state: dict) -> str:
        regime = market_state.get("regime", "unknown")
        max_exp = market_state.get("max_exposure_pct", 80)
        reviews_json = json.dumps(reviews, ensure_ascii=False, default=str)
        return f"""## 持仓审查请求

当前市场: {regime}，仓位上限 {max_exp}%

## 持仓详情（规则引擎已做初步判定）
{reviews_json}

## 你的任务
对每只持仓给出独立判断：
1. action: hold（继续持有）/ reduce（减半仓）/ close（清仓）
2. reason: 50字以内的理由，引用具体数据
3. confidence: high / medium / low

注意：
- 如果买入信号全部失效且亏损，倾向于 close
- 如果盈利且信号仍在，倾向于 hold
- 如果接近止损线，提醒风险但不必恐慌卖出
- 考虑市场整体环境（regime）对个股的影响

输出 JSON 格式：
{{"reviews": [{{"symbol": "...", "action": "hold|reduce|close", "reason": "...", "confidence": "high|medium|low"}}], "summary": "整体持仓评估一句话"}}"""

    # ── LLM 调用 ──

    def _call_llm(self, prompt: str) -> object:
        """调用 LLM API，带重试。"""
        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                )
                return response  # Return full ChatCompletion, not just message
            except Exception as e:
                logger.warning(f"LLM call attempt {attempt+1} failed: {e}")
                if attempt == 2:
                    raise
        raise RuntimeError("LLM call failed after 3 attempts")

    # ── Prompt 构建 ──

    def _build_plan_prompt(self, candidates, market_state, positions, factor_stats, settings) -> str:
        max_exp = market_state.get("max_exposure_pct", 80) / 100.0
        max_single = getattr(settings, "max_single_weight", 0.15)

        cand_json = json.dumps(candidates[:15], ensure_ascii=False, default=str)
        pos_json = json.dumps(positions[:10], ensure_ascii=False, default=str)
        stats_json = json.dumps(factor_stats, ensure_ascii=False, default=str)

        return f"""## 今日市场状态
- 沪深300: {market_state.get('csi300_close')} (MA20={market_state.get('ma20')}, MA60={market_state.get('ma60')})
- 判定: {market_state.get('regime')}，仓位上限 {max_exp*100:.0f}%
- 宽度: 涨{market_state.get('breadth',{}).get('up')}/跌{market_state.get('breadth',{}).get('down')}，涨停{market_state.get('breadth',{}).get('limit_up')}

## 当前持仓
{pos_json}

## 候选股票 Top 15（按综合评分排序）
{cand_json}

## 因子历史有效性（近60日）
{stats_json}

## 约束
- 单票权重 ≤ {max_single*100:.0f}%
- 总权重 ≤ {max_exp*100:.0f}%
- 最多 {getattr(settings, 'max_positions', 8)} 只
- stop/target 必须使用候选数据中的值，不得自行编造
- thesis 必须引用具体特征值

请输出 JSON：
{{
  "as_of": "信号日",
  "trade_date": "执行日",
  "market_comment": "今日市场简评（50字内）",
  "orders": [
    {{
      "symbol": "...",
      "action": "buy",
      "weight_pct": 0.10,
      "thesis": "买入理由（引用特征值）",
      "risks": ["风险1"],
      "invalidation": "失效条件"
    }}
  ],
  "risk_warning": "需要特别注意的风险"
}}"""

    def _build_review_prompt(self, plan, execution, pnl_summary) -> str:
        return f"""## 今日计划
{json.dumps(plan, ensure_ascii=False, default=str)[:2000]}

## 实际执行
{json.dumps(execution, ensure_ascii=False, default=str)[:2000]}

## 盈亏摘要
{json.dumps(pnl_summary, ensure_ascii=False, default=str)}

请输出 JSON：
{{
  "date": "今日日期",
  "review": "复盘分析（200字内）：哪些决策正确/错误，未预见的风险",
  "adjustments": ["明日需调整的要点1", "要点2"]
}}"""

    # ── 响应解析 ──

    def _parse_plan_response(self, content: str, model: str, usage) -> dict:
        """从 LLM 响应中提取 JSON。"""
        try:
            # 尝试直接解析
            return json.loads(content)
        except json.JSONDecodeError:
            # 尝试提取 ```json 块
            import re
            match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            if match:
                return json.loads(match.group(1))
            raise ValueError(f"Cannot parse LLM response as JSON: {content[:200]}")

    def _parse_review_response(self, content: str) -> dict:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            import re
            match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            if match:
                return json.loads(match.group(1))
            return {"review": content, "adjustments": []}

    # ── 校验层（核心安全机制）──

    def _validate_orders(self, llm_orders: list[dict], candidates: list[dict], settings,
                         exposure_cap: float = 0.8) -> list[LLMOrder]:
        """校验 LLM 输出的订单，数值偏差 >5% 则以 Python 计算为准。"""
        cand_map = {c["symbol"]: c for c in candidates}
        validated = []

        for raw in llm_orders:
            sym = raw.get("symbol", "")
            cand = cand_map.get(sym)

            if not cand:
                logger.warning(f"LLM ordered unknown symbol {sym}, skipping")
                continue

            # Python 计算的权威值：优先用候选数据中的 sizing 结果，否则从特征重新计算
            close = float(cand.get("close", 0))
            atr = float(cand.get("atr14_pct", 0.05)) * close if cand.get("atr14_pct") else close * 0.05
            py_stop = float(cand.get("stop", 0)) or round(close * (1 - min(max(2 * atr / close, 0.04), 0.08)), 2)
            py_target1 = float(cand.get("target1", 0)) or round(close + 2 * (close - py_stop), 2)
            py_target2 = float(cand.get("target2", 0)) or round(close + 3 * (close - py_stop), 2)
            py_entry_low = float(cand.get("entry_low", 0)) or round(close * 0.985, 2)
            py_entry_high = float(cand.get("entry_high", 0)) or round(close * 1.02, 2)
            py_weight = float(raw.get("weight_pct", 0))
            max_single = getattr(settings, "max_single_weight", 0.15)

            # 校验并覆盖
            overridden = False
            llm_weight = py_weight

            if py_weight > max_single:
                py_weight = max_single
                overridden = True

            if py_weight < 0.01:
                logger.warning(f"LLM weight too small for {sym}: {py_weight}, skipping")
                continue

            # stop/target 必须用 Python 值
            order = LLMOrder(
                symbol=sym,
                name=str(cand.get("name", "")),
                action=str(raw.get("action", "buy")),
                weight_pct=round(py_weight, 4),
                entry_low=round(py_entry_low, 2),
                entry_high=round(py_entry_high, 2),
                stop=round(py_stop, 2),
                target1=round(py_target1, 2),
                target2=round(py_target2, 2),
                horizon_days=int(cand.get("horizon_days", 10)),
                thesis=str(raw.get("thesis", "")),
                risks=list(raw.get("risks", [])),
                invalidation=str(raw.get("invalidation", "")),
                llm_raw_weight=llm_weight,
                overridden=overridden,
            )
            validated.append(order)

        # 总权重不超过市场闸门（deep_bear 时为 0，此时任何订单都应被清空）
        max_exp = max(0.0, min(exposure_cap, 1.0))
        total = sum(o.weight_pct for o in validated)
        if total > max_exp and total > 0:
            scale = max_exp / total
            for o in validated:
                o.weight_pct = round(o.weight_pct * scale, 4)

        # 缩放后可能出现 0 权重的"僵尸订单"（例如闸门 0%），必须二次过滤
        validated = [o for o in validated if o.weight_pct >= 0.01]

        return validated


SYSTEM_PROMPT = """你是 A 股交易策略分析师。你的职责是基于量化特征数据生成交易建议。

严格规则：
1. 你只能引用输入数据中的数值，绝不编造价格、仓位、止损等数字
2. 每个结论必须能追溯到具体特征字段名和数值
3. 输出必须是合法 JSON，不要包含注释或额外文本
4. 如果候选池中没有可信标的，返回空 orders 并说明原因
5. thesis 要简洁（50字内），risks 列出 1-3 条具体风险
6. invalidation 必须是可观测的条件（如"收盘跌破 XX 元"）"""
