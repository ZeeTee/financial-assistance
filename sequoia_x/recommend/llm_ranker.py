"""LLM 二次筛选（优化方案 §5、§11）：LLM 是「候选股分析员」，不是交易执行者。

职责边界：
- LLM 只在 **统一候选池** 内对每只股票给出 keep / watch / reject、相对排序、证据和风险标签；
- LLM **不**输出仓位、买入价、止损价、目标价——这些全部由 Python（sizing）计算；
- LLM 不能新增候选池之外的股票；校验层会丢弃未知代码、去重、补漏项。

失败降级（§5.5）：超时 / 非法 JSON / Schema 错误 → 抛 LLMRankingError，
由调用方按 ``settings.llm_fail_open_to_rule`` 决定是否回退到纯规则策略。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime

import logging

logger = logging.getLogger(__name__)

DECISIONS = ("keep", "watch", "reject")
CONFIDENCE = ("low", "medium", "high")

# 受控风险标签（§5.3 risk_flags）：LLM 只能从中选，自由文本会被丢弃
RISK_FLAGS = {
    "short_term_extended",      # 短期涨幅过大 / 过热
    "far_from_ma",              # 远离均线
    "high_volatility",          # 波动异常
    "low_liquidity",            # 成交额偏低
    "weak_relative_strength",   # 相对强度偏弱
    "correlated_signals",       # 多个信号表达同一趋势
    "data_quality_issue",       # 数据缺失或异常
    "unfavorable_market",       # 市场状态不利
    "industry_concentrated",    # 行业集中
}

RANK_PROMPT_VERSION = "rank-v2"

# 模型经常不按枚举写标签，而是写中文同义语。与其全部丢弃（丢掉真实风险信号），
# 不如把常见说法映射回受控词表；映射不到的保留在 free_text_note 里不进 risk_flags。
RISK_FLAG_ALIASES = {
    "short_term_extended": ("过热", "过延伸", "延伸", "加速", "涨幅偏大", "涨幅已累积",
                            "追高", "短期涨", "偏离ma", "脱离均线", "抛物线", "极端",
                            "均值回归", "高位", "过快", "5日涨", "20日涨"),
    "correlated_signals": ("同源", "单一证据", "重复信号", "信号同源"),
    "high_volatility": ("波动", "振幅"),
    "weak_relative_strength": ("rps略低", "rps相对偏低", "动能弱", "动能减弱", "score偏低", "动能"),
    "low_liquidity": ("流动性", "成交额", "量能不足"),
    "data_quality_issue": ("数据缺失", "未提供", "不可验证", "缺乏可比"),
    "unfavorable_market": ("市场状态", "板块波动", "空头"),
    "industry_concentrated": ("行业集中", "板块集中"),
    "far_from_ma": ("ma5明显偏离", "远离均线"),
}
_ALIASES = {kw: tag for tag, kws in RISK_FLAG_ALIASES.items() for kw in kws}


def _normalize_risk_flag(flag) -> tuple[str | None, str | None]:
    """返回 (受控标签 or None, 原文 or None)。"""
    f = str(flag).strip()
    if not f:
        return None, None
    low = f.lower()
    if low in RISK_FLAGS:
        return low, None
    for kw, tag in _ALIASES.items():
        if kw in f:
            return tag, f if f != tag else None
    return None, f

RANK_SYSTEM_PROMPT = """你是一名量化选股研究员，不是交易执行代理。
任务：在输入的合格候选股票中，进行相对质量分析，并为每只股票返回 keep、watch 或 reject。

约束：
1. 只能分析输入候选池中的股票，不得新增股票。
2. 只能使用输入提供的字段和历史统计，不得编造新闻、财报或资金流信息。
3. 每个关键判断必须引用输入字段作为证据（field + value）。
4. 不得输出仓位、买入价、止损价、目标价或确定性收益预测。
5. 识别重复信号：多个高度相关的信号同时命中，不算多条独立证据。
6. 样本不足、数据异常或历史统计不稳定时，降低置信度并明确说明。
7. 输出必须符合指定 JSON Schema，不输出 Markdown、代码围栏或额外文本。
8. 结果是研究筛选意见，不是投资建议或自动交易指令。

决策定义：
- keep：综合质量在候选池内靠前，证据支持，无重大风险。
- watch：有亮点但有明显不确定性或风险，暂不优先。
- reject：存在明确风险或证据不足，不建议进入计划。

排序（rank）：1 = 最优，候选池内不得重复、不得越界。排序是相对分析结果，不是概率。"""

# 字段字典（§5.6）：告诉模型每个字段的含义、单位、窗口和正负方向
FIELD_DICTIONARY = """字段说明：
- score: 规则综合分（越高越好，已含信号权重与量价加减分）
- strategies: 命中的信号列表（可能高度相关，注意去重）
- rps: 120 日涨幅在全市场的分位（0–100，越高越强）
- pct1d / pct5 / pct20: 近 1 / 5 / 20 个交易日涨跌幅（%）
- ma5 / ma20 / ma60: 5 / 20 / 60 日均线（后复权价）
- dist_high60: 收盘价相对 60 日最高价的距离（≤0，越接近 0 越贴近高点）
- atr14_pct: 14 日 ATR 占价格比例（越高波动越大）
- vol_ratio: 当日成交量 / 20 日均量
- turnover_amt: 当日成交额（元）
- close: 当日收盘价（后复权）
- data_quality_flags: 数据质量标签，非空表示需要谨慎"""

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "market_view": {"type": "string"},
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "decision": {"type": "string", "enum": list(DECISIONS)},
                    "rank": {"type": "integer", "minimum": 1},
                    "confidence": {"type": "string", "enum": list(CONFIDENCE)},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "field": {"type": "string"},
                                "value": {},
                                "reason": {"type": "string"},
                            },
                            "required": ["field", "value", "reason"],
                        },
                    },
                    "risk_flags": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["symbol", "decision", "rank", "confidence", "evidence", "reason"],
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["decisions"],
}


class LLMRankingError(RuntimeError):
    """LLM 二次筛选失败（调用层或输出校验层）。调用方据此决定是否降级。"""


@dataclass
class CandidateDecision:
    symbol: str
    decision: str
    rank: int
    confidence: str
    evidence: list[dict] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    reason: str = ""
    free_text_flags: list[str] = field(default_factory=list)   # 映射不到受控词表的原文


@dataclass
class LLMRanking:
    as_of: str
    decisions: dict[str, CandidateDecision]       # symbol → decision（已校验、已去重）
    kept: list[str]                               # keep 的 symbol，按 rank 排序
    market_view: str
    summary: str
    model_used: str
    tokens_used: int
    prompt_version: str
    raw_response: str
    warnings: list[str] = field(default_factory=list)   # 校验时丢弃/修正了什么
    latency_ms: int = 0
    created_at: str = ""

    def to_rows(self, run_id: int) -> list[tuple]:
        """转成 candidate_decision 表的行。"""
        return [
            (run_id, d.symbol, d.decision, d.rank, d.confidence,
             json.dumps(d.evidence, ensure_ascii=False),
             json.dumps(d.risk_flags, ensure_ascii=False),
             d.reason)
            for d in self.decisions.values()
        ]


class LLMRanker:
    """对统一候选池做 keep/watch/reject 二次筛选。"""

    def __init__(self, client=None, model: str | None = None,
                 timeout: float | None = None, temperature: float = 0.2,
                 max_tokens: int = 8192):
        from openai import OpenAI

        base_url = os.environ.get("LLM_BASE_URL", "")
        api_key = os.environ.get("QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY", "")
        if not base_url or not api_key:
            raise LLMRankingError("LLM_BASE_URL 和 QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY 必须配置")
        self.model = model or os.environ.get("LLM_MODEL", "qwen3.7-plus")
        self.timeout = float(timeout or os.environ.get("LLM_TIMEOUT_SECONDS", "45"))
        self.temperature = temperature
        self.max_tokens = int(max_tokens)
        self.client = client or OpenAI(base_url=base_url, api_key=api_key, timeout=self.timeout)

    # ── 对外接口 ──

    def rank_candidates(
        self,
        candidates: list[dict],
        market_state: dict,
        factor_stats: dict | None = None,
        positions: list[dict] | None = None,
        retries: int = 2,
    ) -> LLMRanking:
        """对候选池做二次筛选。返回已校验的结果；失败抛 LLMRankingError。"""
        if not candidates:
            raise LLMRankingError("候选池为空，不调用 LLM")

        pool_symbols = [str(c["symbol"]) for c in candidates]
        prompt = self._build_prompt(candidates, market_state, factor_stats, positions)

        last_exc: Exception | None = None
        for attempt in range(1, retries + 2):
            t0 = time.monotonic()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": RANK_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                )
                latency = int((time.monotonic() - t0) * 1000)
                msg = resp.choices[0].message
                raw = msg.content or ""
                parsed = self._parse_json(raw)
                ranking = self._validate(parsed, pool_symbols, as_of=str(market_state.get("as_of", "")))
                ranking.model_used = resp.model or self.model
                ranking.tokens_used = resp.usage.total_tokens if resp.usage else 0
                ranking.latency_ms = latency
                ranking.created_at = datetime.now().isoformat(timespec="seconds")
                return ranking
            except LLMRankingError as exc:
                last_exc = exc
                logger.warning("LLM rank attempt %d invalid output: %s", attempt, exc)
            except Exception as exc:  # noqa: BLE001  网络 / 服务 / 超时
                last_exc = exc
                logger.warning("LLM rank attempt %d failed: %s", attempt, exc)
        raise LLMRankingError(f"LLM 二次筛选失败（已重试 {retries} 次）：{last_exc}")

    # ── Prompt ──

    def _build_prompt(self, candidates, market_state, factor_stats, positions) -> str:
        regime = market_state.get("regime", "unknown")
        max_exp = market_state.get("max_exposure_pct", 80)
        breadth = market_state.get("breadth", {}) or {}
        parts = [
            "## 候选股票池（共 %d 只，按规则分降序）" % len(candidates),
            FIELD_DICTIONARY,
            "",
            "## 市场状态",
            "- 判定: %s，仓位上限 %.0f%%" % (regime, float(max_exp)),
            "- 宽度: 涨 %s / 跌 %s，涨停 %s" % (
                breadth.get("up"), breadth.get("down"), breadth.get("limit_up")),
        ]
        if positions:
            parts += ["", "## 当前持仓（%d 只）" % len(positions),
                      ", ".join(str(p.get("symbol")) for p in positions)]
        if factor_stats:
            parts += ["", "## 历史因子统计（截至上一交易日已成熟的样本）",
                      json.dumps(factor_stats, ensure_ascii=False, default=str)[:3000]]
        parts += [
            "",
            "## 候选股数据",
            json.dumps(candidates, ensure_ascii=False, default=str),
            "",
            "## 输出要求",
            "严格输出一个 JSON 对象：",
            '{"market_view": "...", "decisions": [{"symbol": "...", "decision": "keep|watch|reject", '
            '"rank": 1, "confidence": "low|medium|high", '
            '"evidence": [{"field": "...", "value": ..., "reason": "..."}], '
            '"risk_flags": ["..."], "reason": "..."}], "summary": "..."}',
            "必须覆盖全部 %d 只候选股，每只恰好一条。" % len(candidates),
            "",
            "篇幅要求（输出被截断会直接失败，务必精简）：",
            "- 每只股票 evidence 最多 2 条，reason 不超过 40 字",
            "- market_view 和 summary 各不超过 80 字",
            "- 只输出 JSON 对象本身，不要 Markdown、代码围栏或任何解释",
        ]
        return "\n".join(parts)

    # ── 解析与校验 ──

    @staticmethod
    def _parse_json(raw: str) -> dict:
        text = raw.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
        raise LLMRankingError("输出不是合法 JSON")

    def _validate(self, parsed: dict, pool_symbols: list[str], as_of: str) -> LLMRanking:
        """Schema / 成员 / 重复 / 漏项校验（§5.3、§5.5）。返回干净的结果。"""
        warnings: list[str] = []
        if not isinstance(parsed, dict):
            raise LLMRankingError("输出不是 JSON 对象")
        raw = parsed.get("decisions")
        if not isinstance(raw, list) or not raw:
            raise LLMRankingError("缺少 decisions 或为空")

        pool = set(pool_symbols)
        decisions: dict[str, CandidateDecision] = {}
        for item in raw:
            if not isinstance(item, dict):
                warnings.append("丢弃非对象条目")
                continue
            sym = str(item.get("symbol", "")).strip()
            if sym not in pool:
                warnings.append(f"未知代码 {sym} 已丢弃")
                continue
            dec = str(item.get("decision", "")).lower().strip()
            if dec not in DECISIONS:
                warnings.append(f"{sym} 非法 decision={dec!r}，降为 watch")
                dec = "watch"
            if sym in decisions:
                warnings.append(f"重复代码 {sym}，保留先出现的一条")
                continue
            try:
                rank = int(item.get("rank", 0))
            except (TypeError, ValueError):
                rank = 0
            conf = str(item.get("confidence", "low")).lower().strip()
            if conf not in CONFIDENCE:
                conf = "low"
            evidence = []
            for e in item.get("evidence") or []:
                if isinstance(e, dict) and "field" in e and "value" in e:
                    evidence.append({"field": str(e["field"]), "value": e["value"],
                                     "reason": str(e.get("reason", ""))})
            flags: list[str] = []
            notes: list[str] = []
            for f in (item.get("risk_flags") or []):
                tag, original = _normalize_risk_flag(f)
                if tag and tag not in flags:
                    flags.append(tag)
                if original:
                    notes.append(original)
            if notes:
                warnings.append(f"{sym} 风险标签已归一化/保留原文: {notes}")
            decisions[sym] = CandidateDecision(
                symbol=sym, decision=dec, rank=rank, confidence=conf,
                evidence=evidence, risk_flags=flags,
                reason=str(item.get("reason", ""))[:500],
                free_text_flags=notes,
            )

        # 漏项：未返回的候选股默认 watch（§5.5：不得默认 keep）
        missing = [s for s in pool_symbols if s not in decisions]
        for s in missing:
            decisions[s] = CandidateDecision(symbol=s, decision="watch", rank=10_000, confidence="low",
                                              reason="LLM 未返回该股票，按规则默认 watch")
        if missing:
            warnings.append(f"{len(missing)} 只候选股未返回，已默认 watch")

        # keep 的排序：rank 有效则按 rank，否则按候选池原顺序
        order = {s: i for i, s in enumerate(pool_symbols)}
        kept = [s for s, d in decisions.items() if d.decision == "keep"]
        kept.sort(key=lambda s: (decisions[s].rank if decisions[s].rank > 0 else 10_000 + order[s]))
        ranks = [decisions[s].rank for s in kept]
        if len(set(ranks)) != len(ranks):
            warnings.append("keep 的 rank 有重复，已按出现顺序处理")

        return LLMRanking(
            as_of=as_of, decisions=decisions, kept=kept,
            market_view=str(parsed.get("market_view", ""))[:1000],
            summary=str(parsed.get("summary", ""))[:1000],
            model_used="", tokens_used=0,
            prompt_version=RANK_PROMPT_VERSION, raw_response="", warnings=warnings,
        )
