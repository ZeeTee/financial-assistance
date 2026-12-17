"""LLM 策略研究（方案 §8.5/§8.6）。

LLM 只负责**解释统计、提出可验证假设**；不改任何交易参数。
假设必须带证据与验证计划，最多 3 条/周，格式由 Python 校验并编号。
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime

logger = logging.getLogger(__name__)

RESEARCH_SYSTEM_PROMPT = """你是 A 股量化策略研究员。给你的是 Python 算好的历史因子统计
（样本数、均值收益、胜率、超额、盈亏比、置信区间），以及当前市场状态。

你的任务：提出**最多 3 条**可验证的研究假设，用来改进选股，而不是直接改交易参数。

要求：
1. 每条假设必须引用统计里的具体数字作为证据（样本数太小的不要当作结论）。
2. 每条必须给出可执行的验证计划（用什么样本、什么 horizon、什么对照、达到什么标准才算成立）。
3. 不要提出无法用现有数据验证的假设；不要建议改止损/仓位等交易参数。
4. 样本数 <50 的分组只能作为"待观察"，不能下结论。

只输出 JSON：
{"hypotheses":[{"statement":"...","evidence":"...","validation_plan":"..."}]}
"""


def validate_hypotheses(raw: list, as_of: str, limit: int = 3) -> list[dict]:
    """校验并编号：HYP-YYYYMMDD-NNN。缺字段/超量的丢弃。"""
    out = []
    stamp = as_of.replace("-", "")
    for i, h in enumerate(raw or []):
        if not isinstance(h, dict):
            continue
        stmt = str(h.get("statement") or "").strip()
        evid = str(h.get("evidence") or "").strip()
        plan = str(h.get("validation_plan") or "").strip()
        if not (stmt and evid and plan):
            continue
        out.append({
            "note_id": f"HYP-{stamp}-{len(out) + 1:03d}",
            "as_of": as_of,
            "hypothesis": stmt,
            "evidence": evid,
            "validation_plan": plan,
            "status": "proposed",
        })
        if len(out) >= limit:
            break
    return out


def analyze_factor_performance(client, model: str, factor_summary: dict,
                               market_summary: dict, timeout: float = 60.0,
                               max_tokens: int = 4096) -> list[dict]:
    """调用 LLM 解释统计并提假设；失败返回 []（统计本身已落库，不阻塞）。"""
    payload = {
        "factor_stats": factor_summary,
        "market": market_summary,
        "instruction": "提出最多3条可验证假设，引用具体统计数字，给出验证计划。只输出JSON。",
    }
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": RESEARCH_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.3,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        text = resp.choices[0].message.content or ""
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else {}
        return data.get("hypotheses") or []
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM 研究分析失败（降级为仅统计）：%s", exc)
        return []


def save_research_notes(store, as_of: str, hypotheses: list[dict]) -> int:
    now = datetime.now().isoformat(timespec="seconds")
    with store._conn() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO strategy_research_note "
            "(note_id, as_of, hypothesis, evidence, validation_plan, status, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            [(h["note_id"], h["as_of"], h["hypothesis"], h["evidence"],
              h["validation_plan"], h["status"], now) for h in hypotheses],
        )
        conn.commit()
    return len(hypotheses)


def latest_research_notes(store, limit: int = 9) -> list[dict]:
    with store._conn() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM strategy_research_note ORDER BY as_of DESC, note_id DESC LIMIT ?",
            (limit,),
        )]
