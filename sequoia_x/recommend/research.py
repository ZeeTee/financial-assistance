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

# 封闭测试集：LLM 只能从中选一个验证方法，Python 按预注册标准执行 IS/OOS。
# 不在集合内的假设仍保存，但 validation_status 保持 proposed（不自动验证）。
TEST_KEYS = (
    "signal_count_monotonic",     # 共振数量超额单调递减（HYP-001 类）
    "factor_regime_stability",    # 单因子分 regime 的 IS/OOS 稳定性（HYP-002 类）
    "event_vs_state",             # deep_bear 下事件型 vs 状态型（HYP-003 类）
)

RESEARCH_SYSTEM_PROMPT = """你是 A 股量化策略研究员。给你的是 Python 算好的历史因子统计
（样本数、均值收益、胜率、超额、盈亏比、置信区间），以及当前市场状态。

你的任务：提出**最多 3 条**可验证的研究假设，用来改进选股，而不是直接改交易参数。

要求：
1. 每条假设必须引用统计里的具体数字作为证据（样本数太小的不要当作结论）。
2. 每条必须给出可执行的验证计划（用什么样本、什么 horizon、什么对照、达到什么标准才算成立）。
3. 不要提出无法用现有数据验证的假设；不要建议改止损/仓位等交易参数。
4. 样本数 <50 的分组只能作为"待观察"，不能下结论。
5. 每条假设必须从封闭测试集选一个 test_key（见用户消息里的 allowed_test_keys），
   选不到合适的就留空字符串，不要自创测试名。

只输出 JSON：
{"hypotheses":[{"statement":"...","evidence":"...","validation_plan":"...","test_key":"..."}]}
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
        tk = str(h.get("test_key") or "").strip()
        out.append({
            "note_id": f"HYP-{stamp}-{len(out) + 1:03d}",
            "as_of": as_of,
            "hypothesis": stmt,
            "evidence": evid,
            "validation_plan": plan,
            "status": "proposed",
            "test_key": tk if tk in TEST_KEYS else "",
            "validation_status": "proposed",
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
        "instruction": "提出最多3条可验证假设，引用具体统计数字，给出验证计划，"
                       "并从 allowed_test_keys 选 test_key。只输出JSON。",
        "allowed_test_keys": list(TEST_KEYS),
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
            "(note_id, as_of, hypothesis, evidence, validation_plan, status, test_key, "
            "validation_status, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            [(h["note_id"], h["as_of"], h["hypothesis"], h["evidence"],
              h["validation_plan"], h["status"], h.get("test_key", ""),
              h.get("validation_status", "proposed"), now) for h in hypotheses],
        )
        conn.commit()
    return len(hypotheses)


def latest_research_notes(store, limit: int = 9) -> list[dict]:
    with store._conn() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM strategy_research_note ORDER BY as_of DESC, note_id DESC LIMIT ?",
            (limit,),
        )]


def update_validation(store, note_id: str, status: str, result: dict) -> None:
    """记录验证结果与状态；**不修改任何生产配置**。"""
    now = datetime.now().isoformat(timespec="seconds")
    with store._conn() as conn:
        conn.execute(
            "UPDATE strategy_research_note SET validation_status=?, validated_at=?, "
            "validation_json=? WHERE note_id=?",
            (status, now, json.dumps(result, ensure_ascii=False), note_id),
        )
        conn.commit()


def pending_validatable(store) -> list[dict]:
    """有 test_key 且尚未验证（或需复验）的假设。"""
    with store._conn() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM strategy_research_note WHERE test_key != '' "
            "AND (validation_status IS NULL OR validation_status='proposed') "
            "ORDER BY as_of DESC, note_id DESC",
        )]
