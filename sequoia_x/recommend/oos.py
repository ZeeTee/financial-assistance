"""样本外评估与上线闸门（方案 §13.2 / 阶段 4+5）。

原则：
- **时间顺序切分**：训练(IS)在前、样本外(OOS)在后，不重叠、不用未来信息；
- 验证标准**预注册**（写死在 CRITERIA），不事后挑漂亮切点；
- 只产出**建议**（enable/disable/keep_shadow/insufficient），**不自动改生产配置**。

三个封闭测试对应研究假设族；组合层 A/B 用 paper_outcome（rule 可执行 vs llm 信号）。
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from . import factor_analytics as fa
from . import research

OOS_DAYS = 60      # 预注册：样本外 = 最近 60 个成熟交易日
IS_DAYS = 120      # 训练 = 其前 120 天
HORIZON = 5

# 预注册判定标准（实验前固定，不随结果调整）
CRITERIA = {
    "signal_count_monotonic": {"min_n": 50, "min_gap_pp": 0.5},
    "factor_regime_stability": {"min_n": 200, "min_excess_pp": 1.0, "min_win": 55.0},
    "event_vs_state": {"min_n": 50, "min_gap_pp": 0.5},
}
ENABLE_EDGE_PP = 0.5        # llm keep 超额需比 rule 高至少 0.5pp
ENABLE_DISCRIM_PP = 2.0     # keep 需比 reject 高至少 2pp（筛选有区分度）
ENABLE_MIN_KEEP_N = 50
STRESS_EXTRA_FEE_PP = 0.2   # 压力测试：额外往返成本 0.2pp


def split_windows(store, as_of: str, oos_days: int = OOS_DAYS, is_days: int = IS_DAYS):
    days = store.trading_days("2000-01-01", as_of)
    if len(days) < oos_days + 1:
        return None
    oos_start = days[-oos_days]
    is_end = days[-oos_days - 1]
    is_start = days[max(0, len(days) - oos_days - is_days)]
    return {"is_start": is_start, "is_end": is_end, "oos_start": oos_start, "as_of": as_of}


def _scan(store, start: str, end: str):
    with store._conn() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT signal_date, signal_mask, n_signals, regime, ret_5d, excess_5d "
            "FROM signal_scan WHERE signal_date>=? AND signal_date<=? AND ret_5d IS NOT NULL",
            (start, end),
        )]
    return rows


def _stat(rows, sel=None) -> dict:
    if sel is not None:
        rows = [r for r, s in zip(rows, sel) if s]
    exc = np.array([r["excess_5d"] for r in rows if r["excess_5d"] is not None], dtype=float)
    ret = np.array([r["ret_5d"] for r in rows if r["ret_5d"] is not None], dtype=float)
    n = int(len(exc))
    if n == 0:
        return {"n": 0, "excess": None, "win": None}
    return {"n": n, "excess": round(float(exc.mean()), 3),
            "win": round(float((ret > 0).mean() * 100), 1)}


def _bucket_sel(rows, bucket):
    c = np.array([r["n_signals"] for r in rows])
    return c == bucket if bucket < 3 else c >= 3


def _mask_sel(rows, mask):
    m = np.array([r["signal_mask"] for r in rows], dtype=np.int64)
    return (m & mask) != 0


def _regime_sel(rows, reg):
    return np.array([r["regime"] == reg for r in rows], dtype=bool)


def test_signal_count_monotonic(store, as_of: str) -> dict:
    w = split_windows(store, as_of)
    if not w:
        return {"verdict": "inconclusive", "reason": "交易日不足"}
    iso, oos = _scan(store, w["is_start"], w["is_end"]), _scan(store, w["oos_start"], as_of)
    buckets = {}
    for b in (1, 2, 3):
        buckets[b] = {"is": _stat(iso, _bucket_sel(iso, b)), "oos": _stat(oos, _bucket_sel(oos, b))}
    c = CRITERIA["signal_count_monotonic"]
    o = [buckets[b]["oos"] for b in (1, 2, 3)]
    enough = all(x["n"] >= c["min_n"] and x["excess"] is not None for x in o)
    if not enough:
        verdict = "inconclusive"
    else:
        decreasing = o[0]["excess"] > o[1]["excess"] > o[2]["excess"]
        gap = o[0]["excess"] - o[2]["excess"] >= c["min_gap_pp"]
        increasing = o[0]["excess"] < o[1]["excess"] < o[2]["excess"]
        verdict = "validated" if (decreasing and gap) else ("rejected" if increasing else "inconclusive")
    return {"test_key": "signal_count_monotonic", "windows": w, "buckets": buckets,
            "criteria": c, "verdict": verdict}


def test_factor_regime_stability(store, as_of: str, factor: str = "mean_revert") -> dict:
    w = split_windows(store, as_of)
    if not w:
        return {"verdict": "inconclusive", "reason": "交易日不足"}
    iso, oos = _scan(store, w["is_start"], w["is_end"]), _scan(store, w["oos_start"], as_of)
    bit = fa.BIT[factor]
    by_reg = {}
    for reg in ("bull", "weak_bull", "bear", "deep_bear"):
        by_reg[reg] = {
            "is": _stat(iso, _mask_sel(iso, bit) & _regime_sel(iso, reg)),
            "oos": _stat(oos, _mask_sel(oos, bit) & _regime_sel(oos, reg)),
        }
    overall_oos = _stat(oos, _mask_sel(oos, bit))
    c = CRITERIA["factor_regime_stability"]
    db = by_reg["deep_bear"]["oos"]
    ok = (db["n"] >= c["min_n"] and db["excess"] is not None
          and db["excess"] >= c["min_excess_pp"] and db["win"] >= c["min_win"]
          and overall_oos["excess"] is not None and overall_oos["excess"] > 0)
    if db["n"] < c["min_n"]:
        verdict = "inconclusive"
    else:
        verdict = "validated" if ok else "rejected"
    return {"test_key": "factor_regime_stability", "factor": factor, "windows": w,
            "by_regime": by_reg, "overall_oos": overall_oos, "criteria": c, "verdict": verdict}


def test_event_vs_state(store, as_of: str) -> dict:
    w = split_windows(store, as_of)
    if not w:
        return {"verdict": "inconclusive", "reason": "交易日不足"}
    iso, oos = _scan(store, w["is_start"], w["is_end"]), _scan(store, w["oos_start"], as_of)
    event = fa.BIT["kdj_cross"] | fa.BIT["macd_cross"]
    state = fa.BIT["obv_trend"] | fa.BIT["rps"] | fa.BIT["turtle"] | fa.BIT["industry_momentum"]
    out = {}
    for tag, rows in (("is", iso), ("oos", oos)):
        db = _regime_sel(rows, "deep_bear")
        out[tag] = {"event": _stat(rows, _mask_sel(rows, event) & db),
                    "state": _stat(rows, _mask_sel(rows, state) & db)}
    c = CRITERIA["event_vs_state"]
    e, s = out["oos"]["event"], out["oos"]["state"]
    if e["n"] < c["min_n"] or s["n"] < c["min_n"]:
        verdict = "inconclusive"
    else:
        gap = e["excess"] - s["excess"]
        verdict = "validated" if gap >= c["min_gap_pp"] else ("rejected" if gap <= -c["min_gap_pp"] else "inconclusive")
    return {"test_key": "event_vs_state", "windows": w, "groups": out, "criteria": c, "verdict": verdict}


TEST_DISPATCH = {
    "signal_count_monotonic": test_signal_count_monotonic,
    "factor_regime_stability": test_factor_regime_stability,
    "event_vs_state": test_event_vs_state,
}


def run_test(store, test_key: str, as_of: str) -> dict:
    fn = TEST_DISPATCH.get(test_key)
    if not fn:
        return {"test_key": test_key, "verdict": "inconclusive", "reason": "未知测试"}
    return fn(store, as_of)


def validate_pending(store, as_of: str) -> list[dict]:
    """对带 test_key 的待验证假设跑 IS/OOS 并更新状态（不改生产配置）。"""
    done = []
    for note in research.pending_validatable(store):
        res = run_test(store, note["test_key"], as_of)
        research.update_validation(store, note["note_id"], res["verdict"], res)
        done.append({"note_id": note["note_id"], "test_key": note["test_key"],
                     "verdict": res["verdict"]})
    return done


# ── 组合层 A/B + 稳定性 + 压力 ──

def _paper(store, start: str, end: str):
    with store._conn() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT signal_date, source, decision, entry_status, ret_5d, excess_5d, fees_pct "
            "FROM paper_outcome WHERE signal_date>=? AND signal_date<=? AND ret_5d IS NOT NULL",
            (start, end),
        )]


def variant_comparison(store, as_of: str, oos_start: str) -> dict:
    rows = _paper(store, oos_start, as_of)
    groups = {}
    for src, dec in (("rule", "buy"), ("llm", "keep"), ("llm", "watch"), ("llm", "reject")):
        sel = [r for r in rows if r["source"] == src and r["decision"] == dec]
        exc = np.array([r["excess_5d"] for r in sel if r["excess_5d"] is not None], dtype=float)
        ret = np.array([r["ret_5d"] for r in sel if r["ret_5d"] is not None], dtype=float)
        groups[f"{src}:{dec}"] = {
            "n": int(len(exc)),
            "excess": round(float(exc.mean()), 3) if len(exc) else None,
            "win": round(float((ret > 0).mean() * 100), 1) if len(ret) else None,
        }
    return groups


def stability(store, as_of: str, oos_start: str) -> dict:
    rows = [r for r in _paper(store, oos_start, as_of)
            if (r["source"], r["decision"]) in (("rule", "buy"), ("llm", "keep"))]
    regimes = fa._regime_by_date(store, start=oos_start)
    by_month, by_regime = {}, {}
    for r in rows:
        key = f"{r['source']}:{r['decision']}"
        m = r["signal_date"][:7]
        by_month.setdefault(key, {}).setdefault(m, []).append(r["excess_5d"] or 0)
        reg = regimes.get(r["signal_date"], "weak_bull")
        by_regime.setdefault(key, {}).setdefault(reg, []).append(r["excess_5d"] or 0)

    def agg(d):
        return {k: {"n": len(v), "excess": round(float(np.mean(v)), 3)} for k, v in d.items()}

    months = {k: agg(v) for k, v in by_month.items()}
    # 符号一致性：keep 的月度超额同号月份占比
    keep_months = by_month.get("llm:keep", {})
    signs = [np.mean(v) > 0 for v in keep_months.values() if v]
    consistency = round(sum(signs) / len(signs) * 100, 1) if signs else None
    return {"by_month": months, "by_regime": {k: agg(v) for k, v in by_regime.items()},
            "keep_month_sign_consistency": consistency, "n_months": len(keep_months)}


def cost_fill_stress(store, as_of: str, oos_start: str, extra: float = STRESS_EXTRA_FEE_PP) -> dict:
    rows = [r for r in _paper(store, oos_start, as_of) if r["source"] == "rule"]
    n = len(rows)
    filled = [r for r in rows if r["entry_status"] == "filled"]
    rets = np.array([r["ret_5d"] for r in filled if r["ret_5d"] is not None], dtype=float)
    stressed = rets - extra
    return {
        "orders": n, "filled": len(filled),
        "fill_rate": round(len(filled) / n * 100, 1) if n else None,
        "mean_ret": round(float(rets.mean()), 3) if len(rets) else None,
        "stressed_ret": round(float(stressed.mean()), 3) if len(stressed) else None,
        "stressed_win": round(float((stressed > 0).mean() * 100), 1) if len(stressed) else None,
        "extra_fee_pp": extra,
        "blocked": {s: sum(1 for r in rows if r["entry_status"] == s)
                    for s in ("gap_up", "unfilled", "limit_up", "no_data")},
    }


def build_report(store, as_of: str) -> dict:
    w = split_windows(store, as_of)
    if not w:
        return {"as_of": as_of, "recommendation": "insufficient_evidence", "reason": "交易日不足"}
    tests = {k: run_test(store, k, as_of) for k in TEST_DISPATCH}
    variants = variant_comparison(store, as_of, w["oos_start"])
    stab = stability(store, as_of, w["oos_start"])
    stress = cost_fill_stress(store, as_of, w["oos_start"])

    keep = variants.get("llm:keep", {})
    rule = variants.get("rule:buy", {})
    reject = variants.get("llm:reject", {})
    enough = (keep.get("n", 0) >= ENABLE_MIN_KEEP_N and rule.get("n", 0) >= 20
              and keep.get("excess") is not None and rule.get("excess") is not None)
    if not enough:
        rec = "insufficient_evidence"
        edge = discrim = None
    else:
        edge = round(keep["excess"] - rule["excess"], 3)
        discrim = round(keep["excess"] - (reject.get("excess") or 0), 3)
        consistent = (stab["keep_month_sign_consistency"] or 0) >= 60 and stab["n_months"] >= 2
        if edge >= ENABLE_EDGE_PP and discrim >= ENABLE_DISCRIM_PP and consistent:
            rec = "enable_llm_enhanced"
        elif edge <= -ENABLE_EDGE_PP:
            rec = "disable_llm_enhanced"
        else:
            rec = "keep_shadow_only"
    return {
        "as_of": as_of, "windows": w, "tests": tests, "variants": variants,
        "stability": stab, "stress": stress,
        "edge_pp": edge, "discrimination_pp": discrim,
        "recommendation": rec,
        "note": "建议仅供人工决策；本模块不修改任何生产配置。",
    }


def save_report(store, as_of: str, report: dict) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    with store._conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO oos_report (as_of, oos_start, report_json, recommendation, created_at) "
            "VALUES (?,?,?,?,?)",
            (as_of, (report.get("windows") or {}).get("oos_start"),
             json.dumps(report, ensure_ascii=False), report["recommendation"], now),
        )
        conn.commit()


def latest_report(store) -> dict | None:
    with store._conn() as conn:
        r = conn.execute("SELECT report_json FROM oos_report ORDER BY as_of DESC LIMIT 1").fetchone()
    return json.loads(r[0]) if r else None
