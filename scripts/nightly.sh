#!/usr/bin/env bash
# 每交易日 01:00 的夜间任务：
#   1) daily.py       —— 同步数据、生成当日策略、落台账、结算、推送飞书
#   2) 滚动回测       —— 以最近 3 个月为窗口重跑一遍（约 4~5 分钟），供看板展示
#
# 用法：scripts/nightly.sh
# 部署：见 deploy/README.md（cron 或 systemd user timer）
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
mkdir -p log data/plans data/reports

# ── 环境变量（cron 不加载 .bashrc，需显式注入）──
export PYTHONUNBUFFERED=1
# 从 .env 加载项目配置
if [ -f .env ]; then
  set -a; source .env; set +a
fi
# 从 DSH credentials 注入 LLM API key
CREDS="$HOME/.dsh/.credentials.yaml"
if [ -f "$CREDS" ]; then
  QWEN_KEY=$(grep 'QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY' "$CREDS" | cut -d: -f2- | tr -d ' ')
  if [ -n "$QWEN_KEY" ]; then
    export QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY="$QWEN_KEY"
  fi
fi

LOCK=/tmp/sequoia-nightly.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[nightly] 已有任务在跑，退出"
  exit 0
fi

PY=.venv/bin/python
TODAY=$(date +%F)
echo "[nightly] start $(date '+%F %T')"

# 1) 日度策略（内部已判断交易日，非交易日会 exit 0）
"$PY" daily.py >>"log/daily.log" 2>&1
DAILY_RC=$?
echo "[nightly] daily.py rc=$DAILY_RC"

# 2) 晚间复盘（对比当日计划 vs 实际行情，LLM 归因）
"$PY" scripts/evening_review.py >>"log/evening_review.log" 2>&1
echo "[nightly] evening review rc=$?"

# 3) 滚动回测：结束日 = 最近一个已收盘交易日，起始日 = 往前约 3 个月
read -r END START <<<"$("$PY" - <<'PY'
import sys
from datetime import date, timedelta
sys.path.insert(0, ".")
from sequoia_x.core.config import get_settings
from sequoia_x.recommend.store import Store

s = get_settings()
store = Store(s.db_path, boards_cfg=s.boards)
end = store.last_completed_trading_day(date.today())
if not end:
    print("", "")
    raise SystemExit(0)
start = (date.fromisoformat(end) - timedelta(days=92)).isoformat()
days = store.trading_days(start, end)
print(end, days[0] if days else start)
PY
)"

if [ -n "${END:-}" ] && [ -n "${START:-}" ]; then
  echo "[nightly] rolling backtest $START ~ $END"
  "$PY" -m sequoia_x.backtest.run \
    --start "$START" --end "$END" \
    --name "nightly_$TODAY" \
    --load-start "$(date -d "$START -400 days" +%F 2>/dev/null || echo 2026-01-01)" \
    >>"log/backtest.log" 2>&1
  echo "[nightly] backtest rc=$?"
else
  echo "[nightly] 跳过回测（无法确定交易日）"
fi

# 日志轮转：只保留最近 30 天
find log -name '*.log' -size +50M -exec truncate -s 0 {} \; 2>/dev/null || true
echo "[nightly] done $(date '+%F %T')"
