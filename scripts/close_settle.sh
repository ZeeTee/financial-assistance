#!/usr/bin/env bash
# 交易日 15:30 的收盘结算：同步当天行情 → 结算 → 复盘（不调 LLM）→ 逐日盈亏 → 飞书播报
#
# 用法：scripts/close_settle.sh
# 部署：crontab "30 15 * * * /bin/bash .../scripts/close_settle.sh >> log/cron_close.log 2>&1"
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
mkdir -p log

# ── 环境变量（cron 不加载 .bashrc，需显式注入）──
export PYTHONUNBUFFERED=1
if [ -f .env ]; then
  set -a; source .env; set +a
fi

# 与夜间任务互斥：01:00 那一批还在跑时不要同时写库
LOCK=/tmp/sequoia-close.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[close] 已有任务在跑，退出"
  exit 0
fi

echo "[close] start $(date '+%F %T')"
.venv/bin/python scripts/close_settle.py
echo "[close] rc=$?"
echo "[close] done $(date '+%F %T')"
