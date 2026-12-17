#!/usr/bin/env bash
# 每周策略研究：回扫历史信号 → 因子统计 → LLM 假设 → 推送
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && source .env && set +a
# 从 DSH credentials 注入 LLM API key（与 nightly.sh 一致）
CREDS="$HOME/.dsh/.credentials.yaml"
if [ -f "$CREDS" ]; then
  QWEN_KEY=$(grep 'QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY' "$CREDS" | cut -d: -f2- | tr -d ' ')
  [ -n "$QWEN_KEY" ] && export QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY="$QWEN_KEY"
fi
LOCK=/tmp/sequoia-research.lock
exec 9>"$LOCK"
flock -n 9 || { echo "[research] 已有任务在跑，退出"; exit 0; }
exec .venv/bin/python scripts/weekly_research.py "$@"
