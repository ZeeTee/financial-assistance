#!/usr/bin/env bash
# 每周策略研究：回扫历史信号 → 因子统计 → LLM 假设 → 推送
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && source .env && set +a
exec .venv/bin/python scripts/weekly_research.py "$@"
