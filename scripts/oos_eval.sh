#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && source .env && set +a
exec .venv/bin/python scripts/oos_eval.py "$@"
