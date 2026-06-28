#!/bin/bash
# Run ReAcTable on TableBench (NumericalReasoning + FactChecking)
# Usage: bash run_tablebench.sh [MAX_LIMIT]
#
# 配置请改 env.sh；Python 选择优先级:
#   1. 环境变量 PYTHON
#   2. 已激活的 conda 环境
#   3. python3
set -e
cd "$(dirname "$0")"
[ -f env.sh ] && source env.sh

# 自动检测 Python
if [ -n "$PYTHON" ]; then
    PY="$PYTHON"
elif command -v conda &>/dev/null && [ -n "$CONDA_DEFAULT_ENV" ]; then
    PY="python"
else
    PY="python3"
fi

# Allow override via argument, default from env.sh (493)
export MAX_LIMIT="${1:-${TABLEBENCH_LIMIT:-493}}"

echo "============================================"
echo "  ReAcTable - TableBench Benchmark"
echo "  Python: $PY ($($PY --version 2>&1))"
echo "  Model:  ${REACTABLE_MODEL:-deepseek-v4-pro}"
echo "  Base:   ${REACTABLE_BASE_URL:-default}"
echo "  Types: NumericalReasoning + FactChecking"
echo "  Cases: $MAX_LIMIT"
echo "  Start: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"

START_TIME=$(date +%s)

PYTHONUNBUFFERED=1 "$PY" -u run_tablebench.py 2>&1

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
MINUTES=$((ELAPSED / 60))
SECONDS=$((ELAPSED % 60))

echo ""
echo "============================================"
echo "  Done! $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Total time: ${MINUTES}m ${SECONDS}s"
echo "============================================"
