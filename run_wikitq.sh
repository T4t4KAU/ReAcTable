#!/bin/bash
# Run ReAcTable on WikiTableQuestions benchmark
# Usage: bash run_wikitq.sh [MAX_LIMIT]
#
# 配置请改 env.sh；Python 选择优先级:
#   1. 环境变量 PYTHON
#   2. 已激活的 conda 环境
#   3. python3
cd "$(dirname "$0")"
[ -f env.sh ] && source env.sh

N=${1:-${WIKITQ_LIMIT:-4344}}

# 自动检测 Python
if [ -n "$PYTHON" ]; then
    PY="$PYTHON"
elif command -v conda &>/dev/null && [ -n "$CONDA_DEFAULT_ENV" ]; then
    PY="python"
else
    PY="python3"
fi

echo "===== WikiTQ Benchmark ====="
echo "Python: $PY ($($PY --version 2>&1))"
echo "Model:  ${REACTABLE_MODEL:-deepseek-v4-pro}"
echo "Base:   ${REACTABLE_BASE_URL:-default}"
echo "Samples: $N"
echo "Start: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

PYTHONUNBUFFERED=1 "$PY" -u run_wikitq.py "$N" 2>&1

echo ""
echo "End: $(date '+%Y-%m-%d %H:%M:%S')"
