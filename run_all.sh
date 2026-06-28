#!/bin/bash
# =============================================================================
# ReAcTable 一键测试入口
# =============================================================================
# Usage:
#   bash run_all.sh                  # 交互式选择数据集
#   bash run_all.sh tabfact          # 直接跑 TabFact (1998)
#   bash run_all.sh wikitq           # 直接跑 WikiTQ (4344)
#   bash run_all.sh tablebench       # 直接跑 TableBench (493)
#   bash run_all.sh all              # 依次跑全部
#   bash run_all.sh tabfact 100      # 跑 TabFact 前 100 条
#
# 配置请改 env.sh（API Key / Base URL / 模型名 / 数据集条数等）。
# =============================================================================
set -e
cd "$(dirname "$0")"
[ -f env.sh ] && source env.sh

DATASET="${1:-}"
LIMIT="${2:-}"

# ---------- 自动检测 Python ----------
if [ -n "$PYTHON" ]; then
    PY="$PYTHON"
elif command -v conda &>/dev/null && [ -n "$CONDA_DEFAULT_ENV" ]; then
    PY="python"
else
    PY="python3"
fi

# ---------- 前置检查 ----------
if [ ! -f env.sh ]; then
    echo "ERROR: 未找到 env.sh 配置文件，请先创建（可参考 env.sh 模板）。"
    exit 1
fi

if [ -z "$REACTABLE_API_KEY" ] || [ "$REACTABLE_API_KEY" = "sk-your-api-key-here" ]; then
    echo "ERROR: 未配置 API Key。请编辑 env.sh 填入 API_KEY，或 export REACTABLE_API_KEY=sk-xxx"
    exit 1
fi

if ! "$PY" -c "import openai" 2>/dev/null; then
    echo "⚠️  缺少依赖，正在安装..."
    "$PY" -m pip install -r requirements.txt
fi

# ---------- 打印当前配置 ----------
echo "============================================"
echo "  ReAcTable Benchmark Runner"
echo "  Python: $PY ($($PY --version 2>&1))"
echo "  Start:  $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"
"$PY" -c "from config import cfg; print(cfg); print(cfg.cost_str())"
echo "============================================"
echo ""

# ---------- 选择数据集 ----------
if [ -z "$DATASET" ]; then
    echo "请选择要测试的数据集:"
    echo "  1) tabfact     (官方 small test, ${TABFACT_LIMIT:-1998} 条)"
    echo "  2) wikitq      (pristine-unseen-tables, ${WIKITQ_LIMIT:-4344} 条)"
    echo "  3) tablebench  (NumericalReasoning + FactChecking, ${TABLEBENCH_LIMIT:-493} 条)"
    echo "  4) all         (依次跑全部)"
    echo ""
    read -p "输入序号 [1-4]: " choice
    case "$choice" in
        1) DATASET="tabfact" ;;
        2) DATASET="wikitq" ;;
        3) DATASET="tablebench" ;;
        4) DATASET="all" ;;
        *) echo "无效选择: $choice"; exit 1 ;;
    esac
fi

# ---------- 运行 ----------
run_one() {
    local ds="$1"
    local lim="$2"
    echo ""
    echo ">>> 运行 $ds ${lim:+(limit=$lim)}"
    case "$ds" in
        tabfact)
            if [ -n "$lim" ]; then
                bash run_tabfact.sh "$lim"
            else
                bash run_tabfact.sh
            fi
            ;;
        wikitq)
            if [ -n "$lim" ]; then
                bash run_wikitq.sh "$lim"
            else
                bash run_wikitq.sh
            fi
            ;;
        tablebench)
            if [ -n "$lim" ]; then
                MAX_LIMIT="$lim" bash run_tablebench.sh "$lim"
            else
                bash run_tablebench.sh
            fi
            ;;
        *)
            echo "未知数据集: $ds"; exit 1 ;;
    esac
}

if [ "$DATASET" = "all" ]; then
    for ds in tabfact wikitq tablebench; do
        run_one "$ds" "$LIMIT"
    done
else
    run_one "$DATASET" "$LIMIT"
fi

echo ""
echo "============================================"
echo "  All done! $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"
