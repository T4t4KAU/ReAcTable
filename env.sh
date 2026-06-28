#!/bin/bash
# =============================================================================
# ReAcTable 运行配置（改这里即可，无需动代码）
# =============================================================================
# 所有 run_*.sh 脚本会自动 source 本文件。
# 搬到其他服务器时：复制整个项目 + 改本文件里的值。
#
# ⚠️  本文件含 API Key，请勿提交真实 Key 到 git。
# =============================================================================

# ---------------------------------------------------------------------------
# 1. API 配置（最常修改）
# ---------------------------------------------------------------------------
# OpenAI 兼容的 API Key（DeepSeek / OpenAI / 其他兼容服务商）
API_KEY="sk-your-api-key-here"

# API Base URL
#   DeepSeek: https://api.deepseek.com
#   OpenAI:   留空（用默认 https://api.openai.com/v1）
#   其他:     填对应地址
BASE_URL="https://api.deepseek.com"

# ---------------------------------------------------------------------------
# 2. 模型配置
# ---------------------------------------------------------------------------
# 模型名，需与 API 服务商一致
# 内置价格的模型: deepseek-v4-pro / deepseek-v4-flash / gpt-4o / gpt-4o-mini
# 用其他模型时请同步修改下方「价格表」
MODEL="deepseek-v4-pro"

# ---------------------------------------------------------------------------
# 3. 数据集默认测试条数（命令行参数可覆盖；0 = 全量）
# ---------------------------------------------------------------------------
TABFACT_LIMIT=1998        # 官方 small test
WIKITQ_LIMIT=4344         # pristine-unseen-tables 全量
TABLEBENCH_LIMIT=493      # NumericalReasoning + FactChecking

# ---------------------------------------------------------------------------
# 4. 运行参数
# ---------------------------------------------------------------------------
N_THREADS=8               # 并发线程数
REPEAT_TIMES=5            # 多数投票重复次数
PROGRAM="sql-py"
TEMPLATE="original-sql-py-no-intermediate"
NN_DEMO="false"
MAX_DEMO=5

# ---------------------------------------------------------------------------
# 5. 价格表（USD / 1M tokens）—— 切换 MODEL 后请同步修改
# ---------------------------------------------------------------------------
# DeepSeek V4 Pro
if [ "$MODEL" = "deepseek-v4-pro" ]; then
    PRICE_INPUT_CACHE_HIT=0.003625
    PRICE_INPUT_CACHE_MISS=0.435
    PRICE_OUTPUT=0.87
# DeepSeek V4 Flash
elif [ "$MODEL" = "deepseek-v4-flash" ]; then
    PRICE_INPUT_CACHE_HIT=0.014
    PRICE_INPUT_CACHE_MISS=0.14
    PRICE_OUTPUT=0.28
# GPT-4o
elif [ "$MODEL" = "gpt-4o" ]; then
    PRICE_INPUT_CACHE_HIT=1.25
    PRICE_INPUT_CACHE_MISS=2.5
    PRICE_OUTPUT=10.0
# GPT-4o-mini
elif [ "$MODEL" = "gpt-4o-mini" ]; then
    PRICE_INPUT_CACHE_HIT=0.075
    PRICE_INPUT_CACHE_MISS=0.15
    PRICE_OUTPUT=0.6
# 自定义模型（按需填写）
else
    PRICE_INPUT_CACHE_HIT=0.0
    PRICE_INPUT_CACHE_MISS=0.0
    PRICE_OUTPUT=0.0
fi

# ---------------------------------------------------------------------------
# 导出给 Python 脚本使用（无需修改）
# ---------------------------------------------------------------------------
export REACTABLE_API_KEY="$API_KEY"
export REACTABLE_BASE_URL="$BASE_URL"
export REACTABLE_MODEL="$MODEL"
export REACTABLE_N_THREADS="$N_THREADS"
export REACTABLE_REPEAT_TIMES="$REPEAT_TIMES"
export REACTABLE_PROGRAM="$PROGRAM"
export REACTABLE_TEMPLATE="$TEMPLATE"
export REACTABLE_NN_DEMO="$NN_DEMO"
export REACTABLE_MAX_DEMO="$MAX_DEMO"
export REACTABLE_PRICE_INPUT_CACHE_HIT="$PRICE_INPUT_CACHE_HIT"
export REACTABLE_PRICE_INPUT_CACHE_MISS="$PRICE_INPUT_CACHE_MISS"
export REACTABLE_PRICE_OUTPUT="$PRICE_OUTPUT"
export TABFACT_LIMIT WIKITQ_LIMIT TABLEBENCH_LIMIT
