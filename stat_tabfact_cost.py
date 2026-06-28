#!/usr/bin/env python3
"""统计 TabFact 测试的 token 消耗、API 调用次数、经济成本（美元，缓存不命中）。

从结果 JSONL 聚合:
- API 调用次数 = sum(len(gpt_original_output))  (每个 case 的投票次数)
- 输入 token = sum(prompt_token_count × n_calls_per_case)  (每次调用都发完整 prompt)
- 输出 token = sum(len(encoding.encode(output_text)) for all outputs)
- 成本 = 输入token × $0.435/1M + 输出token × $0.87/1M  (DeepSeek V4 Pro, 缓存不命中)
"""
import json
import sys
import tiktoken

JSONL = sys.argv[1] if len(sys.argv) > 1 else \
    'dataset/tablefact/results/ReAcTable_original-sql-py-no-intermediate_sql-py_NNDemo=False_smalltest_limit1998_modeldeepseek-v4-pro.jsonl'

# DeepSeek V4 Pro pricing (USD per 1M tokens, cache miss)
PRICE_INPUT = 0.435
PRICE_OUTPUT = 0.87

enc = tiktoken.get_encoding('cl100k_base')

total_api_calls = 0
total_input_tokens = 0
total_output_tokens = 0
n_cases = 0
n_cases_with_output = 0

with open(JSONL) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        n_cases += 1

        prompt = d.get('prompt', '') or ''
        prompt_tokens = len(enc.encode(prompt))

        outputs = d.get('gpt_original_output', []) or []
        n_calls = len(outputs)
        total_api_calls += n_calls

        if n_calls > 0:
            n_cases_with_output += 1
            # 每次调用都发送完整 prompt
            total_input_tokens += prompt_tokens * n_calls
            # 输出 token = 每次输出文本的 token 之和
            for out in outputs:
                if isinstance(out, str):
                    total_output_tokens += len(enc.encode(out))
                else:
                    total_output_tokens += len(enc.encode(str(out)))

total_tokens = total_input_tokens + total_output_tokens
cost_input = total_input_tokens / 1_000_000 * PRICE_INPUT
cost_output = total_output_tokens / 1_000_000 * PRICE_OUTPUT
cost_total = cost_input + cost_output

print(f'===== TabFact 1998 测试统计 =====')
print(f'结果文件: {JSONL}')
print()
print(f'===== 准确率 (ACC) =====')
# 重新计算 ACC
correct = 0
total = 0
gpt_errors = 0
for line in open(JSONL):
    line = line.strip()
    if not line:
        continue
    d = json.loads(line)
    total += 1
    if d.get('execution_match'):
        correct += 1
    elif d.get('gpt_error'):
        gpt_errors += 1
print(f'总 case 数: {total}')
print(f'正确数: {correct}')
print(f'ACC: {correct/total:.4f}' if total else 'N/A')
print(f'GPT 错误数: {gpt_errors}')
print()
print(f'===== API 调用统计 =====')
print(f'有输出的 case 数: {n_cases_with_output}/{n_cases}')
print(f'API 调用总次数: {total_api_calls:,}')
print(f'平均每 case 调用: {total_api_calls/n_cases:.2f}')
print()
print(f'===== Token 消耗 (tiktoken cl100k_base 估算) =====')
print(f'输入 token:  {total_input_tokens:,}')
print(f'输出 token:  {total_output_tokens:,}')
print(f'总 token:    {total_tokens:,}')
print()
print(f'===== 经济成本 (DeepSeek V4 Pro, 缓存不命中, USD) =====')
print(f'定价 (每 1M token):')
print(f'  输入 (缓存不命中): ${PRICE_INPUT}')
print(f'  输出:              ${PRICE_OUTPUT}')
print()
print(f'成本明细:')
print(f'  输入: {total_input_tokens:,} × ${PRICE_INPUT}/1M = ${cost_input:.4f}')
print(f'  输出: {total_output_tokens:,} × ${PRICE_OUTPUT}/1M = ${cost_output:.4f}')
print()
print(f'总成本 (缓存不命中): ${cost_total:.4f} USD')
