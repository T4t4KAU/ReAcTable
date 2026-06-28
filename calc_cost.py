#!/usr/bin/env python3
"""Calculate token usage and cost from TableBench result file."""

import json
import sys

# DeepSeek V4 Pro pricing (per 1M tokens, in CNY)
PRICE_INPUT_CACHE_HIT = 0.025
PRICE_INPUT_CACHE_MISS = 3.0
PRICE_OUTPUT = 6.0

result_file = '/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/TableBench/results/ReAcTable_original-sql-py-no-intermediate_sql-py_NNDemo=False_limit493_modeldeepseek-v4-pro.json'

with open(result_file) as f:
    logs = json.load(f)

total_input_chars = 0
total_output_chars = 0
total_api_calls = 0

for log in logs:
    # Count input tokens from prompt
    prompt = log.get('prompt', '')
    if prompt:
        # Each majority vote round sends the same prompt
        num_rounds = len(log.get('gpt_original_output', []))
        if num_rounds == 0:
            num_rounds = 5  # default REPEAT_TIMES
        total_input_chars += len(prompt) * num_rounds
        total_api_calls += num_rounds

# DeepSeek uses ~3.5 chars per token for English (similar to GPT-4 tokenizer)
# More accurate: use ratio from the 20-sample run
# 20 samples: 686,275 input tokens, prompt chars can be estimated
# Let's use the known ratio from the 20-sample run instead

# From 20-sample benchmark:
# API Calls: 209, Input Tokens: 686,275, Output Tokens: 49,513
# Average per API call: 3,286 input tokens, 237 output tokens
avg_input_per_call = 686275 / 209  # ~3,286
avg_output_per_call = 49513 / 209   # ~237

# Estimate for 493 samples
# Each sample has ~5 majority vote rounds + possible retries
# From 20 samples: 209 calls / 20 samples = 10.45 calls/sample
avg_calls_per_sample = 209 / 20

estimated_api_calls = int(avg_calls_per_sample * 493)
estimated_input_tokens = int(avg_input_per_call * estimated_api_calls)
estimated_output_tokens = int(avg_output_per_call * estimated_api_calls)

print("===== Token Usage (Estimated from 20-sample calibration) =====")
print(f"Calibration data (20 samples): 209 calls, 686,275 input, 49,513 output")
print(f"Avg per call: {avg_input_per_call:.0f} input, {avg_output_per_call:.0f} output")
print(f"Avg calls per sample: {avg_calls_per_sample:.1f}")
print(f"")
print(f"Estimated for 493 samples:")
print(f"  API Calls:        ~{estimated_api_calls:,}")
print(f"  Input Tokens:     ~{estimated_input_tokens:,}")
print(f"  Output Tokens:    ~{estimated_output_tokens:,}")
print(f"  Total Tokens:     ~{estimated_input_tokens + estimated_output_tokens:,}")

cost_input_cache_miss = estimated_input_tokens / 1_000_000 * PRICE_INPUT_CACHE_MISS
cost_input_cache_hit = estimated_input_tokens / 1_000_000 * PRICE_INPUT_CACHE_HIT
cost_output = estimated_output_tokens / 1_000_000 * PRICE_OUTPUT

print(f"\n===== Cost Calculation (DeepSeek V4 Pro) =====")
print(f"Pricing (per 1M tokens):")
print(f"  Input (Cache Hit):   {PRICE_INPUT_CACHE_HIT} CNY")
print(f"  Input (Cache Miss):  {PRICE_INPUT_CACHE_MISS} CNY")
print(f"  Output:              {PRICE_OUTPUT} CNY")
print(f"")
print(f"Cost Breakdown:")
print(f"  Input (Cache Miss, worst case):  ~{estimated_input_tokens:,} tokens x {PRICE_INPUT_CACHE_MISS}/1M = {cost_input_cache_miss:.2f} CNY")
print(f"  Input (Cache Hit, best case):    ~{estimated_input_tokens:,} tokens x {PRICE_INPUT_CACHE_HIT}/1M = {cost_input_cache_hit:.4f} CNY")
print(f"  Output:                          ~{estimated_output_tokens:,} tokens x {PRICE_OUTPUT}/1M = {cost_output:.2f} CNY")
print(f"")
print(f"Total Cost:")
print(f"  Worst case (all cache miss): {cost_input_cache_miss + cost_output:.2f} CNY  (${(cost_input_cache_miss + cost_output) / 7.2:.2f})")
print(f"  Best case (all cache hit):   {cost_input_cache_hit + cost_output:.4f} CNY  (${(cost_input_cache_hit + cost_output) / 7.2:.4f})")
print(f"")
print(f"  Note: DeepSeek auto-caches repeated prompt prefixes.")
print(f"  ReAcTable's few-shot demo mode means most inputs hit cache.")
print(f"  Realistic cost is likely closer to the best case.")
