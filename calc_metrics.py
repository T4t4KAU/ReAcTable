#!/usr/bin/env python3
"""Calculate experiment metrics from saved results, estimating tokens from text."""
import json
import os
import tiktoken

def count_tokens(text, model='gpt-4'):
    """Estimate token count using tiktoken."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except:
        enc = tiktoken.get_encoding('cl100k_base')
    return len(enc.encode(text))

def analyze_results(result_file, dataset_name, repeat_times=5):
    if not os.path.exists(result_file):
        print(f"\n{dataset_name}: File not found")
        return

    with open(result_file) as f:
        logs = json.load(f)

    total = len(logs)
    correct = sum(1 for l in logs if l.get('execution_match'))
    accuracy = correct / total * 100 if total > 0 else 0

    # Estimate tokens from prompt and output
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_calls = 0

    for log in logs:
        if 'uncaught_err' in log:
            continue
        # Each case uses REPEAT_TIMES majority vote calls
        total_calls += repeat_times

        # Prompt tokens from 'prompt' field
        if 'prompt' in log and log['prompt']:
            # prompt is a list of messages
            if isinstance(log['prompt'], list):
                for msg in log['prompt']:
                    content = msg.get('content', '') or ''
                    total_prompt_tokens += count_tokens(content)
            elif isinstance(log['prompt'], str):
                total_prompt_tokens += count_tokens(log['prompt']) * repeat_times

        # Completion tokens from 'all_predictions' or 'gpt_original_output'
        if 'all_predictions' in log and log['all_predictions']:
            for pred in log['all_predictions']:
                if isinstance(pred, str):
                    total_completion_tokens += count_tokens(pred)
        elif 'gpt_original_output' in log and log['gpt_original_output']:
            total_completion_tokens += count_tokens(str(log['gpt_original_output'])) * repeat_times

    total_tokens = total_prompt_tokens + total_completion_tokens
    avg_calls = total_calls / total if total > 0 else 0

    # Cost calculation (DeepSeek V4 Pro, cache miss)
    # Input: 3.0 CNY / 1M tokens, Output: 6.0 CNY / 1M tokens
    cost_cny = total_prompt_tokens / 1_000_000 * 3.0 + total_completion_tokens / 1_000_000 * 6.0
    cost_usd = cost_cny / 7.2

    print(f"\n===== {dataset_name} =====")
    print(f"Accuracy (%): {accuracy:.2f}")
    print(f"Cloud tokens: {total_tokens:,}")
    print(f"  Prompt tokens: {total_prompt_tokens:,}")
    print(f"  Completion tokens: {total_completion_tokens:,}")
    print(f"Cloud model calls: {total_calls:,}")
    print(f"Avg. calls per question: {avg_calls:.2f}")
    print(f"Edge tokens: 0")
    print(f"Cloud API cost (USD): {cost_usd:.3f}")

# WikiTQ (repeat_times=5)
wikitq_file = '/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/results/CodexAnswerCOTExecutor_HighTemperaturMajorityVote_original-sql-py-no-intermediate_sql-py_NNDemo=False_results_pristine-unseen-tables_limit4344_modeldeepseek-v4-pro.json'
analyze_results(wikitq_file, 'WikiTQ', repeat_times=5)

# TableBench (repeat_times=5)
tablebench_file = '/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/TableBench/results/ReAcTable_original-sql-py-no-intermediate_sql-py_NNDemo=False_limit493_modeldeepseek-v4-pro.json'
analyze_results(tablebench_file, 'TableBench', repeat_times=5)
