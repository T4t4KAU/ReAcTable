#!/usr/bin/env python3
"""Run ReAcTable on TableBench benchmark with DeepSeek API."""

import os
import sys
import json
import io
import contextlib
import dotenv
import openai
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import cfg
from tabqa.GptCOTPrompter_BeamSeach import *
from tabqa.GptConnector import get_token_usage, reset_token_usage

# ============ Configuration (from config.yaml) ============
GPT_MODEL = cfg.model_name
PROGRAM = cfg.program
TEMPLATE = cfg.template
NN_DEMO = cfg.nn_demo
MAX_DEMO = cfg.max_demo
N_THREADS = cfg.n_threads
MAX_LIMIT = int(os.environ.get('MAX_LIMIT') or (sys.argv[1] if len(sys.argv) > 1 else cfg.limit_tablebench))
REPEAT_TIMES = cfg.repeat_times

# Only test these types
SUPPORTED_TYPES = ['NumericalReasoning', 'FactChecking']

# Pricing (USD per 1M tokens)
PRICE_INPUT_CACHE_HIT = cfg.price_input_cache_hit
PRICE_INPUT_CACHE_MISS = cfg.price_input_cache_miss
PRICE_OUTPUT = cfg.price_output

# Paths
PROJECT_ROOT = cfg.project_root
TABLEBENCH_DATA = cfg.tablebench_data
TABLEBENCH_CSV_DIR = cfg.tablebench_csv_dir
TABLEBENCH_RESULT_DIR = os.path.join(PROJECT_ROOT, 'dataset', 'TableBench', 'results')
WIKITQ_BASE = cfg.wikitq_base

# ============ Load API config ============
cfg.setup_openai()

print(cfg.cost_str())

# Reset token usage counter
reset_token_usage()

# ============ Load TableBench dataset ============
tablebench_data = []
with open(TABLEBENCH_DATA, 'r') as f:
    for line in f:
        if line.strip():
            tablebench_data.append(json.loads(line))

# ============ Convert TableBench tables to CSV files ============
os.makedirs(TABLEBENCH_CSV_DIR, exist_ok=True)
os.makedirs(TABLEBENCH_RESULT_DIR, exist_ok=True)
os.makedirs('./tmp', exist_ok=True)

def save_table_csv(item):
    """Convert TableBench table data to CSV file and return CSV path."""
    item_id = item['id']
    csv_path = os.path.join(TABLEBENCH_CSV_DIR, f'{item_id}.csv')
    if not os.path.exists(csv_path):
        table = item['table']
        df = pd.DataFrame(table['data'], columns=table['columns'])
        df.to_csv(csv_path, index=False)
    return csv_path

for item in tablebench_data:
    save_table_csv(item)

# ============ Filter by question type ============
filtered_data = [item for item in tablebench_data if item['qtype'] in SUPPORTED_TYPES]

# Count by type
from collections import Counter, defaultdict
type_counts = Counter(item['qtype'] for item in filtered_data)

# Limit the number of samples - evenly sample from each type
type_groups = defaultdict(list)
for item in filtered_data:
    type_groups[item['qtype']].append(item)

per_type = MAX_LIMIT // len(SUPPORTED_TYPES)
test_data = []
for qtype in SUPPORTED_TYPES:
    test_data.extend(type_groups[qtype][:per_type])
# Fill remaining slots if any
remaining = MAX_LIMIT - len(test_data)
if remaining > 0:
    for qtype in SUPPORTED_TYPES:
        extra = type_groups[qtype][per_type:per_type + remaining]
        test_data.extend(extra)
        remaining -= len(extra)
        if remaining <= 0:
            break

print(f"Model: {GPT_MODEL} | Types: {', '.join(SUPPORTED_TYPES)} | Cases: {len(test_data)}")
for t, c in type_counts.items():
    print(f"  {t}: {c}")

# ============ Run evaluation ============
def parallel_func(i):
    item = test_data[i]
    item_id = item['id']
    csv_path = os.path.join(TABLEBENCH_CSV_DIR, f'{item_id}.csv')
    
    max_retry = 3
    while max_retry > 0:
        try:
            codex_prompter = CodexAnswerCOTExecutor_HighTemperaturMajorityVote(
                f'prompt_template/{TEMPLATE}.json',
                item_id,
                item['question'],
                csv_path,
                item['answer'],
                base_path=WIKITQ_BASE,
                demo_file=f'few-shot-demo/WikiTQ-{PROGRAM}.json',
            )
            codex_prompter.max_demo = MAX_DEMO
            codex_prompter.model = GPT_MODEL
            # Suppress all intermediate prints
            with contextlib.redirect_stdout(io.StringIO()):
                codex_prompter._gen_gpt_prompt(NN_DEMO)
                codex_prompter._get_gpt_prediction_majority_vote(repeat_times=REPEAT_TIMES)
                codex_prompter._evaluate_result()
            log = codex_prompter._log_dict()
            log['qtype'] = item['qtype']
            log['qsubtype'] = item['qsubtype']
            break
        except Exception as e:
            log = {
                'id': item_id,
                'qtype': item['qtype'],
                'qsubtype': item['qsubtype'],
                'uncaught_err': str(e)
            }
            if "model's maximum context length" in str(e) or "maximum context length" in str(e):
                return log
            max_retry -= 1
    return log

output_result_file = os.path.join(TABLEBENCH_RESULT_DIR,
    f'ReAcTable_{TEMPLATE}_{PROGRAM}_NNDemo={NN_DEMO}_limit{MAX_LIMIT}_model{GPT_MODEL}.json')

logs = Parallel(n_jobs=N_THREADS, require='sharedmem', verbose=0)(
    delayed(parallel_func)(i) for i in tqdm(range(len(test_data)), desc="Processing", ncols=80)
)

json.dump(logs, open(output_result_file, 'w'), indent=4)

# ============ Evaluate ============
correct = 0
total = 0
gpt_errors = 0
uncaught_errors = 0
type_stats = {}

for log in logs:
    total += 1
    qtype = log.get('qtype', 'Unknown')
    if qtype not in type_stats:
        type_stats[qtype] = {'correct': 0, 'total': 0}
    type_stats[qtype]['total'] += 1
    
    if 'uncaught_err' in log:
        uncaught_errors += 1
    elif log.get('execution_match'):
        correct += 1
        type_stats[qtype]['correct'] += 1
    else:
        gpt_err = log.get('gpt_error', '')
        if gpt_err:
            gpt_errors += 1

print(f"\nResults saved to: {output_result_file}")
print(f"\n===== Overall Results =====")
print(f"Total: {total}")
print(f"Correct: {correct}")
print(f"Accuracy: {correct/total:.4f}" if total > 0 else "N/A")
print(f"GPT errors: {gpt_errors}")
print(f"Uncaught errors: {uncaught_errors}")

print(f"\n===== Results by Question Type =====")
for qtype, stats in type_stats.items():
    acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
    print(f"  {qtype}: {stats['correct']}/{stats['total']} = {acc:.4f}")

# ============ Token Usage & Cost Calculation ============
usage = get_token_usage()
prompt_tokens = usage['prompt_tokens']
completion_tokens = usage['completion_tokens']
total_tokens = usage['total_tokens']
api_calls = usage['api_calls']

print(f"\n===== Token Usage =====")
print(f"API Calls:        {api_calls}")
print(f"Input Tokens:     {prompt_tokens:,}")
print(f"Output Tokens:    {completion_tokens:,}")
print(f"Total Tokens:     {total_tokens:,}")

cost_input_cache_miss = prompt_tokens / 1_000_000 * PRICE_INPUT_CACHE_MISS
cost_input_cache_hit = prompt_tokens / 1_000_000 * PRICE_INPUT_CACHE_HIT
cost_output = completion_tokens / 1_000_000 * PRICE_OUTPUT

print(f"\n===== Cost Calculation ({GPT_MODEL}, USD) =====")
print(f"Pricing (per 1M tokens, USD):")
print(f"  Input (Cache Hit):   ${PRICE_INPUT_CACHE_HIT}")
print(f"  Input (Cache Miss):  ${PRICE_INPUT_CACHE_MISS}")
print(f"  Output:              ${PRICE_OUTPUT}")
print(f"")
print(f"Cost Breakdown (cache miss scenario):")
print(f"  Input (Cache Miss):  {prompt_tokens:,} tokens x ${PRICE_INPUT_CACHE_MISS}/1M = ${cost_input_cache_miss:.4f}")
print(f"  Output:              {completion_tokens:,} tokens x ${PRICE_OUTPUT}/1M = ${cost_output:.4f}")
print(f"")
print(f"Total Cost (cache miss): ${cost_input_cache_miss + cost_output:.4f} USD")
print(f"")
print(f"(Reference) Total Cost (cache hit):   ${cost_input_cache_hit + cost_output:.4f} USD")
