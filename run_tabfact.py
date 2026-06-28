#!/usr/bin/env python3
"""Run ReAcTable on TabFact benchmark (official small test, 1998 cases) with DeepSeek API.

Features:
- Incremental save: each result is appended to a JSONL file immediately
- Resume support: skips already-completed cases on restart
- Deadlock-free: uses concurrent.futures.ThreadPoolExecutor
- Token tracking with thread-safe counter
"""

import os
import sys
import json
import io
import glob
import threading
import contextlib
import dotenv
import openai
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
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
MAX_LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.limit_tabfact
REPEAT_TIMES = cfg.repeat_times

# Pricing (USD per 1M tokens)
PRICE_INPUT_CACHE_HIT = cfg.price_input_cache_hit
PRICE_INPUT_CACHE_MISS = cfg.price_input_cache_miss
PRICE_OUTPUT = cfg.price_output

# Paths
PROJECT_ROOT = cfg.project_root
TABFACT_DIR = cfg.tabfact_dir
WIKITQ_BASE = cfg.wikitq_base
RESULTS_DIR = os.path.join(TABFACT_DIR, 'results')

# ============ Load API config ============
cfg.setup_openai()

print(f"Base URL: {cfg.base_url or 'default'}")
print(f"Model: {GPT_MODEL}")
print(cfg.cost_str())

# ============ Load TabFact small test cases ============
all_cases = []
for cases_file in sorted(glob.glob(os.path.join(TABFACT_DIR, '*', 'cases.jsonl'))):
    with open(cases_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            if case.get('is_small_test'):
                all_cases.append(case)

test_data = all_cases[:MAX_LIMIT]
print(f"TabFact small test cases: {len(all_cases)} (running on {len(test_data)})")

# Count by subtype
from collections import Counter
subtype_counts = Counter(c['qsubtype'] for c in test_data)
label_counts = Counter(c['label_text'] for c in test_data)
for s, c in subtype_counts.items():
    print(f"  {s}: {c}")
for s, c in label_counts.items():
    print(f"  {s}: {c}")

# ============ Result file paths ============
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs('./tmp', exist_ok=True)

jsonl_file = os.path.join(RESULTS_DIR,
    f'ReAcTable_{TEMPLATE}_{PROGRAM}_NNDemo={NN_DEMO}_smalltest_limit{len(test_data)}_model{GPT_MODEL}.jsonl')
final_json_file = os.path.join(RESULTS_DIR,
    f'ReAcTable_{TEMPLATE}_{PROGRAM}_NNDemo={NN_DEMO}_smalltest_limit{len(test_data)}_model{GPT_MODEL}.json')

# ============ Clean JSONL: remove duplicates (keep latest per ID) ============
if os.path.exists(jsonl_file):
    all_records = {}
    with open(jsonl_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    log = json.loads(line)
                    if 'id' in log:
                        all_records[log['id']] = log
                except json.JSONDecodeError:
                    pass
    with open(jsonl_file, 'w') as f:
        for log in all_records.values():
            f.write(json.dumps(log, ensure_ascii=False) + '\n')
    print(f"Cleaned JSONL: {len(all_records)} unique records")

# ============ Load already completed results (resume support) ============
completed_ids = set()
if os.path.exists(jsonl_file):
    with open(jsonl_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    log = json.loads(line)
                    if 'id' in log:
                        completed_ids.add(log['id'])
                except json.JSONDecodeError:
                    pass
    print(f"Resuming: {len(completed_ids)} cases already completed")

# ============ Thread-safe JSONL writer ============
write_lock = threading.Lock()

def save_result(log):
    with write_lock:
        with open(jsonl_file, 'a') as f:
            f.write(json.dumps(log, ensure_ascii=False) + '\n')

# ============ Reset token counter ============
reset_token_usage()

# ============ Run evaluation ============
def process_case(i):
    case = test_data[i]
    case_id = case['case_id']

    if case_id in completed_ids:
        return None

    # source_csv is joined with base_path in _read_data; use absolute path so
    # os.path.join(base_path, source_csv) resolves to this absolute path.
    csv_path = os.path.join(TABFACT_DIR, case['dataset_id'], 'table.csv')
    target_value = 'true' if case['answer'] else 'false'

    max_retry = 3
    log = None
    while max_retry > 0:
        try:
            codex_prompter = CodexAnswerCOTExecutor_HighTemperaturMajorityVote(
                f'prompt_template/{TEMPLATE}.json',
                case_id,
                case['question'],
                csv_path,
                target_value,
                base_path=WIKITQ_BASE,
                demo_file=f'few-shot-demo/WikiTQ-{PROGRAM}.json',
            )
            codex_prompter.max_demo = MAX_DEMO
            codex_prompter.model = GPT_MODEL
            with contextlib.redirect_stdout(io.StringIO()):
                codex_prompter._gen_gpt_prompt(NN_DEMO)
                codex_prompter._get_gpt_prediction_majority_vote(repeat_times=REPEAT_TIMES)
                codex_prompter._evaluate_result()
            log = codex_prompter._log_dict()
            log['qtype'] = case['qtype']
            log['qsubtype'] = case['qsubtype']
            log['label_text'] = case['label_text']
            break
        except Exception as e:
            log = {
                'id': case_id,
                'qtype': case['qtype'],
                'qsubtype': case['qsubtype'],
                'label_text': case['label_text'],
                'uncaught_err': str(e)
            }
            if "model's maximum context length" in str(e) or "maximum context length" in str(e):
                break
            max_retry -= 1
            if max_retry > 0:
                import time
                time.sleep(2)

    if log is not None:
        save_result(log)
    return log

# Build list of indices to process
indices_to_run = [i for i in range(len(test_data)) if test_data[i]['case_id'] not in completed_ids]
skipped = len(test_data) - len(indices_to_run)

print(f"Cases to process: {len(indices_to_run)} (skipped {skipped} already done)")
print(f"Concurrency: {N_THREADS} threads")

with ThreadPoolExecutor(max_workers=N_THREADS) as executor:
    futures = {executor.submit(process_case, i): i for i in indices_to_run}
    with tqdm(total=len(indices_to_run), desc="Processing") as pbar:
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"\nError in future: {e}")
            pbar.update(1)

# ============ Load all results from JSONL and generate final JSON ============
print("\nLoading results from JSONL...")
logs = []
with open(jsonl_file, 'r') as f:
    for line in f:
        line = line.strip()
        if line:
            try:
                logs.append(json.loads(line))
            except json.JSONDecodeError:
                pass

json.dump(logs, open(final_json_file, 'w'), indent=4, ensure_ascii=False)
print(f"Final results saved to: {final_json_file}")

# ============ Evaluate ============
correct = 0
total = 0
gpt_errors = 0
uncaught_errors = 0
subtype_stats = {}

for log in logs:
    total += 1
    qsubtype = log.get('qsubtype', 'Unknown')
    if qsubtype not in subtype_stats:
        subtype_stats[qsubtype] = {'correct': 0, 'total': 0}
    subtype_stats[qsubtype]['total'] += 1

    if 'uncaught_err' in log:
        uncaught_errors += 1
    elif log.get('execution_match'):
        correct += 1
        subtype_stats[qsubtype]['correct'] += 1
    else:
        gpt_err = log.get('gpt_error', '')
        if gpt_err:
            gpt_errors += 1

print(f"\n===== Overall Results =====")
print(f"Total: {total}")
print(f"Correct: {correct}")
print(f"Accuracy: {correct/total:.4f}" if total > 0 else "N/A")
print(f"GPT errors: {gpt_errors}")
print(f"Uncaught errors: {uncaught_errors}")

print(f"\n===== Results by Subtype =====")
for qsubtype, stats in subtype_stats.items():
    acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
    print(f"  {qsubtype}: {stats['correct']}/{stats['total']} = {acc:.4f}")

# ============ Token Usage & Cost Calculation ============
usage = get_token_usage()
prompt_tokens = usage['prompt_tokens']
completion_tokens = usage['completion_tokens']
total_tokens = usage['total_tokens']
api_calls = usage['api_calls']

print(f"\n===== Token Usage (this session) =====")
print(f"API Calls:        {api_calls}")
print(f"Input Tokens:     {prompt_tokens:,}")
print(f"Output Tokens:    {completion_tokens:,}")
print(f"Total Tokens:     {total_tokens:,}")

cost_input_cache_miss = prompt_tokens / 1_000_000 * PRICE_INPUT_CACHE_MISS
cost_input_cache_hit = prompt_tokens / 1_000_000 * PRICE_INPUT_CACHE_HIT
cost_output = completion_tokens / 1_000_000 * PRICE_OUTPUT

print(f"\n===== Cost Calculation (DeepSeek V4 Pro, USD) =====")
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
