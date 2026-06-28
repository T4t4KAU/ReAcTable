#!/usr/bin/env python3
"""Run ReAcTable on WikiTableQuestions benchmark with DeepSeek API (full dataset).

Key improvements:
- Incremental save: each result is appended to a JSONL file immediately
- Resume support: skips already-completed cases on restart
- Deadlock-free: uses concurrent.futures.ThreadPoolExecutor instead of joblib sharedmem
- Token tracking with thread-safe counter
"""

import os
import sys
import json
import io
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
MAX_LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.limit_wikitq
REPEAT_TIMES = cfg.repeat_times
DATASET_FILE = 'pristine-unseen-tables.tsv'
BASE_PATH = cfg.wikitq_base

# Pricing (USD per 1M tokens)
PRICE_INPUT_CACHE_HIT = cfg.price_input_cache_hit
PRICE_INPUT_CACHE_MISS = cfg.price_input_cache_miss
PRICE_OUTPUT = cfg.price_output

# ============ Load API config ============
cfg.setup_openai()

print(f"Base URL: {cfg.base_url or 'default'}")
print(f"Model: {GPT_MODEL}")
print(cfg.cost_str())

# ============ Load dataset ============
dataset = pd.read_csv(os.path.join(BASE_PATH, 'data', DATASET_FILE), sep='\t')
print(f"Dataset size: {dataset.shape[0]}")
print(f"Running on {MAX_LIMIT} samples...")

# ============ Result file paths ============
results_dir = os.path.join(BASE_PATH, 'results')
os.makedirs(results_dir, exist_ok=True)

jsonl_file = os.path.join(results_dir,
    f'CodexAnswerCOTExecutor_HighTemperaturMajorityVote_{TEMPLATE}_{PROGRAM}_NNDemo={NN_DEMO}_results_{DATASET_FILE.replace(".tsv","")}_limit{MAX_LIMIT}_model{GPT_MODEL}.jsonl')
final_json_file = os.path.join(results_dir,
    f'CodexAnswerCOTExecutor_HighTemperaturMajorityVote_{TEMPLATE}_{PROGRAM}_NNDemo={NN_DEMO}_results_{DATASET_FILE.replace(".tsv","")}_limit{MAX_LIMIT}_model{GPT_MODEL}.json')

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
                        all_records[log['id']] = log  # last write wins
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
    """Append a single result to JSONL file (thread-safe)."""
    with write_lock:
        with open(jsonl_file, 'a') as f:
            f.write(json.dumps(log, ensure_ascii=False) + '\n')

# ============ Reset token counter ============
reset_token_usage()

# ============ Run evaluation ============
def process_case(i):
    row = dataset.iloc[i]
    case_id = row['id']

    # Skip if already completed
    if case_id in completed_ids:
        return None  # signal to skip

    max_retry = 3
    log = None
    while max_retry > 0:
        try:
            codex_prompter = CodexAnswerCOTExecutor_HighTemperaturMajorityVote(
                f'prompt_template/{TEMPLATE}.json',
                row['id'],
                row['utterance'],
                row['context'],
                row['targetValue'],
                base_path=BASE_PATH,
                demo_file=f'few-shot-demo/WikiTQ-{PROGRAM}.json',
            )
            codex_prompter.max_demo = MAX_DEMO
            codex_prompter.model = GPT_MODEL
            with contextlib.redirect_stdout(io.StringIO()):
                codex_prompter._gen_gpt_prompt(NN_DEMO)
                codex_prompter._get_gpt_prediction_majority_vote(repeat_times=REPEAT_TIMES)
                codex_prompter._evaluate_result()
            log = codex_prompter._log_dict()
            break
        except Exception as e:
            log = {
                'id': case_id,
                'uncaught_err': str(e)
            }
            if "model's maximum context length" in str(e) or "maximum context length" in str(e):
                break
            max_retry -= 1
            if max_retry > 0:
                import time
                time.sleep(2)

    # Save result immediately
    if log is not None:
        save_result(log)
    return log

# Build list of indices to process
total_cases = min(MAX_LIMIT, dataset.shape[0])
indices_to_run = [i for i in range(total_cases) if dataset.iloc[i]['id'] not in completed_ids]
skipped = total_cases - len(indices_to_run)

print(f"Cases to process: {len(indices_to_run)} (skipped {skipped} already done)")
print(f"Concurrency: {N_THREADS} threads")

# Run with ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=N_THREADS) as executor:
    futures = {executor.submit(process_case, i): i for i in indices_to_run}
    with tqdm(total=len(indices_to_run), desc="Processing") as pbar:
        for future in as_completed(futures):
            try:
                result = future.result()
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

# Save final JSON
json.dump(logs, open(final_json_file, 'w'), indent=4, ensure_ascii=False)
print(f"Final results saved to: {final_json_file}")

# ============ Evaluate ============
correct = 0
total = 0
gpt_errors = 0
uncaught_errors = 0

for log in logs:
    total += 1
    if 'uncaught_err' in log:
        uncaught_errors += 1
    elif log.get('execution_match'):
        correct += 1
    else:
        gpt_err = log.get('gpt_error', '')
        if gpt_err:
            gpt_errors += 1

print(f"\n===== Results =====")
print(f"Total: {total}")
print(f"Correct: {correct}")
print(f"Accuracy: {correct/total:.4f}" if total > 0 else "N/A")
print(f"GPT errors: {gpt_errors}")
print(f"Uncaught errors: {uncaught_errors}")

# Token usage from global tracker
usage = get_token_usage()
input_tokens = usage['prompt_tokens']
output_tokens = usage['completion_tokens']
api_calls = usage['api_calls']

print(f"\n===== Token Usage (this session) =====")
print(f"API Calls: {api_calls}")
print(f"Input Tokens: {input_tokens:,}")
print(f"Output Tokens: {output_tokens:,}")
print(f"Total Tokens: {input_tokens + output_tokens:,}")

cost_input_cache_miss = input_tokens / 1_000_000 * PRICE_INPUT_CACHE_MISS
cost_input_cache_hit = input_tokens / 1_000_000 * PRICE_INPUT_CACHE_HIT
cost_output = output_tokens / 1_000_000 * PRICE_OUTPUT

print(f"\n===== Cost Calculation ({GPT_MODEL}, USD) =====")
print(f"Pricing (per 1M tokens, USD):")
print(f"  Input (Cache Hit):   ${PRICE_INPUT_CACHE_HIT}")
print(f"  Input (Cache Miss):  ${PRICE_INPUT_CACHE_MISS}")
print(f"  Output:              ${PRICE_OUTPUT}")
print(f"")
print(f"Cost Breakdown (cache miss scenario):")
print(f"  Input (Cache Miss):  {input_tokens:,} tokens x ${PRICE_INPUT_CACHE_MISS}/1M = ${cost_input_cache_miss:.4f}")
print(f"  Output:              {output_tokens:,} tokens x ${PRICE_OUTPUT}/1M = ${cost_output:.4f}")
print(f"")
print(f"Total Cost (cache miss): ${cost_input_cache_miss + cost_output:.4f} USD")
print(f"")
print(f"(Reference) Total Cost (cache hit):   ${cost_input_cache_hit + cost_output:.4f} USD")
