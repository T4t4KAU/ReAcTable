#!/usr/bin/env python3
"""Remove failed entries from JSONL so they can be rerun."""
import json

jsonl_file = '/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/results/CodexAnswerCOTExecutor_HighTemperaturMajorityVote_original-sql-py-no-intermediate_sql-py_NNDemo=False_results_pristine-unseen-tables_limit4344_modeldeepseek-v4-pro.jsonl'

kept = []
removed = 0
with open(jsonl_file) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            log = json.loads(line)
        except:
            continue
        # Remove entries with uncaught errors (API failures)
        if 'uncaught_err' in log:
            removed += 1
            continue
        kept.append(line)

with open(jsonl_file, 'w') as f:
    for line in kept:
        f.write(line + '\n')

print(f"Kept: {len(kept)}, Removed: {removed}")
