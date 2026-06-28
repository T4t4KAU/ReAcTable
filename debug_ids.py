#!/usr/bin/env python3
import json
import pandas as pd

out = []

# Check JSONL IDs
jsonl_ids = set()
jsonl_total = 0
with open('/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/results/CodexAnswerCOTExecutor_HighTemperaturMajorityVote_original-sql-py-no-intermediate_sql-py_NNDemo=False_results_pristine-unseen-tables_limit4344_modeldeepseek-v4-pro.jsonl') as f:
    for line in f:
        line = line.strip()
        if line:
            jsonl_total += 1
            try:
                log = json.loads(line)
                if 'id' in log:
                    jsonl_ids.add(log['id'])
            except:
                pass
out.append(f'JSONL unique IDs: {len(jsonl_ids)}')
out.append(f'JSONL total lines: {jsonl_total}')

# Check dataset IDs
dataset = pd.read_csv('/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/data/pristine-unseen-tables.tsv', sep='\t')
dataset_ids = set(dataset['id'].tolist())
out.append(f'Dataset unique IDs: {len(dataset_ids)}')
out.append(f'Dataset total rows: {dataset.shape[0]}')

# Check overlap
missing = dataset_ids - jsonl_ids
out.append(f'Missing IDs: {len(missing)}')
if missing:
    out.append(f'Sample missing IDs: {list(missing)[:5]}')

extra = jsonl_ids - dataset_ids
out.append(f'Extra IDs in JSONL: {len(extra)}')
if extra:
    out.append(f'Sample extra IDs: {list(extra)[:5]}')

# Check for duplicate IDs in JSONL
from collections import Counter
id_counts = Counter()
with open('/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/results/CodexAnswerCOTExecutor_HighTemperaturMajorityVote_original-sql-py-no-intermediate_sql-py_NNDemo=False_results_pristine-unseen-tables_limit4344_modeldeepseek-v4-pro.jsonl') as f:
    for line in f:
        line = line.strip()
        if line:
            try:
                log = json.loads(line)
                if 'id' in log:
                    id_counts[log['id']] += 1
            except:
                pass
dups = {k: v for k, v in id_counts.items() if v > 1}
out.append(f'Duplicate IDs in JSONL: {len(dups)}')
if dups:
    out.append(f'Sample duplicates: {list(dups.items())[:5]}')

# Check how many JSONL records have uncaught_err
uncaught = 0
gpt_err = 0
correct = 0
with open('/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/results/CodexAnswerCOTExecutor_HighTemperaturMajorityVote_original-sql-py-no-intermediate_sql-py_NNDemo=False_results_pristine-unseen-tables_limit4344_modeldeepseek-v4-pro.jsonl') as f:
    for line in f:
        line = line.strip()
        if line:
            try:
                log = json.loads(line)
                if 'uncaught_err' in log:
                    uncaught += 1
                elif log.get('execution_match'):
                    correct += 1
                elif log.get('gpt_error'):
                    gpt_err += 1
            except:
                pass
out.append(f'Correct: {correct}, GPT errors: {gpt_err}, Uncaught errors: {uncaught}')

with open('/Users/huangwenxuan/Documents/codes/ReAcTable/debug_output.txt', 'w') as f:
    f.write('\n'.join(out))
