#!/usr/bin/env python3
"""Evaluate TabFact small test results from a JSONL file.

Usage:
    python eval_tabfact.py [path/to/results.jsonl]

If no path is given, uses the default small-test result file.
"""
import json
import os
import sys
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_JSONL = os.path.join(
    PROJECT_ROOT,
    'dataset', 'tablefact', 'results',
    'ReAcTable_original-sql-py-no-intermediate_sql-py_NNDemo=False_smalltest_limit1998_modeldeepseek-v4-pro.jsonl'
)

jsonl_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_JSONL

logs = []
with open(jsonl_file) as f:
    for line in f:
        line = line.strip()
        if line:
            try:
                logs.append(json.loads(line))
            except json.JSONDecodeError:
                pass

correct = 0
total = len(logs)
gpt_errors = 0
uncaught_errors = 0
subtype_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
label_stats = defaultdict(lambda: {'correct': 0, 'total': 0})

for log in logs:
    qsubtype = log.get('qsubtype', 'Unknown')
    label_text = log.get('label_text', 'Unknown')
    subtype_stats[qsubtype]['total'] += 1
    label_stats[label_text]['total'] += 1

    if 'uncaught_err' in log:
        uncaught_errors += 1
    elif log.get('execution_match'):
        correct += 1
        subtype_stats[qsubtype]['correct'] += 1
        label_stats[label_text]['correct'] += 1
    else:
        gpt_err = log.get('gpt_error', '')
        if gpt_err:
            gpt_errors += 1

print(f'===== TabFact Small Test Results =====')
print(f'Result file: {jsonl_file}')
print(f'Total: {total}')
print(f'Correct: {correct}')
print(f'Accuracy: {correct/total:.4f}' if total > 0 else 'N/A')
print(f'GPT errors: {gpt_errors}')
print(f'Uncaught errors: {uncaught_errors}')
print(f'Success rate: {(total - uncaught_errors)/total:.4f}' if total > 0 else 'N/A')

print(f'\n===== Results by Subtype =====')
for qsubtype, stats in subtype_stats.items():
    acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
    print(f'  {qsubtype}: {stats["correct"]}/{stats["total"]} = {acc:.4f}')

print(f'\n===== Results by Label =====')
for label_text, stats in label_stats.items():
    acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
    print(f'  {label_text}: {stats["correct"]}/{stats["total"]} = {acc:.4f}')
