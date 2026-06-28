#!/usr/bin/env python3
import json

result_file = '/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/TableBench/results/ReAcTable_original-sql-py-no-intermediate_sql-py_NNDemo=False_limit493_modeldeepseek-v4-pro.json'

with open(result_file) as f:
    logs = json.load(f)

correct = 0
total = len(logs)
gpt_errors = 0
uncaught_errors = 0
type_stats = {}

for log in logs:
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

print('===== Overall Results =====')
print(f'Total: {total}')
print(f'Correct: {correct}')
print(f'Accuracy: {correct/total:.4f}')
print(f'GPT errors: {gpt_errors}')
print(f'Uncaught errors: {uncaught_errors}')

print(f'\n===== Results by Question Type =====')
for qtype, stats in type_stats.items():
    acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
    print(f'  {qtype}: {stats["correct"]}/{stats["total"]} = {acc:.4f}')
