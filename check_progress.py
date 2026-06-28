#!/usr/bin/env python3
import json
from collections import Counter

jsonl_file = '/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/results/CodexAnswerCOTExecutor_HighTemperaturMajorityVote_original-sql-py-no-intermediate_sql-py_NNDemo=False_results_pristine-unseen-tables_limit4344_modeldeepseek-v4-pro.jsonl'

# Deduplicate: keep latest per ID
all_records = {}
total_lines = 0
with open(jsonl_file) as f:
    for line in f:
        line = line.strip()
        if line:
            total_lines += 1
            try:
                log = json.loads(line)
                if 'id' in log:
                    all_records[log['id']] = log
            except:
                pass

logs = list(all_records.values())
correct = sum(1 for l in logs if l.get('execution_match'))
uncaught = sum(1 for l in logs if 'uncaught_err' in l)
gpt_err = sum(1 for l in logs if not l.get('execution_match') and not 'uncaught_err' in l and l.get('gpt_error'))
total = len(logs)

out = []
out.append(f'Total lines in JSONL: {total_lines}')
out.append(f'Unique IDs: {total}')
out.append(f'Correct: {correct}')
out.append(f'Accuracy: {correct/total:.4f}' if total > 0 else 'N/A')
out.append(f'GPT errors: {gpt_err}')
out.append(f'Uncaught errors: {uncaught}')
out.append(f'Missing from 4344: {4344 - total}')

# Uncaught error breakdown
uncaught_errs = [l['uncaught_err'] for l in logs if 'uncaught_err' in l]
err_categories = Counter()
for err in uncaught_errs:
    if "'NoneType' object has no attribute 'choices'" in err:
        err_categories["API returned None"] += 1
    elif 'timed out' in err.lower() or 'timeout' in err.lower():
        err_categories['Request timed out'] += 1
    elif 'maximum context length' in err.lower():
        err_categories['Context length exceeded'] += 1
    elif 'tokenizing' in err.lower():
        err_categories['Tokenizing error'] += 1
    else:
        err_categories[err[:80]] += 1
out.append(f'\nUncaught error breakdown:')
for k, v in err_categories.most_common():
    out.append(f'  {v:5d}  {k}')

with open('/Users/huangwenxuan/Documents/codes/ReAcTable/debug_output.txt', 'w') as f:
    f.write('\n'.join(out))
