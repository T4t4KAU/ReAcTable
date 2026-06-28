#!/usr/bin/env python3
"""Clean JSONL: deduplicate, then generate final JSON and stats."""
import json
from collections import Counter

jsonl_file = '/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/results/CodexAnswerCOTExecutor_HighTemperaturMajorityVote_original-sql-py-no-intermediate_sql-py_NNDemo=False_results_pristine-unseen-tables_limit4344_modeldeepseek-v4-pro.jsonl'
final_json_file = jsonl_file.replace('.jsonl', '.json')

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

# Write cleaned JSONL
logs = list(all_records.values())
with open(jsonl_file, 'w') as f:
    for log in logs:
        f.write(json.dumps(log, ensure_ascii=False) + '\n')

# Write final JSON
with open(final_json_file, 'w') as f:
    json.dump(logs, f, indent=4, ensure_ascii=False)

# Stats
correct = sum(1 for l in logs if l.get('execution_match'))
uncaught = sum(1 for l in logs if 'uncaught_err' in l)
gpt_err = sum(1 for l in logs if not l.get('execution_match') and 'uncaught_err' not in l and l.get('gpt_error'))
other = len(logs) - correct - uncaught - gpt_err
total = len(logs)

print(f'Cleaned JSONL: {total_lines} -> {total} records (removed {total_lines - total} duplicates)')
print(f'Final JSON saved to: {final_json_file}')
print(f'\n===== WikiTQ Results =====')
print(f'Total: {total}')
print(f'Correct: {correct}')
print(f'Accuracy: {correct/total:.4f}')
print(f'GPT errors: {gpt_err}')
print(f'Uncaught errors: {uncaught}')
print(f'Other (wrong answer): {other}')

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
if uncaught_errs:
    print(f'\nUncaught error breakdown:')
    for k, v in err_categories.most_common():
        print(f'  {v:5d}  {k}')

# Effective accuracy (excluding errors)
valid = total - uncaught
if valid > 0:
    print(f'\nEffective accuracy (excluding uncaught errors): {correct/valid:.4f} ({correct}/{valid})')
