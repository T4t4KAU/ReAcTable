#!/usr/bin/env python3
import json

jsonl_file = '/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/results/CodexAnswerCOTExecutor_HighTemperaturMajorityVote_original-sql-py-no-intermediate_sql-py_NNDemo=False_results_pristine-unseen-tables_limit4344_modeldeepseek-v4-pro.jsonl'

logs = []
with open(jsonl_file) as f:
    for line in f:
        line = line.strip()
        if line:
            try:
                logs.append(json.loads(line))
            except:
                pass

correct = 0
total = len(logs)
gpt_errors = 0
uncaught_errors = 0

for log in logs:
    if 'uncaught_err' in log:
        uncaught_errors += 1
    elif log.get('execution_match'):
        correct += 1
    else:
        gpt_err = log.get('gpt_error', '')
        if gpt_err:
            gpt_errors += 1

print(f'===== WikiTQ Full Results =====')
print(f'Total: {total}')
print(f'Correct: {correct}')
print(f'Accuracy: {correct/total:.4f}')
print(f'GPT errors: {gpt_errors}')
print(f'Uncaught errors: {uncaught_errors}')
print(f'Success rate: {(total - uncaught_errors)/total:.4f}')
