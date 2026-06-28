#!/usr/bin/env python3
import json

result_file = '/Users/huangwenxuan/Documents/codes/ReAcTable/dataset/WikiTableQuestions/results/CodexAnswerCOTExecutor_HighTemperaturMajorityVote_original-sql-py-no-intermediate_sql-py_NNDemo=False_results_pristine-unseen-tables_limit20_modeldeepseek-v4-pro.json'

with open(result_file) as f:
    logs = json.load(f)

correct = sum(1 for log in logs if log.get('execution_match'))
gpt_errors = sum(1 for log in logs if not log.get('execution_match') and log.get('gpt_error'))
uncaught = sum(1 for log in logs if 'uncaught_err' in log)
total = len(logs)

print(f"WikiTQ 20-sample results:")
print(f"  Total: {total}")
print(f"  Correct: {correct}")
print(f"  Accuracy: {correct/total:.4f}")
print(f"  GPT errors: {gpt_errors}")
print(f"  Uncaught errors: {uncaught}")
