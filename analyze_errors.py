#!/usr/bin/env python3
import json
from collections import Counter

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

# Analyze uncaught errors
uncaught_errs = []
gpt_errs = []
for log in logs:
    if 'uncaught_err' in log:
        uncaught_errs.append(log['uncaught_err'])
    elif not log.get('execution_match'):
        gpt_err = log.get('gpt_error', '')
        if gpt_err:
            gpt_errs.append(gpt_err)

print(f"===== Uncaught Errors: {len(uncaught_errs)} =====")
# Categorize by error pattern
err_categories = Counter()
for err in uncaught_errs:
    if 'timed out' in err.lower() or 'timeout' in err.lower():
        err_categories['Request timed out'] += 1
    elif 'maximum context length' in err.lower() or 'context_length_exceeded' in err.lower():
        err_categories['Context length exceeded'] += 1
    elif 'rate limit' in err.lower() or '429' in err:
        err_categories['Rate limit (429)'] += 1
    elif 'connection' in err.lower() or 'connect' in err.lower():
        err_categories['Connection error'] += 1
    elif 'server error' in err.lower() or '500' in err or '502' in err or '503' in err:
        err_categories['Server error (5xx)'] += 1
    elif 'no such file' in err.lower() or 'filenotfounderror' in err.lower():
        err_categories['File not found'] += 1
    elif 'syntaxerror' in err.lower() or 'syntax error' in err.lower():
        err_categories['Syntax error'] += 1
    elif 'nameerror' in err.lower() or 'name' in err.lower() and 'not defined' in err.lower():
        err_categories['Name error'] += 1
    elif 'indexerror' in err.lower():
        err_categories['Index error'] += 1
    elif 'keyerror' in err.lower():
        err_categories['Key error'] += 1
    elif 'typeerror' in err.lower():
        err_categories['Type error'] += 1
    elif 'valueerror' in err.lower():
        err_categories['Value error'] += 1
    elif 'operationalerror' in err.lower():
        err_categories['SQLite operational error'] += 1
    else:
        err_categories['Other: ' + err[:80]] += 1

for err_type, count in err_categories.most_common(20):
    print(f"  {count:5d}  {err_type}")

print(f"\n===== GPT Errors: {len(gpt_errs)} =====")
gpt_categories = Counter()
for err in gpt_errs:
    gpt_categories[err[:100]] += 1

for err_type, count in gpt_categories.most_common(10):
    print(f"  {count:5d}  {err_type}")

# Show some sample uncaught errors
print(f"\n===== Sample Uncaught Errors (first 5) =====")
for err in uncaught_errs[:5]:
    print(f"  {err[:200]}")
