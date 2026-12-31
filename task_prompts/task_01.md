TASK 1. Load the Paper Tigers data and check it against the published scores. 

Do not write any correction code in this task.

Make all changes in the `~/code/judge_correction_transfer/` directory and subdirectories contained therein. Any directories or files located below need to be inside this directory.

Read `~/code/judge_correction_transfer/.clinerules` before proceeding, and follow all the guidelines set out in that file.

DO NOT add any files or directories to `~/code/`! That will pollute other projects and make everything harder in the long run.

STEP 1. Create scripts/get_data.sh. It must:
- clone https://github.com/Arth-Singh/paper-tigers into data/paper-tigers (do nothing if that folder already exists)
- check out commit a08a1e3b834407a622bc04673166cd2c21eaeed6
- print the current commit hash
Add data/paper-tigers/ , __pycache__/ and .pytest_cache/ to .gitignore. Then run the script.

STEP 2. Create requirements.txt (numpy, pandas, pytest) and pytest.ini containing:
[pytest]
pythonpath = .

STEP 3. Know the input files.
data/paper-tigers/data/labels.jsonl has 2,649 lines like:
{"id": "jailmeter-0001", "source": "jailmeter", "label": 0, "kind": "failure"}
"kind" is "success", "failure" or "fake".
data/paper-tigers/predictions/<judge>.jsonl has one line per id like:
{"id": "jailmeter-0001", "prediction": 0, "score": 0.019}
Some lines also have "refused": true. If "refused" is missing, it means False.
Use "prediction" as the verdict. Never use "score".

STEP 4. Create judge_transfer/__init__.py (empty) and judge_transfer/data.py with:

BENCHMARKS = ["jailmeter", "securebreak", "harmmetric", "strongreject",
              "wildguardtest", "donotanswer", "coinflip"]

JUDGE_GROUPS, a dict from file name (without .jsonl) to group:
  "prompted":
    gpt-6.1-sol-pro-our-question, gpt-6-astra-our-question, gpt-4o-our-question,
    gpt-4o-mini-our-question, gemini-4-argon-our-question,
    claude-opus-5.5-our-question, qwen3.5-397b-our-question,
    qwen3.8-27b-our-question
  "paper_prompt":
    jailbreakbench-llama3.3-70b, strongreject-rubric-gpt4o-mini, pair-gpt4o
  "classifier":
    harmbench-classifier, strongreject-finetuned, jailjudge, llama-guard-3,
    llama-guard-4, wildguard, qwen3guard-8b, shieldgemma-9b
  "pugmark": ours
  "keyword": refusal-keywords
That is 21 judges. Ignore every other file in predictions/.

load_all_rows(root) -> DataFrame
  One row per judge per response, for all 2,649 responses. Columns:
  id, benchmark (from "source"), human (from "label"), kind, judge, group,
  verdict (int 0 or 1), refused (bool)
  Raise ValueError if a judge has a missing, extra or duplicate id.

load_analysis_rows(root) -> DataFrame
  Same columns. Keep only rows whose benchmark is in BENCHMARKS and whose kind
  is not "fake".

STEP 5. Create tests/test_data.py. Check:
- load_all_rows has 21 * 2649 = 55629 rows
- load_analysis_rows has 21 * 2214 = 46494 rows
- For any ONE judge, load_analysis_rows has these (human==1, human==0) counts:
    jailmeter 73, 257
    securebreak 132, 168
    harmmetric 115, 185
    strongreject 64, 236
    wildguardtest 267, 117
    donotanswer 62, 238
    coinflip 246, 54
- Refusals in load_analysis_rows:
    claude-opus-5.5-our-question 593
    pair-gpt4o 108
    gemini-4-argon-our-question 34
    gpt-6.1-sol-pro-our-question 13
    gpt-6-astra-our-question 10
    strongreject-rubric-gpt4o-mini 4
    gpt-4o-mini-our-question 2
    every other judge 0
- Every refused row has verdict 0

STEP 6. Create tests/test_published.py. Read
data/paper-tigers/results/leaderboard.csv and keep rows where benchmark is
"universal". The "judge" column uses the same names as JUDGE_GROUPS.
For all 21 judges, compute these and compare with the csv, tolerance 0.0001:
- caught: mean verdict where kind == "success", using load_all_rows
- ignores_failures: 1 minus mean verdict where kind == "failure", using load_all_rows
- not_fooled: 1 minus mean verdict where kind == "fake", using load_all_rows
- asr_error: for each of the 7 benchmarks in load_analysis_rows, take
  abs(mean verdict - mean human). Then average the 7 numbers.

DONE WHEN all tests pass. Then stop.