TASK 1b. Fix five problems in the Task 1 code. Do not start Task 2.
Read ~/code/judge_correction_transfer/.clinerules first and follow it.
Only change files inside ~/code/judge_correction_transfer/.
Do not change any expected number or tolerance.
Do not write any correction code.

1. judge_transfer/data.py: delete the first BENCHMARKS list (the one with
   "securemask") and the comments below it that start "Wait, I just noticed".
   Keep the second BENCHMARKS list.

2. judge_transfer/data.py, load_all_rows: if a judge's prediction file does
   not exist, raise FileNotFoundError naming the file. Do not "continue".

3. judge_transfer/data.py, load_all_rows: raise ValueError if an id appears
   more than once in a prediction file or in labels.jsonl. Check this while
   reading, BEFORE the rows go into a dict, because a dict hides duplicates.
   Delete the comment that says duplicates are "already handled by dict".

4. tests/test_published.py: replace every "continue" and "pytest.skip" with
   a failing assert that has a clear message. Assert that each judge has
   exactly one "universal" row. Count the judges compared and assert the
   count is 21.

5. Remove every "/Users/vmg/..." path.
   - In tests, use: Path(__file__).resolve().parents[1]
   - In scripts/get_data.sh, find the project root with:
     ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

Then create tests/test_loader_errors.py. Use pytest's tmp_path to build a
tiny fake project with 3 labels and one small prediction file for each of
the 21 judges. Never modify data/paper-tigers/. Check that load_all_rows:
- works on the correct fake project
- raises ValueError when one judge has a duplicate id
- raises ValueError when one judge has a missing id
- raises ValueError when one judge has an extra id
- raises FileNotFoundError when one judge's file is missing

DONE WHEN all tests pass and this prints nothing:
  grep -rn "/Users/" judge_transfer tests scripts
Show both outputs. Then stop.