TASK 3c. Test the correction where we know the right answer.
Do ONLY this task. Create ONE new file: tests/test_known_answers.py
Do not change or create any other file. Do not load the real data.

Work from `~/code/judge_correction_transfer/`. Read `.clinerules`,
judge_transfer/simulate.py and judge_transfer/correction.py first.
Save the file to disk with your file editing tools. Showing code in the chat
does not count. Do not leave notes to yourself in the code.

Use simulate_benchmark and evaluate_pair. Do not rewrite the formula.
Each test makes its own rng = np.random.default_rng(20261230).

Test 1, stable judge. The correction should work.
  calibration: simulate_benchmark(40000, 60000, 0.85, 0.20, rng)
  test:        simulate_benchmark(22000, 28000, 0.85, 0.20, rng)
  - status is "ok"
  - corrected is within 0.015 of 0.44
  - abs_error is less than uncorrected_abs_error

Test 2, shifted judge. The correction should give a known WRONG answer.
  calibration: simulate_benchmark(40000, 60000, 0.85, 0.20, rng)
  test:        simulate_benchmark(22000, 28000, 0.65, 0.05, rng)
  - r_js is within 0.015 of 0.314
  - corrected is within 0.015 of 0.17538
  - abs_error is greater than uncorrected_abs_error
  This test passes when the correction is wrong by the expected amount.
  That is correct. Do not "fix" it.

WHEN YOU FINISH, run these, show the real output, and stop:
  ls -l tests/test_known_answers.py
  git status --short
  .venv/bin/python -m pytest -q tests
You should see 42 passed. Write one test function per numbered test.
