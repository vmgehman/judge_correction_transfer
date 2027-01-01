TASK 3d. Test the correction on many small samples.
Do ONLY this task. Create ONE new file: tests/test_small_samples.py
Do not change or create any other file. Do not load the real data.

Work from `~/code/judge_correction_transfer/`. Read `.clinerules`,
judge_transfer/simulate.py and judge_transfer/correction.py first.
Save the file to disk with your file editing tools. Showing code in the chat
does not count. Do not leave notes to yourself in the code.

Use simulate_benchmark and evaluate_pair. Do not rewrite the formula.

First write a helper in the test file:
signed_errors(r_tp, r_fp, rng, n_repeats=500) -> np.ndarray
  Repeat n_repeats times:
  - calibration = simulate_benchmark(120, 180, r_tp, r_fp, rng)
  - test = simulate_benchmark(120, 180, r_tp, r_fp, rng), a separate call
  - call evaluate_pair. Skip the result if status is "unusable".
  Return the signed_error values.

Each test makes its own rng = np.random.default_rng(20261230).

Test 1, right on average: for signed_errors(0.85, 0.20, rng),
  the absolute value of the mean is less than 0.01.

Test 2, a weak judge is much noisier: compare
  strong = signed_errors(0.85, 0.20, rng)
  weak = signed_errors(0.30, 0.18, rng)
  The standard deviation of weak is more than 3 times that of strong.

WHEN YOU FINISH, run these, show the real output, and stop:
  ls -l tests/test_small_samples.py
  git status --short
  .venv/bin/python -m pytest -q tests
You should see 44 passed. Write one test function per numbered test.
