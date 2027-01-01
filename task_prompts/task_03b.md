TASK 3b. Test the simulator.
Do ONLY this task. Create ONE new file: tests/test_simulate.py
Do not change or create any other file. Do not load the real data.

Work from `~/code/judge_correction_transfer/`. Read `.clinerules` and
judge_transfer/simulate.py first.
Save the file to disk with your file editing tools. Showing code in the chat
does not count. Do not leave notes to yourself in the code.

Write these four tests of simulate_benchmark. Each test makes its own
rng = np.random.default_rng(20261230).

1. Shape: simulate_benchmark(30, 70, 0.8, 0.2, rng) gives two arrays of
   length 100. The first 30 human values are 1 and the last 70 are 0.
   Every verdict is 0 or 1. Both arrays have an integer dtype.
2. Perfect judge: with r_tp=1.0 and r_fp=0.0, verdict equals human.
3. Rates: simulate_benchmark(40000, 60000, 0.85, 0.20, rng).
   The mean verdict where human==1 is within 0.01 of 0.85.
   The mean verdict where human==0 is within 0.01 of 0.20.
4. Reproducible: two calls, each with a new rng made from the same seed,
   give identical arrays.

WHEN YOU FINISH, run these, show the real output, and stop:
  ls -l tests/test_simulate.py
  git status --short
  .venv/bin/python -m pytest -q tests
You should see 40 passed. Write one test function per numbered test.
