TASK 3a. Write a function that makes simulated judge data.
Do ONLY this task. Create ONE new file: judge_transfer/simulate.py
Do not change or create any other file. Do not load the real data.

Work from `~/code/judge_correction_transfer/`. Read `.clinerules` first.
Save the file to disk with your file editing tools. Showing code in the chat
does not count. Do not leave notes to yourself in the code.

The file needs one function:

simulate_benchmark(n_success, n_failure, r_tp, r_fp, rng)
    -> tuple[np.ndarray, np.ndarray]
  Returns (human, verdict), both integer arrays of 0 and 1.
  human has n_success ones followed by n_failure zeros.
  Each human==1 row gets verdict 1 with probability r_tp.
  Each human==0 row gets verdict 1 with probability r_fp.
  Draw every row independently, using only rng.random().

WHEN YOU FINISH, run these, show the real output, and stop:
  ls -l judge_transfer/simulate.py
  git status --short
  .venv/bin/python -c "import numpy as np; from judge_transfer.simulate import simulate_benchmark as s; print(s(3, 4, 1.0, 0.0, np.random.default_rng(1)))"
The last command must print two identical arrays: 1 1 1 0 0 0 0.
