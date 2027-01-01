TASK 2a. Write the correction function, with tests on hand-worked numbers.
Do ONLY this task. Do not start Task 2b.
Do not load the real data. Do not import judge_transfer.data.

Work only inside `~/code/judge_correction_transfer/`.
Read `.clinerules` first and follow it.
Edit files on disk with your file editing tools. Showing code in the chat
does not count. Do not leave notes to yourself in the code.

STEP 1. Create judge_transfer/correction.py with:

judge_rates(human, verdict) -> tuple[float, float]
  Convert both inputs with np.asarray first.
  Raise ValueError if they have different lengths.
  Returns (R_TP, R_FP). If there are no human==1 rows, R_TP is nan.
  If there are no human==0 rows, R_FP is nan.

A frozen dataclass Correction with fields:
  value: float      # the corrected rate after clipping, or nan if unusable
  unclipped: float  # the corrected rate before clipping, or nan if unusable
  status: str       # "ok", "clipped_low", "clipped_high" or "unusable"

correct_rate(r_js, r_tp, r_fp) -> Correction
  Apply these rules in this exact order:
  1. If r_tp or r_fp is nan, or r_tp <= r_fp: status "unusable", both values
     nan. Do NOT calculate anything in this case.
  2. unclipped = (r_js - r_fp) / (r_tp - r_fp)
  3. If unclipped < 0: value 0.0, status "clipped_low"
  4. If unclipped > 1: value 1.0, status "clipped_high"
  5. Otherwise: value = unclipped, status "ok"

STEP 2. Create tests/test_correction.py. Tolerance 1e-9 unless stated.
correct_rate(r_js, r_tp, r_fp):
- (0.5, 0.8, 0.2) -> value 0.5, "ok"
- (1/3, 0.874, 0.219) -> value 0.174555 (tolerance 1e-5), "ok"
- (0.1, 0.8, 0.2) -> unclipped -1/6, value 0.0, "clipped_low"
- (0.9, 0.8, 0.2) -> unclipped 7/6, value 1.0, "clipped_high"
- (0.3, 0.4, 0.4) -> "unusable", value and unclipped are nan
- (0.3, 0.2, 0.6) -> "unusable", value and unclipped are nan
  (The formula would give 0.75 here, which looks sensible but is wrong.
  This test checks that rule 1 comes first.)
- (0.3, nan, 0.2) -> "unusable"
- (0.3, 0.8, nan) -> "unusable"
judge_rates:
- 300 made-up rows: 132 rows with human=1, of which 91 have verdict=1, and
  168 rows with human=0, of which 9 have verdict=1.
  -> R_TP = 91/132 and R_FP = 9/168
- Only human=1 rows -> R_FP is nan
- Only human=0 rows -> R_TP is nan
- Inputs of different lengths -> ValueError

WHEN YOU FINISH, run these, show the real output, and stop:
  git status --short
  ls -l judge_transfer tests
  .venv/bin/python -m pytest -q
All tests must pass, including those from Task 1.
