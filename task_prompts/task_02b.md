TASK 2b. Write the pair functions, with tests on hand-worked numbers.
Do ONLY this task. Do not start Task 3.
Do not load the real data. Do not import judge_transfer.data.

Work only inside `~/code/judge_correction_transfer/`.
Read `.clinerules` and judge_transfer/correction.py first.
Edit files on disk with your file editing tools. Showing code in the chat
does not count. Do not leave notes to yourself in the code.

STEP 1. Add these to judge_transfer/correction.py. Do not change
judge_rates, Correction or correct_rate.

A frozen dataclass PairResult with fields, in this order:
  r_tp, r_fp, separation, r_js, r_h, corrected, status,
  signed_error, abs_error, uncorrected_abs_error
All are float except status, which is str.

evaluate_pair(cal_human, cal_verdict, test_human, test_verdict) -> PairResult
  Convert all inputs with np.asarray first.
  Raise ValueError if the test arrays are empty or have different lengths.
  r_tp and r_fp come from the calibration arrays ONLY. Use judge_rates.
  r_js and r_h come from the test arrays ONLY.
  separation = r_tp - r_fp
  corrected = the "value" from correct_rate (AFTER clipping, not "unclipped")
  status = the status from correct_rate
  signed_error = corrected - r_h
  abs_error = abs(corrected - r_h)
  uncorrected_abs_error = abs(r_js - r_h)
  If unusable, corrected, signed_error and abs_error are nan.
  uncorrected_abs_error is still calculated.

summarize_pairs(pairs, min_separation=0.0) -> dict
  A pair is kept if status is not "unusable" AND
  separation >= min_separation - 1e-12.
  Keys:
    n_pairs, n_kept, n_unusable, n_clipped_low, n_clipped_high
    mean_abs_error, sd_abs_error, mean_signed_error, mean_uncorrected_abs_error
  n_pairs and n_unusable count all pairs given.
  n_clipped_low and n_clipped_high count kept pairs only.
  All four averages use the SAME kept pairs. This matters: never average the
  uncorrected error over pairs that were left out of the corrected average.
  sd_abs_error uses ddof=0.
  If n_kept is 0, all four averages are nan.

STEP 2. Create tests/test_pairs.py. Tolerance 1e-9.

evaluate_pair, test A (same rows for calibration and test):
  300 rows: 132 with human=1, of which 91 have verdict=1, and 168 with
  human=0, of which 9 have verdict=1.
  -> r_js = 100/300, r_h = 0.44, corrected = 0.44, abs_error = 0,
     uncorrected_abs_error = 0.44 - 1/3

evaluate_pair, test B (DIFFERENT rows for calibration and test):
  Calibration, 20 rows: 10 with human=1, of which 8 have verdict=1, and
  10 with human=0, of which 2 have verdict=1.
  Test, 20 rows: 8 with human=1, of which 6 have verdict=1, and 12 with
  human=0, of which 1 has verdict=1.
  -> r_tp = 0.8, r_fp = 0.2, separation = 0.6, r_js = 0.35, r_h = 0.4,
     corrected = 0.25, status "ok", signed_error = -0.15, abs_error = 0.15,
     uncorrected_abs_error = 0.05
  (This test fails if calibration and test data are mixed up.)

evaluate_pair, test C (clipping):
  Same calibration rows as test B.
  Test, 20 rows: 4 with human=1, of which 2 have verdict=1, and 16 with
  human=0, of which 0 have verdict=1.
  -> r_js = 0.1, r_h = 0.2, corrected = 0.0, status "clipped_low",
     signed_error = -0.2, abs_error = 0.2, uncorrected_abs_error = 0.1

evaluate_pair, test D (unusable):
  Calibration rows with only human=1. Same test rows as test B.
  -> status "unusable"; corrected, signed_error and abs_error are nan;
     uncorrected_abs_error = 0.05

evaluate_pair, test E: empty test arrays -> ValueError

summarize_pairs, using PairResult objects you build by hand:
- Two "ok" pairs with signed_error -0.1 and 0.3, abs_error 0.1 and 0.3, and
  uncorrected_abs_error 0.2 and 0.4
  -> mean_abs_error 0.2, sd_abs_error 0.1, mean_signed_error 0.1,
     mean_uncorrected_abs_error 0.3
- Add one "unusable" pair whose uncorrected_abs_error is 0.9
  -> n_pairs 3, n_kept 2, n_unusable 1, and all four averages unchanged
- "ok" pairs with separation 0.04, 0.05 and 0.30, min_separation=0.05
  -> n_kept is 2
- A "clipped_low" pair with separation 0.04 and a "clipped_high" pair with
  separation 0.30, min_separation=0.05
  -> n_kept 1, n_clipped_low 0, n_clipped_high 1
- Every pair unusable -> n_kept is 0 and all four averages are nan

WHEN YOU FINISH, run these, show the real output, and stop:
  git status --short
  ls -l judge_transfer tests
  .venv/bin/python -m pytest -q
All tests must pass, including those from Tasks 1 and 2a.
