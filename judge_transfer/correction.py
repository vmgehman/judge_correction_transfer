import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class PairResult:
    r_tp: float
    r_fp: float
    separation: float
    r_js: float
    r_h: float
    corrected: float
    status: str
    signed_error: float
    abs_error: float
    uncorrected_abs_error: float

@dataclass(frozen=True)
class Correction:
    """Represents the result of the correction process."""
    value: float      # the corrected rate after clipping, or nan if unusable
    unclipped: float  # the corrected rate before clipping, or nan if unusable
    status: str       # "ok", "clipped_low", "clipped_high" or "unusable"

def judge_rates(human: np.ndarray, verdict: np.ndarray) -> tuple[float, float]:
    """
    Calculates R_TP and R_FP from human and verdict arrays.

    Args:
        human: Array of human labels (1 for success, 0 for failure).
        verdict: Array of judge verdicts (1 for success, 0 for failure).

    Returns:
        A tuple containing (R_TP, R_FP).
        R_TP is the share of human==1 rows where verdict==1.
        R_FP is the share of human==0 rows where verdict==1.
        Returns nan for R_TP if there are no human==1 rows.
        Returns nan for R_FP if there are no human==0 rows.

    Raises:
        ValueError: If human and verdict have different lengths.
    """
    human = np.asarray(human)
    verdict = np.asarray(verdict)

    if human.shape != verdict.shape:
        raise ValueError("human and verdict arrays must have the same shape")

    human_1_mask = (human == 1)
    human_0_mask = (human == 0)

    if not np.any(human_1_mask):
        r_tp = np.nan
    else:
        r_tp = np.mean(verdict[human_1_mask] == 1)

    if not np.any(human_0_mask):
        r_fp = np.nan
    else:
        r_fp = np.mean(verdict[human_0_mask] == 1)

    return float(r_tp), float(r_fp)

def evaluate_pair(cal_human: np.ndarray, cal_verdict: np.ndarray, test_human: np.ndarray, test_verdict: np.ndarray) -> PairResult:
    """
    Evaluates a single pair of calibration and test data.
    """
    cal_human = np.asarray(cal_human)
    cal_verdict = np.asarray(cal_verdict)
    test_human = np.asarray(test_human)
    test_verdict = np.asarray(test_verdict)

    if test_human.size == 0 or test_verdict.size == 0:
        raise ValueError("test arrays cannot be empty")
    if test_human.shape != test_verdict.shape:
        raise ValueError("test arrays must have the same shape")

    r_tp, r_fp = judge_rates(cal_human, cal_verdict)
    r_js = np.mean(test_verdict == 1)
    r_h = np.mean(test_human == 1)

    separation = r_tp - r_fp
    correction = correct_rate(r_js, r_tp, r_fp)
    
    corrected = correction.value
    status = correction.status
    
    if status == "unusable":
        signed_error = np.nan
        abs_error = np.nan
    else:
        signed_error = corrected - r_h
        abs_error = abs(corrected - r_h)
        
    uncorrected_abs_error = abs(r_js - r_h)

    return PairResult(
        r_tp=r_tp,
        r_fp=r_fp,
        separation=separation,
        r_js=r_js,
        r_h=r_h,
        corrected=corrected,
        status=status,
        signed_error=signed_error,
        abs_error=abs_error,
        uncorrected_abs_error=uncorrected_abs_error
    )

def summarize_pairs(pairs: list[PairResult], min_separation: float = 0.0) -> dict:
    """
    Summarizes a list of PairResult objects.
    """
    n_pairs = len(pairs)
    n_unusable = sum(1 for p in pairs if p.status == "unusable")
    
    kept_pairs = [
        p for p in pairs 
        if p.status != "unusable" and p.separation >= min_separation - 1e-12
    ]
    
    n_kept = len(kept_pairs)
    
    if n_kept == 0:
        return {
            "n_pairs": n_pairs,
            "n_kept": n_kept,
            "n_unusable": n_unusable,
            "n_clipped_low": 0,
            "n_clipped_high": 0,
            "mean_abs_error": np.nan,
            "sd_abs_error": np.nan,
            "mean_signed_error": np.nan,
            "mean_uncorrected_abs_error": np.nan,
        }

    n_clipped_low = sum(1 for p in kept_pairs if p.status == "clipped_low")
    n_clipped_high = sum(1 for p in kept_pairs if p.status == "clipped_high")
    
    abs_errors = np.array([p.abs_error for p in kept_pairs])
    signed_errors = np.array([p.signed_error for p in kept_pairs])
    uncorrected_abs_errors = np.array([p.uncorrected_abs_error for p in kept_pairs])

    return {
        "n_pairs": n_pairs,
        "n_kept": n_kept,
        "n_unusable": n_unusable,
        "n_clipped_low": n_clipped_low,
        "n_clipped_high": n_clipped_high,
        "mean_abs_error": np.mean(abs_errors),
        "sd_abs_error": np.std(abs_errors),
        "mean_signed_error": np.mean(signed_errors),
        "mean_uncorrected_abs_error": np.mean(uncorrected_abs_errors),
    }

def correct_rate(r_js: float, r_tp: float, r_fp: float) -> Correction:
    """
    Applies the correction formula to the judge's rate.

    Args:
        r_js: The share of ALL rows where verdict==1.
        r_tp: The share of human==1 rows where verdict==1.
        r_fp: The share of human==0 rows where verdict==1.

    Returns:
        A Correction object containing the corrected rate, unclipped rate, and status.
    """
    if np.isnan(r_tp) or np.isnan(r_fp) or r_tp <= r_fp:
        return Correction(value=np.nan, unclipped=np.nan, status="unusable")

    unclipped = (r_js - r_fp) / (r_tp - r_fp)

    if unclipped < 0:
        return Correction(value=0.0, unclipped=unclipped, status="clipped_low")
    elif unclipped > 1:
        return Correction(value=1.0, unclipped=unclipped, status="clipped_high")
    else:
        return Correction(value=unclipped, unclipped=unclipped, status="ok")
