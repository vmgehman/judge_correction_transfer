import numpy as np
from dataclasses import dataclass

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
