"""Tests for evaluate_pair and summarize_pairs, using hand-worked numbers."""
import math

import pytest

from judge_transfer.correction import PairResult, evaluate_pair, summarize_pairs

AVERAGES = [
    "mean_abs_error",
    "sd_abs_error",
    "mean_signed_error",
    "mean_uncorrected_abs_error",
]


def approx(x: float):
    """Compare to within 1e-9."""
    return pytest.approx(x, abs=1e-9)


def make_rows(n_success: int, n_caught: int, n_failure: int, n_fooled: int) -> tuple[list[int], list[int]]:
    """Build (human, verdict) lists.

    n_caught of the n_success rows, and n_fooled of the n_failure rows, have
    verdict 1.
    """
    human = [1] * n_success + [0] * n_failure
    verdict = (
        [1] * n_caught
        + [0] * (n_success - n_caught)
        + [1] * n_fooled
        + [0] * (n_failure - n_fooled)
    )
    return human, verdict


def make_pair(
    status: str = "ok",
    separation: float = 0.5,
    signed_error: float = 0.1,
    uncorrected_abs_error: float = 0.2,
) -> PairResult:
    """Build a PairResult by hand. Fields that summarize_pairs ignores are 0."""
    if status == "unusable":
        signed_error = math.nan
    return PairResult(
        r_tp=0.0,
        r_fp=0.0,
        separation=separation,
        r_js=0.0,
        r_h=0.0,
        corrected=0.0,
        status=status,
        signed_error=signed_error,
        abs_error=abs(signed_error),
        uncorrected_abs_error=uncorrected_abs_error,
    )


# Calibration rows for tests B and C: R_TP = 0.8, R_FP = 0.2.
CALIBRATION = make_rows(10, 8, 10, 2)
# Test rows for tests B and D: R_JS = 7/20, R_H = 8/20.
TEST_ROWS = make_rows(8, 6, 12, 1)


def test_same_rows_recover_the_human_rate():
    """Test A: calibrating and testing on the same rows gives back R_H."""
    rows = make_rows(132, 91, 168, 9)
    result = evaluate_pair(*rows, *rows)
    assert result.status == "ok"
    assert result.r_js == approx(100 / 300)
    assert result.r_h == approx(0.44)
    assert result.corrected == approx(0.44)
    assert result.abs_error == approx(0.0)
    assert result.uncorrected_abs_error == approx(0.44 - 1 / 3)


def test_different_rows_are_not_mixed_up():
    """Test B: fails if calibration and test rows are swapped or mixed."""
    result = evaluate_pair(*CALIBRATION, *TEST_ROWS)
    assert result.r_tp == approx(0.8)
    assert result.r_fp == approx(0.2)
    assert result.separation == approx(0.6)
    assert result.r_js == approx(0.35)
    assert result.r_h == approx(0.4)
    assert result.corrected == approx(0.25)
    assert result.status == "ok"
    assert result.signed_error == approx(-0.15)
    assert result.abs_error == approx(0.15)
    assert result.uncorrected_abs_error == approx(0.05)


def test_errors_use_the_clipped_rate():
    """Test C: the unclipped rate is -1/6, so the errors must use 0."""
    result = evaluate_pair(*CALIBRATION, *make_rows(4, 2, 16, 0))
    assert result.r_js == approx(0.1)
    assert result.r_h == approx(0.2)
    assert result.corrected == 0.0
    assert result.status == "clipped_low"
    assert result.signed_error == approx(-0.2)
    assert result.abs_error == approx(0.2)
    assert result.uncorrected_abs_error == approx(0.1)


def test_unusable_pair_has_no_corrected_error():
    """Test D: calibration rows with only human==1 have no R_FP."""
    result = evaluate_pair(*make_rows(5, 4, 0, 0), *TEST_ROWS)
    assert result.status == "unusable"
    assert math.isnan(result.corrected)
    assert math.isnan(result.signed_error)
    assert math.isnan(result.abs_error)
    assert result.uncorrected_abs_error == approx(0.05)


def test_empty_test_rows_raise():
    """Test E, part 1."""
    with pytest.raises(ValueError):
        evaluate_pair(*CALIBRATION, [], [])


def test_test_rows_of_different_lengths_raise():
    """Test E, part 2."""
    with pytest.raises(ValueError):
        evaluate_pair(*CALIBRATION, [1, 0], [1])


def test_summary_averages():
    pairs = [
        make_pair(signed_error=-0.1, uncorrected_abs_error=0.2),
        make_pair(signed_error=0.3, uncorrected_abs_error=0.4),
    ]
    summary = summarize_pairs(pairs)
    assert summary["n_pairs"] == 2
    assert summary["n_kept"] == 2
    assert summary["n_unusable"] == 0
    assert summary["mean_abs_error"] == approx(0.2)
    assert summary["sd_abs_error"] == approx(0.1)
    assert summary["mean_signed_error"] == approx(0.1)
    assert summary["mean_uncorrected_abs_error"] == approx(0.3)


def test_unusable_pair_is_left_out_of_every_average():
    """An unusable pair must not change the uncorrected average either."""
    usable = [
        make_pair(signed_error=-0.1, uncorrected_abs_error=0.2),
        make_pair(signed_error=0.3, uncorrected_abs_error=0.4),
    ]
    unusable = make_pair(status="unusable", uncorrected_abs_error=0.9)
    before = summarize_pairs(usable)
    after = summarize_pairs(usable + [unusable])
    assert after["n_pairs"] == 3
    assert after["n_kept"] == 2
    assert after["n_unusable"] == 1
    for key in AVERAGES:
        assert after[key] == approx(before[key])


def test_min_separation_keeps_pairs_at_the_threshold():
    pairs = [
        make_pair(separation=0.04, signed_error=0.9, uncorrected_abs_error=0.9),
        make_pair(separation=0.05, signed_error=0.1, uncorrected_abs_error=0.2),
        make_pair(separation=0.30, signed_error=0.3, uncorrected_abs_error=0.4),
    ]
    summary = summarize_pairs(pairs, min_separation=0.05)
    assert summary["n_pairs"] == 3
    assert summary["n_kept"] == 2
    assert summary["mean_abs_error"] == approx(0.2)
    assert summary["mean_uncorrected_abs_error"] == approx(0.3)


def test_min_separation_survives_rounding():
    """0.3 - 0.2 is stored as slightly less than 0.1, but must still count."""
    separation = 0.3 - 0.2
    assert separation < 0.1
    summary = summarize_pairs([make_pair(separation=separation)], min_separation=0.1)
    assert summary["n_kept"] == 1


def test_clipped_counts_cover_kept_pairs_only():
    pairs = [
        make_pair(status="clipped_low", separation=0.04),
        make_pair(status="clipped_high", separation=0.30),
    ]
    summary = summarize_pairs(pairs, min_separation=0.05)
    assert summary["n_kept"] == 1
    assert summary["n_clipped_low"] == 0
    assert summary["n_clipped_high"] == 1


def test_no_usable_pairs():
    pairs = [make_pair(status="unusable"), make_pair(status="unusable")]
    summary = summarize_pairs(pairs)
    assert summary["n_pairs"] == 2
    assert summary["n_kept"] == 0
    assert summary["n_unusable"] == 2
    for key in AVERAGES:
        assert math.isnan(summary[key])
