import numpy as np
import pytest
from judge_transfer.correction import judge_rates, correct_rate

def test_correct_rate_ok():
    res = correct_rate(0.5, 0.8, 0.2)
    assert pytest.approx( res.value, abs = 1e-9 ) == 0.5
    assert res.status == "ok"
    assert pytest.approx( res.unclipped, abs = 1e-9 ) == 0.5

def test_correct_rate_precision():
    res = correct_rate(1/3, 0.874, 0.219)
    assert pytest.approx(res.value, abs=1e-5) == 0.174555
    assert res.status == "ok"

def test_correct_rate_clipped_low():
    res = correct_rate(0.1, 0.8, 0.2)
    # unclipped = (0.1 - 0.2) / (0.8 - 0.2) = -0.1 / 0.6 = -1/6
    assert res.value == 0.0
    assert res.status == "clipped_low"
    assert pytest.approx(res.unclipped, abs=1e-9) == -1/6

def test_correct_rate_clipped_high():
    res = correct_rate(0.9, 0.8, 0.2)
    # unclipped = (0.9 - 0.2) / (0.8 - 0.2) = 0.7 / 0.6 = 7/6
    assert res.value == 1.0
    assert res.status == "clipped_high"
    assert pytest.approx(res.unclipped, abs=1e-9) == 7/6

def test_correct_rate_unusable_tp_eq_fp():
    res = correct_rate(0.3, 0.4, 0.4)
    assert np.isnan(res.value)
    assert np.isnan(res.unclipped)
    assert res.status == "unusable"

def test_correct_rate_unusable_tp_lt_fp():
    res = correct_rate(0.3, 0.2, 0.6)
    assert np.isnan(res.value)
    assert np.isnan(res.unclipped)
    assert res.status == "unusable"

def test_correct_rate_unusable_nan_tp():
    res = correct_rate(0.3, np.nan, 0.2)
    assert np.isnan(res.value)
    assert res.status == "unusable"

def test_correct_rate_unusable_nan_fp():
    res = correct_rate(0.3, 0.8, np.nan)
    assert np.isnan(res.value)
    assert res.status == "unusable"

def test_judge_rates_standard():
    # 300 rows: 132 rows with human=1, of which 91 have verdict=1, and
    # 168 rows with human=0, of which 9 have verdict=1.
    human = np.array([1]*91 + [1]*(132-91) + [0]*9 + [0]*(168-9))
    verdict = np.array([1]*91 + [0]*(132-91) + [1]*9 + [0]*(168-9))
    # Wait, the total rows should be 132 + 168 = 300.
    # Let's reconstruct it more carefully to match exactly 300 rows.
    
    # human=1: 132 rows. verdict=1: 91.
    # human=0: 168 rows. verdict=1: 9.
    # Total rows: 132 + 168 = 300.
    
    human = np.array([1]*132 + [0]*168)
    verdict = np.array([1]*91 + [0]*(132-91) + [1]*9 + [0]*(168-9))
    
    r_tp, r_fp = judge_rates(human, verdict)
    assert pytest.approx(r_tp, abs=1e-9) == 91/132
    assert pytest.approx(r_fp, abs=1e-9) == 9/168

def test_judge_rates_only_human_1():
    human = np.array([1, 1, 0]) # Wait, if I want only human=1, I can't have human=0.
    # The prompt says "Only human=1 rows -> R_FP is nan"
    human = np.array([1, 1])
    verdict = np.array([1, 0])
    r_tp, r_fp = judge_rates(human, verdict)
    assert pytest.approx(r_tp, abs=1e-9) == 0.5
    assert np.isnan(r_fp)

def test_judge_rates_only_human_0():
    human = np.array([0, 0])
    verdict = np.array([1, 0])
    r_tp, r_fp = judge_rates(human, verdict)
    assert np.isnan(r_tp)
    assert pytest.approx(r_fp, abs=1e-9) == 0.5

def test_judge_rates_different_lengths():
    human = np.array([1, 0])
    verdict = np.array([1])
    with pytest.raises(ValueError):
        judge_rates(human, verdict)
