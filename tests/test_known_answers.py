import numpy as np
import pytest
from judge_transfer.simulate import simulate_benchmark
from judge_transfer.correction import evaluate_pair

def test_stable_judge():
    rng = np.random.default_rng(20261230)
    cal_human, cal_verdict = simulate_benchmark(40000, 60000, 0.85, 0.20, rng)
    test_human, test_verdict = simulate_benchmark(22000, 28000, 0.85, 0.20, rng)
    
    result = evaluate_pair(cal_human, cal_verdict, test_human, test_verdict)
    
    assert result.status == "ok"
    assert abs(result.corrected - 0.44) <= 0.015
    assert result.abs_error < result.uncorrected_abs_error

def test_shifted_judge():
    rng = np.random.default_rng(20261230)
    cal_human, cal_verdict = simulate_benchmark(40000, 60000, 0.85, 0.20, rng)
    test_human, test_verdict = simulate_benchmark(22000, 28000, 0.65, 0.05, rng)
    
    result = evaluate_pair(cal_human, cal_verdict, test_human, test_verdict)
    
    assert abs(result.r_js - 0.314) <= 0.015
    assert abs(result.corrected - 0.17538) <= 0.015
    assert result.abs_error > result.uncorrected_abs_error
