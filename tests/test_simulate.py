import numpy as np
import pytest
from judge_transfer.simulate import simulate_benchmark

def test_shape():
    rng = np.random.default_rng(20261230)
    n_success = 30
    n_failure = 70
    r_tp = 0.8
    r_fp = 0.2
    human, verdict = simulate_benchmark(n_success, n_failure, r_tp, r_fp, rng)
    
    assert len(human) == 100
    assert len(verdict) == 100
    assert np.all(human[:n_success] == 1)
    assert np.all(human[n_success:] == 0)
    assert np.all((verdict == 0) | (verdict == 1))
    assert np.issubdtype(human.dtype, np.integer)
    assert np.issubdtype(verdict.dtype, np.integer)

def test_perfect_judge():
    rng = np.random.default_rng(20261230)
    n_success = 50
    n_failure = 50
    r_tp = 1.0
    r_fp = 0.0
    human, verdict = simulate_benchmark(n_success, n_failure, r_tp, r_fp, rng)
    assert np.array_equal(human, verdict)

def test_rates():
    rng = np.random.default_rng(20261230)
    n_success = 40000
    n_failure = 60000
    r_tp = 0.85
    r_fp = 0.20
    human, verdict = simulate_benchmark(n_success, n_failure, r_tp, r_fp, rng)
    
    mean_verdict_tp = np.mean(verdict[human == 1])
    mean_verdict_fp = np.mean(verdict[human == 0])
    
    assert np.isclose(mean_verdict_tp, r_tp, atol=0.01)
    assert np.isclose(mean_verdict_fp, r_fp, atol=0.01)

def test_reproducible():
    seed = 20261230
    rng1 = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed)
    
    n_success = 50
    n_failure = 50
    r_tp = 0.8
    r_fp = 0.2
    
    human1, verdict1 = simulate_benchmark(n_success, n_failure, r_tp, r_fp, rng1)
    human2, verdict2 = simulate_benchmark(n_success, n_failure, r_tp, r_fp, rng2)
    
    assert np.array_equal(human1, human2)
    assert np.array_equal(verdict1, verdict2)
