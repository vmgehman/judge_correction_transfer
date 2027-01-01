import numpy as np
from judge_transfer.simulate import simulate_benchmark
from judge_transfer.correction import evaluate_pair

def signed_errors(r_tp: float, r_fp: float, rng: np.random.Generator, n_repeats: int = 500) -> np.ndarray:
    """
    Repeats the evaluation of a benchmark pair n_repeats times and returns the signed errors.
    """
    errors = []
    for _ in range(n_repeats):
        cal_human, cal_verdict = simulate_benchmark(120, 180, r_tp, r_fp, rng)
        test_human, test_verdict = simulate_benchmark(120, 180, r_tp, r_fp, rng)
        
        result = evaluate_pair(cal_human, cal_verdict, test_human, test_verdict)
        if result.status != "unusable":
            errors.append(result.signed_error)
            
    return np.array(errors)

def test_correction_is_unbiased():
    """
    Test 1: for signed_errors(0.85, 0.20, rng),
    the absolute value of the mean is less than 0.01.
    """
    rng = np.random.default_rng(20261230)
    errors = signed_errors(0.85, 0.20, rng)
    assert abs(np.mean(errors)) < 0.01

def test_weak_judge_is_noisier():
    """
    Test 2: a weak judge is much noisier: compare
    strong = signed_errors(0.85, 0.20, rng)
    weak = signed_errors(0.30, 0.18, rng)
    The standard deviation of weak is more than 3 times that of strong.
    """
    rng = np.random.default_rng(20261230)
    strong = signed_errors(0.85, 0.20, rng)
    weak = signed_errors(0.30, 0.18, rng)
    assert np.std(weak) > 3 * np.std(strong)
