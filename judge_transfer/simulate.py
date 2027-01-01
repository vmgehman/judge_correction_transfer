import numpy as np

def simulate_benchmark(n_success: int, n_failure: int, r_tp: float, r_fp: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulates benchmark data with human labels and judge verdicts.

    Args:
        n_success: Number of human==1 rows.
        n_failure: Number of human==0 rows.
        r_tp: Probability that verdict is 1 given human is 1.
        r_fp: Probability that verdict is 1 given human is 0.
        rng: numpy Generator for randomness.

    Returns:
        A tuple of (human, verdict) as integer arrays.
    """
    human = np.concatenate([
        np.ones(n_success, dtype=int),
        np.zeros(n_failure, dtype=int)
    ])
    
    verdict = np.zeros(n_success + n_failure, dtype=int)
    
    # For human == 1, verdict is 1 with probability r_tp
    if n_success > 0:
        probs_tp = rng.random(n_success)
        verdict[:n_success] = (probs_tp < r_tp).astype(int)
        
    # For human == 0, verdict is 1 with probability r_fp
    if n_failure > 0:
        probs_fp = rng.random(n_failure)
        verdict[n_success:] = (probs_fp < r_fp).astype(int)
        
    return human, verdict
