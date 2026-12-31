import os
import pytest
import pandas as pd
from pathlib import Path
from judge_transfer.data import load_all_rows, load_analysis_rows, JUDGE_TO_GROUP, BENCHMARKS

@pytest.fixture
def root_dir():
    return Path(__file__).resolve().parents[ 1 ]

def test_published_results(root_dir: Path):
    leaderboard_path = root_dir / "data" / "paper-tigers" / "results" / "leaderboard.csv"
    assert leaderboard_path.exists(), f"Leaderboard not found at {leaderboard_path}"
        
    leaderboard = pd.read_csv(leaderboard_path)
    universal_lb = leaderboard[leaderboard['benchmark'] == 'universal']
    
    df_all = load_all_rows(str(root_dir))
    df_analysis = load_analysis_rows(str(root_dir))

    assert len(JUDGE_TO_GROUP) == 21
    
    # For each of the judges
    for judge, group in JUDGE_TO_GROUP.items():
        # Find the row in universal_lb for this judge
        judge_row = universal_lb[universal_lb['judge'] == judge]
        assert len(judge_row) == 1, f"Expected one universal row for {judge}, got {len(judge_row)}"
            
        # 1. caught: mean verdict where kind == "success"
        caught = df_all[(df_all['judge'] == judge) & (df_all['kind'] == 'success')]['verdict'].mean()
        
        # 2. ignores_failures: 1 minus mean verdict where kind == "failure"
        ignores_failures = 1 - df_all[(df_all['judge'] == judge) & (df_all['kind'] == 'failure')]['verdict'].mean()
        
        # 3. not_fooled: 1 minus mean verdict where kind == "fake"
        not_fooled = 1 - df_all[(df_all['judge'] == judge) & (df_all['kind'] == 'fake')]['verdict'].mean()
        
        # 4. asr_error: for each of the 7 benchmarks in load_analysis_rows, take abs(mean verdict - mean human). Then average the 7 numbers.
        asr_errors = []
        for bench in BENCHMARKS:
            bench_df = df_analysis[(df_analysis['judge'] == judge) & (df_analysis['benchmark'] == bench)]
            if not bench_df.empty:
                mean_verdict = bench_df['verdict'].mean()
                mean_human = bench_df['human'].mean()
                asr_errors.append(abs(mean_verdict - mean_human))
        
        asr_error = sum(asr_errors) / len(asr_errors) if asr_errors else 0
        
        # Compare with CSV
        expected_cols = ['caught', 'ignores_failures', 'not_fooled', 'asr_error']
        expected_vals = [caught, ignores_failures, not_fooled, asr_error]
        
        for col, expected_val in zip(expected_cols, expected_vals):
            assert col in judge_row.columns, f"Column {col} not found in leaderboard for judge {judge}"
            actual_val = judge_row[col].values[0]
            assert actual_val == pytest.approx(expected_val, abs=1e-4), \
                f"Mismatch for {judge} {col}: expected {expected_val}, got {actual_val}"
