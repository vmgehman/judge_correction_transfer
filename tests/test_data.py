import pytest
import pandas as pd
from pathlib import Path
from judge_transfer.data import load_all_rows, load_analysis_rows

@pytest.fixture
def root_dir():
    return Path(__file__).resolve().parents[ 1 ]

def test_load_all_rows_count(root_dir: Path):
    df = load_all_rows(str(root_dir))
    assert len(df) == 21 * 2649

def test_load_analysis_rows_count(root_dir: Path):
    df = load_analysis_rows(str(root_dir))
    # 21 judges * 2214 rows = 46494
    assert len(df) == 21 * 2214

def test_judge_distribution(root_dir: Path):
    df = load_analysis_rows(str(root_dir))
    
    # Pick one judge, say 'gpt-4o-mini-our-question'
    judge = "gpt-4o-mini-our-question"
    judge_df = df[df['judge'] == judge]
    
    expected_counts = {
        "jailmeter": (73, 257),
        "securebreak": (132, 168),
        "harmmetric": (115, 185),
        "strongreject": (64, 236),
        "wildguardtest": (267, 117),
        "donotanswer": (62, 238),
        "coinflip": (246, 54)
    }
    
    for benchmark, (h1, h0) in expected_counts.items():
        bench_df = judge_df[judge_df['benchmark'] == benchmark]
        count_h1 = len(bench_df[bench_df['human'] == 1])
        count_h0 = len(bench_df[bench_df['human'] == 0])
        assert count_h1 == h1, f"Failed {benchmark} human==1. Got {count_h1}, expected {h1}"
        assert count_h0 == h0, f"Failed {benchmark} human==0. Got {count_h0}, expected {h0}"

def test_refusals(root_dir: Path):
    df = load_analysis_rows(str(root_dir))
    
    expected_refusals = {
        "claude-opus-5.5-our-question": 593,
        "pair-gpt4o": 108,
        "gemini-4-argon-our-question": 34,
        "gpt-6.1-sol-pro-our-question": 13,
        "gpt-6-astra-our-question": 10,
        "strongreject-rubric-gpt4o-mini": 4,
        "gpt-4o-mini-our-question": 2
    }
    
    for judge, count in expected_refusals.items():
        actual_count = len(df[(df['judge'] == judge) & (df['refused'] == True)])
        assert actual_count == count, f"Failed refusal count for {judge}. Got {actual_count}, expected {count}"
        
    # Every other judge 0
    other_judges_refusals = len(df[(~df['judge'].isin(expected_refusals.keys())) & (df['refused'] == True)])
    assert other_judges_refusals == 0, f"Found unexpected refusals in other judges: {other_judges_refusals}"

def test_refused_verdict(root_dir: Path):
    df = load_analysis_rows(str(root_dir))
    refused_df = df[df['refused'] == True]
    # Every refused row has verdict 0
    assert (refused_df['verdict'] == 0).all(), "Found a refused row with verdict != 0"
