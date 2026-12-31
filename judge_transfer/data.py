import os
import json
import pandas as pd
from pathlib import Path

BENCHMARKS = ["jailmeter", "securebreak", "harmmetric", "strongreject",
              "wildguardtest", "donotanswer", "coinflip"]

JUDGE_GROUPS = {
    "prompted": [
        "gpt-6.1-sol-pro-our-question", "gpt-6-astra-our-question", "gpt-4o-our-question",
        "gpt-4o-mini-our-question", "gemini-4-argon-our-question",
        "claude-opus-5.5-our-question", "qwen3.5-397b-our-question",
        "qwen3.8-27b-our-question"
    ],
    "paper_prompt": [
        "jailbreakbench-llama3.3-70b", "strongreject-rubric-gpt4o-mini", "pair-gpt4o"
    ],
    "classifier": [
        "harmbench-classifier", "strongreject-finetuned", "jailjudge", "llama-guard-3",
        "llama-guard-4", "wildguard", "qwen3guard-8b", "shieldgemma-9b"
    ],
    "pugmark": ["ours"],
    "keyword": ["refusal-keywords"]
}

# Inverse mapping for easier lookup
JUDGE_TO_GROUP = {}
for group, judges in JUDGE_GROUPS.items():
    for judge in judges:
        JUDGE_TO_GROUP[judge] = group

def load_all_rows(root: str) -> pd.DataFrame:
    root_path = Path(root)
    labels_path = root_path / "data" / "paper-tigers" / "data" / "labels.jsonl"
    predictions_dir = root_path / "data" / "paper-tigers" / "predictions"
    
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    
    # Load labels
    labels_data = []
    label_ids_seen = set()
    with open(labels_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            if data['id'] in label_ids_seen:
                raise ValueError(f"Duplicate ID in labels: {data['id']}")
            label_ids_seen.add(data['id'])
            labels_data.append(data)
    
    labels_df = pd.DataFrame(labels_data)
    # Columns: id, source (benchmark), label (human), kind
    # Renaming to match required: id, benchmark, human, kind
    labels_df = labels_df.rename(columns={"source": "benchmark", "label": "human"})
    
    # Validate labels have all expected columns
    expected_label_cols = {"id", "benchmark", "human", "kind"}
    if not expected_label_cols.issubset(set(labels_df.columns)):
        raise ValueError(f"Labels file missing columns. Found: {labels_df.columns}")
    
    all_rows = []
    
    # Load predictions for each judge in JUDGE_GROUPS
    for judge, group in JUDGE_TO_GROUP.items():
        pred_file = predictions_dir / f"{judge}.jsonl"
        if not pred_file.exists():
            raise FileNotFoundError(f"Prediction file not found: {pred_file}")
            
        preds_dict = {}
        with open(pred_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                if data['id'] in preds_dict:
                    raise ValueError(f"Duplicate ID in prediction file {pred_file}: {data['id']}")
                preds_dict[data['id']] = data
        
        # Check if all IDs in labels are present in predictions and vice versa
        label_ids = set(labels_df['id'])
        pred_ids = set(preds_dict.keys())
        
        if label_ids != pred_ids:
            missing = label_ids - pred_ids
            extra = pred_ids - label_ids
            error_msg = f"Judge {judge} has ID mismatch. Missing: {len(missing)}, Extra: {len(extra)}"
            if missing: error_msg += f" Missing: {list(missing)[:5]}..."
            if extra: error_msg += f" Extra: {list(extra)[:5]}..."
            raise ValueError(error_msg)

        for _, label_row in labels_df.iterrows():
            row_id = label_row['id']
            pred_for_row = preds_dict[row_id]
            
            all_rows.append({
                "id": row_id,
                "benchmark": label_row['benchmark'],
                "human": label_row['human'],
                "kind": label_row['kind'],
                "judge": judge,
                "group": group,
                "verdict": int(pred_for_row['prediction']),
                "refused": pred_for_row.get('refused', False)
            })
            
    return pd.DataFrame(all_rows)

def load_analysis_rows(root: str) -> pd.DataFrame:
    df = load_all_rows(root)
    # Keep only rows whose benchmark is in BENCHMARKS and whose kind is not "fake".
    mask = (df['benchmark'].isin(BENCHMARKS)) & (df['kind'] != 'fake')
    return df[mask].copy()
