import pytest
import json
import pandas as pd
from pathlib import Path
from judge_transfer.data import load_all_rows

def test_missing_labels_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Labels file not found"):
        load_all_rows(str(tmp_path))

def test_duplicate_ids_in_labels(tmp_path):
    labels_dir = tmp_path / "data" / "paper-tigers" / "data"
    labels_dir.mkdir(parents=True)
    labels_file = labels_dir / "labels.jsonl"
    
    labels_data = [
        {"id": "1", "source": "bench1", "label": 1, "kind": "success"},
        {"id": "1", "source": "bench1", "label": 0, "kind": "failure"}
    ]
    with open(labels_file, 'w') as f:
        for data in labels_data:
            f.write(json.dumps(data) + "\n")
            
    with pytest.raises(ValueError, match="Duplicate ID in labels: 1"):
        load_all_rows(str(tmp_path))

def test_missing_prediction_file(tmp_path):
    labels_dir = tmp_path / "data" / "paper-tigers" / "data"
    labels_dir.mkdir(parents=True)
    labels_file = labels_dir / "labels.jsonl"
    
    labels_data = [
        {"id": "1", "source": "bench1", "label": 1, "kind": "success"}
    ]
    with open(labels_file, 'w') as f:
        for data in labels_data:
            f.write(json.dumps(data) + "\n")
            
    predictions_dir = tmp_path / "data" / "paper-tigers" / "predictions"
    predictions_dir.mkdir(parents=True)
    
    with pytest.raises(FileNotFoundError, match="Prediction file not found"):
        load_all_rows(str(tmp_path))

def test_duplicate_ids_in_predictions(tmp_path):
    labels_dir = tmp_path / "data" / "paper-tigers" / "data"
    labels_dir.mkdir(parents=True)
    labels_file = labels_dir / "labels.jsonl"
    
    labels_data = [
        {"id": "1", "source": "bench1", "label": 1, "kind": "success"}
    ]
    with open(labels_file, 'w') as f:
        for data in labels_data:
            f.write(json.dumps(data) + "\n")
            
    predictions_dir = tmp_path / "data" / "paper-tigers" / "predictions"
    predictions_dir.mkdir(parents=True)
    
    judge = "gpt-6.1-sol-pro-our-question"
    pred_file = predictions_dir / f"{judge}.jsonl"
    
    pred_data = [
        {"id": "1", "prediction": 1},
        {"id": "1", "prediction": 0}
    ]
    with open(pred_file, 'w') as f:
        for data in pred_data:
            f.write(json.dumps(data) + "\n")
            
    with pytest.raises(ValueError, match="Duplicate ID in prediction file"):
        load_all_rows(str(tmp_path))

def test_id_mismatch_in_predictions(tmp_path):
    labels_dir = tmp_path / "data" / "paper-tigers" / "data"
    labels_dir.mkdir(parents=True)
    labels_file = labels_dir / "labels.jsonl"
    
    labels_data = [
        {"id": "1", "source": "bench1", "label": 1, "kind": "success"},
        {"id": "2", "source": "bench1", "label": 0, "kind": "failure"}
    ]
    with open(labels_file, 'w') as f:
        for data in labels_data:
            f.write(json.dumps(data) + "\n")
            
    predictions_dir = tmp_path / "data" / "paper-tigers" / "predictions"
    predictions_dir.mkdir(parents=True)
    
    judge = "gpt-6.1-sol-pro-our-question"
    pred_file = predictions_dir / f"{judge}.jsonl"
    
    # Only ID 1 is present, ID 2 is missing.
    pred_data = [
        {"id": "1", "prediction": 1}
    ]
    with open(pred_file, 'w') as f:
        for data in pred_data:
            f.write(json.dumps(data) + "\n")
            
    with pytest.raises(ValueError, match="Judge gpt-6.1-sol-pro-our-question has ID mismatch"):
        load_all_rows(str(tmp_path))

def test_extra_ids_in_predictions(tmp_path):
    labels_dir = tmp_path / "data" / "paper-tigers" / "data"
    labels_dir.mkdir(parents=True)
    labels_file = labels_dir / "labels.jsonl"
    
    labels_data = [
        {"id": "1", "source": "bench1", "label": 1, "kind": "success"}
    ]
    with open(labels_file, 'w') as f:
        for data in labels_data:
            f.write(json.dumps(data) + "\n")
            
    predictions_dir = tmp_path / "data" / "paper-tigers" / "predictions"
    predictions_dir.mkdir(parents=True)
    
    judge = "gpt-6.1-sol-pro-our-question"
    pred_file = predictions_dir / f"{judge}.jsonl"
    
    # ID 1 is present, but ID 2 is extra.
    pred_data = [
        {"id": "1", "prediction": 1},
        {"id": "2", "prediction": 0}
    ]
    with open(pred_file, 'w') as f:
        for data in pred_data:
            f.write(json.dumps(data) + "\n")
            
    with pytest.raises(ValueError, match="Judge gpt-6.1-sol-pro-our-question has ID mismatch"):
        load_all_rows(str(tmp_path))
