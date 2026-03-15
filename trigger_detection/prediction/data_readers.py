"""
Data readers for loading silver standard data and model predictions.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from . import SilverExample, PredictionExample, Span


def load_silver_data(filepath: Path) -> List[SilverExample]:
    """
    Load silver standard data from JSONL file.
    
    Args:
        filepath: Path to silver data JSONL file
        
    Returns:
        List of SilverExample objects
    """
    examples = []
    
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                
                # Create span object
                span_data = data["span"]
                span = Span(
                    start=span_data["start"],
                    end=span_data["end"],
                    text=span_data.get("text"),
                    confidence=data.get("confidence")
                )
                
                # Create silver example
                example = SilverExample(
                    doc_id=data["doc_id"],
                    step_id=data["step_id"],
                    sentence=data["sentence"],
                    span=span,
                    predicted_trigger=data.get("predicted_trigger", ""),
                    predicted_example=data.get("predicted_example", ""),
                    match_method=data.get("match_method", ""),
                    scores=data.get("scores", {})
                )
                
                examples.append(example)
                
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Error parsing line {line_num} in {filepath}: {e}")
                continue
    
    print(f"Loaded {len(examples)} silver examples from {filepath}")
    return examples


def load_predictions(filepath: Path) -> List[PredictionExample]:
    """
    Load model predictions from JSONL file.
    
    Expected format:
    {"doc_id": 45, "step_id": 2, "spans": [{"start": 0, "end": 3, "confidence": 0.95}]}
    
    Args:
        filepath: Path to predictions JSONL file
        
    Returns:
        List of PredictionExample objects
    """
    predictions = []
    
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                
                # Parse spans
                spans = []
                for span_data in data.get("spans", []):
                    span = Span(
                        start=span_data["start"],
                        end=span_data["end"],
                        text=span_data.get("text"),
                        confidence=span_data.get("confidence")
                    )
                    spans.append(span)
                
                # Create prediction example
                prediction = PredictionExample(
                    doc_id=data["doc_id"],
                    step_id=data["step_id"],
                    sentence=data.get("sentence"),
                    spans=spans
                )
                
                predictions.append(prediction)
                
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Error parsing line {line_num} in {filepath}: {e}")
                continue
    
    print(f"Loaded {len(predictions)} predictions from {filepath}")
    return predictions


def align_predictions(
    silver_data: List[SilverExample], 
    predictions: List[PredictionExample]
) -> List[Tuple[SilverExample, PredictionExample]]:
    """
    Align silver data with predictions by doc_id and step_id.
    
    Args:
        silver_data: List of silver examples (ground truth)
        predictions: List of model predictions
        
    Returns:
        List of (silver_example, prediction) pairs
    """
    # Create lookup for predictions
    pred_lookup = {}
    for pred in predictions:
        key = (pred.doc_id, pred.step_id)
        pred_lookup[key] = pred
    
    # Align with silver data
    aligned = []
    missing_predictions = 0
    
    for silver in silver_data:
        key = (silver.doc_id, silver.step_id)
        
        if key in pred_lookup:
            aligned.append((silver, pred_lookup[key]))
        else:
            # Create empty prediction for missing cases
            empty_pred = PredictionExample(
                doc_id=silver.doc_id,
                step_id=silver.step_id,
                sentence=silver.sentence,
                spans=[]
            )
            aligned.append((silver, empty_pred))
            missing_predictions += 1
    
    print(f"Aligned {len(aligned)} examples")
    if missing_predictions > 0:
        print(f"Warning: {missing_predictions} examples missing predictions")
    
    return aligned


def load_data(filepath):
    """
    Legacy function for backward compatibility.
    (Placeholder function)
    """
    # In a real scenario, this would parse different data formats (e.g., JSON, CSV)
    # and return predictions and labels.
    return [], []
