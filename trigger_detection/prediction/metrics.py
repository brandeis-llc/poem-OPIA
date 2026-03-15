"""
Evaluation metrics for trigger detection.
"""

from collections import defaultdict
from typing import List, Tuple, Dict, Any

from . import SilverExample, PredictionExample, Span
from utils.models import Document


def calculate_accuracy(predictions, labels):
    """
    Legacy accuracy calculation for backward compatibility.
    """
    if not predictions or not labels:
        return 0.0
    correct = sum(1 for p, l in zip(predictions, labels) if p == l)
    return correct / len(predictions)


def exact_match_score(
    aligned_data: List[Tuple[SilverExample, PredictionExample]]
) -> Dict[str, float]:
    """
    Calculate exact match precision, recall, and F1.
    
    Args:
        aligned_data: List of (silver_example, prediction) pairs
        
    Returns:
        Dictionary with precision, recall, f1 scores
    """
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    for silver, prediction in aligned_data:
        gold_span = silver.span
        pred_spans = prediction.spans or []
        
        # Check if any predicted span exactly matches gold span
        exact_match_found = False
        for pred_span in pred_spans:
            if (pred_span.start == gold_span.start and 
                pred_span.end == gold_span.end):
                exact_match_found = True
                true_positives += 1
                break
        
        if not exact_match_found:
            false_negatives += 1
            
        # Count extra predictions as false positives
        if pred_spans:
            # All predictions except the one that matched (if any)
            extra_predictions = len(pred_spans) - (1 if exact_match_found else 0)
            false_positives += extra_predictions
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (
        true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (
        true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (
        precision + recall) > 0 else 0.0
    
    return {
        "exact_match_precision": precision,
        "exact_match_recall": recall,
        "exact_match_f1": f1,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives
    }


def overlap_score(
    aligned_data: List[Tuple[SilverExample, PredictionExample]]
) -> Dict[str, float]:
    """
    Calculate IoU-based overlap precision, recall, and F1.
    
    Args:
        aligned_data: List of (silver_example, prediction) pairs
        
    Returns:
        Dictionary with overlap-based metrics
    """
    total_iou = 0.0
    overlap_matches = 0
    total_examples = len(aligned_data)
    
    for silver, prediction in aligned_data:
        gold_span = silver.span
        pred_spans = prediction.spans or []
        
        if not pred_spans:
            # No prediction - IoU is 0
            total_iou += 0.0
            continue
        
        # Find best IoU among all predicted spans
        best_iou = 0.0
        for pred_span in pred_spans:
            iou = calculate_iou(gold_span, pred_span)
            best_iou = max(best_iou, iou)
        
        total_iou += best_iou
        
        # Count as match if IoU > threshold (e.g., 0.5)
        if best_iou > 0.5:
            overlap_matches += 1
    
    avg_iou = total_iou / total_examples if total_examples > 0 else 0.0
    overlap_accuracy = overlap_matches / total_examples if total_examples > 0 else 0.0
    
    return {
        "avg_iou": avg_iou,
        "overlap_accuracy": overlap_accuracy,
        "overlap_matches": overlap_matches,
        "total_examples": total_examples
    }


def calculate_iou(span1: Span, span2: Span) -> float:
    """
    Calculate Intersection over Union (IoU) between two spans.
    
    Args:
        span1: First span
        span2: Second span
        
    Returns:
        IoU value between 0 and 1
    """
    # Calculate intersection
    intersection_start = max(span1.start, span2.start)
    intersection_end = min(span1.end, span2.end)
    
    if intersection_start >= intersection_end:
        return 0.0  # No intersection
    
    intersection = intersection_end - intersection_start
    
    # Calculate union
    span1_length = span1.end - span1.start
    span2_length = span2.end - span2.start
    union = span1_length + span2_length - intersection
    
    return intersection / union if union > 0 else 0.0


def boundary_tolerance_score(
    aligned_data: List[Tuple[SilverExample, PredictionExample]],
    tolerance: int = 2
) -> Dict[str, float]:
    """
    Calculate precision/recall with boundary tolerance.
    
    Args:
        aligned_data: List of (silver_example, prediction) pairs
        tolerance: Number of characters tolerance for boundaries
        
    Returns:
        Dictionary with boundary-tolerant metrics
    """
    matches = 0
    total_examples = len(aligned_data)
    
    for silver, prediction in aligned_data:
        gold_span = silver.span
        pred_spans = prediction.spans or []
        
        # Check if any predicted span is within tolerance
        match_found = False
        for pred_span in pred_spans:
            if (abs(pred_span.start - gold_span.start) <= tolerance and
                abs(pred_span.end - gold_span.end) <= tolerance):
                match_found = True
                break
        
        if match_found:
            matches += 1
    
    accuracy = matches / total_examples if total_examples > 0 else 0.0
    
    return {
        f"boundary_tolerance_{tolerance}_accuracy": accuracy,
        "matches": matches,
        "total_examples": total_examples
    }


def evaluate_all_metrics(
    aligned_data: List[Tuple[SilverExample, PredictionExample]],
    documents: "Dict[int, Document]",
) -> Dict[str, Dict[str, float]]:
    """
    Calculate all evaluation metrics, grouped by topic and overall.

    Args:
        aligned_data: List of (silver_example, prediction) pairs.
        documents: Dictionary mapping doc_id to Document objects for topic lookup.

    Returns:
        A nested dictionary with metrics grouped by topic and an 'all' key.
    """
    data_by_topic = defaultdict(list)
    for silver, pred in aligned_data:
        # Topic lookup requires the documents dictionary.
        # If not available, all data is grouped under 'all'.
        topic = "all"
        if documents:
            doc = documents.get(silver.doc_id)
            topic = doc.topic if doc else "unknown"
        
        data_by_topic[topic].append((silver, pred))
        data_by_topic["all"].append((silver, pred))

    nested_results = {}
    for topic, topic_data in data_by_topic.items():
        if not topic_data:
            continue
        
        metrics = {}
        # Exact match metrics
        exact_metrics = exact_match_score(topic_data)
        metrics.update(exact_metrics)

        # Overlap metrics
        overlap_metrics = overlap_score(topic_data)
        metrics.update(overlap_metrics)

        # Boundary tolerance metrics
        for tolerance in [1, 2, 5]:
            boundary_metrics = boundary_tolerance_score(topic_data, tolerance)
            metrics.update(boundary_metrics)
        
        nested_results[topic] = metrics

    return nested_results
