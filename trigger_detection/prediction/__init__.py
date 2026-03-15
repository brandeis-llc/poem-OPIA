"""
Base classes and interfaces for trigger detection prediction models.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Span:
    """Represents a text span with start/end positions."""
    start: int
    end: int
    text: Optional[str] = None
    confidence: Optional[float] = None


@dataclass
class SilverExample:
    """Silver standard training/evaluation example."""
    doc_id: int
    step_id: int
    sentence: str
    span: Span
    predicted_trigger: str
    predicted_example: str
    match_method: str
    scores: Dict[str, float]


@dataclass
class PredictionExample:
    """Model prediction for a sentence."""
    doc_id: int
    step_id: int
    sentence: Optional[str] = None
    spans: Optional[List[Span]] = None


class PredictionModel(ABC):
    """Base class for all trigger detection models."""
    
    def __init__(self, name: str):
        self.name = name

    @staticmethod
    @abstractmethod
    def from_args(args: "argparse.Namespace") -> "PredictionModel":
        """Create a model instance from parsed command-line arguments."""
        pass

    @staticmethod
    @abstractmethod
    def prep_argparser(parser: "argparse.ArgumentParser") -> None:
        """Add model-specific arguments to the argument parser."""
        pass
    
    @abstractmethod
    def predict(self, sentence: str) -> List[Span]:
        """
        Predict trigger spans in a sentence.
        
        Args:
            sentence: Input sentence
            
        Returns:
            List of predicted spans
        """
        pass
    
    def predict_batch(self, sentences: List[str]) -> List[List[Span]]:
        """
        Predict trigger spans for multiple sentences.
        Default implementation calls predict() individually.
        
        Args:
            sentences: List of input sentences
            
        Returns:
            List of predictions for each sentence
        """
        return [self.predict(sentence) for sentence in sentences]


class EvaluationResult:
    """Container for evaluation results."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.metrics = {}
        self.per_example_results = []
        
    def add_metric(self, metric_name: str, value: float):
        """Add a metric result."""
        self.metrics[metric_name] = value
        
    def get_metric(self, metric_name: str) -> float:
        """Get a metric value."""
        return self.metrics.get(metric_name, 0.0)
        
    def add_example_result(self, example_result: Dict[str, Any]):
        """Add per-example result for analysis."""
        self.per_example_results.append(example_result)


# Import existing modules
from .metrics import calculate_accuracy
from .evaluator import Evaluator  
from .data_readers import load_data
