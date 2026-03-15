"""
Model wrapper for BERT-like models to integrate with the evaluation framework.

This module provides a standardized interface for BERT-like models (RoBERTa, BERT)
that have been fine-tuned on event trigger detection tasks.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from .. import Span, PredictionModel

DEFAULT_MODEL_DIR = Path(__file__).parent / "models"


def get_model_dir(backbone_name: str) -> Path:
    """Get the directory for a specific fine-tuned model."""
    return DEFAULT_MODEL_DIR / f"{backbone_name}.maven.ft"


class Predictor(PredictionModel):
    """
    Wrapper class for BERT-like models to integrate with the evaluation framework.

    This class provides a standardized interface for transformer-based models
    that have been fine-tuned for event trigger detection using BIO tagging.
    """

    def __init__(self, model_path: Optional[Path] = None, backbone_name: str = "roberta-base"):
        """
        Initialize the BERT-like model.

        Args:
            model_path: Path to fine-tuned model. If None, uses base model.
            backbone_name: Name of the base model (roberta-base, roberta-large, etc.)
        """
        super().__init__(name=f"BERTlike-{backbone_name}")
        self.model_path = Path(model_path)
        self.backbone_name = backbone_name

        # Model components (will be loaded lazily)
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_model(self):
        """Load the tokenizer and model lazily."""
        if self.tokenizer is None or self.model is None:
            if self.model_path and self.model_path.exists():
                # Load fine-tuned model
                print(f"Loading fine-tuned model from {self.model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForTokenClassification.from_pretrained(self.model_path)
            else:
                # Load base model (for testing or if fine-tuned model not available)
                print(f"Loading base model: {self.backbone_name}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.backbone_name)
                # Initialize with 3 labels: B-TRIGGER, I-TRIGGER, O
                self.model = AutoModelForTokenClassification.from_pretrained(
                    self.backbone_name,
                    num_labels=3
                )

            self.model.to(self.device)
            self.model.eval()

    def predict(self, sentence: str, **kwargs) -> List[Span]:
        """
        Predict event triggers in a sentence.

        Args:
            sentence: Input sentence to analyze
            **kwargs: Additional arguments (unused, for interface compatibility)

        Returns:
            List of Span objects representing predicted triggers
        """
        self._load_model()

        # Tokenize with offset mapping for character position tracking
        inputs = self.tokenizer(
            sentence,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
            return_offsets_mapping=True
        )

        # Move to device
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        offset_mapping = inputs["offset_mapping"][0]  # Remove batch dimension

        # Get predictions
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1)[0]  # Remove batch dimension

        # Convert BIO predictions to character spans
        spans = self._convert_bio_to_spans(
            sentence=sentence,
            predictions=predictions,
            offset_mapping=offset_mapping,
            attention_mask=attention_mask[0]  # Remove batch dimension
        )

        return spans

    def _convert_bio_to_spans(
            self,
            sentence: str,
            predictions: torch.Tensor,
            offset_mapping: torch.Tensor,
            attention_mask: torch.Tensor
    ) -> List[Span]:
        """
        Convert BIO predictions to Span objects.

        Args:
            sentence: Original sentence
            predictions: Model predictions (token-level labels)
            offset_mapping: Token to character mapping
            attention_mask: Attention mask

        Returns:
            List of Span objects
        """
        # Label mapping: 0=O, 1=B-TRIGGER, 2=I-TRIGGER
        spans = []
        current_start = None
        current_end = None

        for i, (pred, offset, mask) in enumerate(zip(predictions, offset_mapping, attention_mask)):
            # Skip padding tokens and special tokens
            if not mask or (offset[0] == 0 and offset[1] == 0):
                # End current span if any before special token
                if current_start is not None:
                    trigger_text = sentence[current_start:current_end]
                    spans.append(Span(current_start, current_end, trigger_text, confidence=1.0))
                    current_start = None
                    current_end = None
                continue

            char_start, char_end = offset.tolist()
            pred_label = pred.item()

            if pred_label == 1:  # B-TRIGGER
                # End previous trigger if exists
                if current_start is not None:
                    trigger_text = sentence[current_start:current_end]
                    spans.append(Span(current_start, current_end, trigger_text, confidence=1.0))

                # Start new trigger
                current_start = char_start
                current_end = char_end

            elif pred_label == 2 and current_start is not None:  # I-TRIGGER
                # Continue current trigger
                current_end = char_end

            else:  # O (Outside)
                # End current trigger if any
                if current_start is not None:
                    trigger_text = sentence[current_start:current_end]
                    spans.append(Span(current_start, current_end, trigger_text, confidence=1.0))
                    current_start = None
                    current_end = None

        # Handle trigger at end of sentence
        if current_start is not None:
            trigger_text = sentence[current_start:current_end]
            spans.append(Span(current_start, current_end, trigger_text, confidence=1.0))

        return spans

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.

        Returns:
            Dictionary containing model metadata
        """
        return {
            "model_type": "transformer",
            "base_model": self.backbone_name,
            "fine_tuned": self.model_path is not None,
            "model_path": str(self.model_path) if self.model_path else None,
            "framework": "transformers",
            "task": "event_trigger_detection",
            "tagging_scheme": "BIO",
            "device": str(self.device)
        }

    def predict_batch(self, sentences: List[str], **kwargs) -> List[List[Span]]:
        """
        Predict triggers for multiple sentences (batch processing).

        Args:
            sentences: List of input sentences
            **kwargs: Additional arguments

        Returns:
            List of predictions, one per sentence
        """
        # TODO: Implement efficient batch processing
        # For now, use default implementation from base class
        return super().predict_batch(sentences)

    @staticmethod
    def prep_argparser(parser: "argparse.ArgumentParser") -> None:
        """Add model-specific arguments to the argument parser."""
        parser.add_argument('--model-path',
                            default=get_model_dir("roberta-base"),
                            type=str,
                            help='Path to the fine-tuned model directory.')

    @staticmethod
    def from_args(args: "argparse.ArgumentParser") -> "Predictor":
        """Create a model instance from parsed command-line arguments."""
        print(f"Initializing BERT-like model from {args.model_path}...")
        return Predictor(model_path=args.model_path)
