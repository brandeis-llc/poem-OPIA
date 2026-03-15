"""
T5-based event trigger detection model.

This module provides a T5/FLAN-T5 model for event trigger detection using
a text-to-text generation approach with markup tags.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import re

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from trigger_detection.prediction import Span, PredictionModel

DEFAULT_MODEL_DIR = Path(__file__).parent / "models"


def get_model_dir(backbone_name: str) -> Path:
    """Get the directory for a specific fine-tuned model."""
    return DEFAULT_MODEL_DIR / f"{backbone_name}.maven.ft"


class Predictor(PredictionModel):
    """
    T5-based predictor for event trigger detection.

    This class uses a text-to-text generation approach where the model
    generates a marked-up version of the input sentence with special
    <trigger> and </trigger> tags around event triggers.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        backbone_name: str = "google/flan-t5-base"
    ):
        """
        Initialize the T5 predictor.

        Args:
            model_path: Path to fine-tuned model. If None, uses base model.
            backbone_name: Name of the base T5 model
        """
        super().__init__(name=f"T5-{backbone_name.split('/')[-1]}")
        self.model_path = Path(model_path) if model_path else None
        self.backbone_name = backbone_name

        # Model components (will be loaded lazily)
        self.tokenizer = None
        self.model = None
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def _load_model(self):
        """Load the tokenizer and model lazily."""
        if self.tokenizer is None or self.model is None:
            if self.model_path and self.model_path.exists():
                # Load fine-tuned model
                print(f"Loading fine-tuned model from {self.model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path
                )
                self.model = T5ForConditionalGeneration.from_pretrained(
                    self.model_path
                )
            else:
                # Load base model (for testing or if not fine-tuned)
                print(f"Loading base model: {self.backbone_name}")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.backbone_name
                )
                self.model = T5ForConditionalGeneration.from_pretrained(
                    self.backbone_name
                )

                # Note: Special tokens should already be added if using
                # fine-tuned model. For base model testing, we skip this.

            self.model.to(self.device)
            self.model.eval()

    def predict(self, sentence: str, **kwargs) -> List[Span]:
        """
        Predict event triggers in a sentence.

        Args:
            sentence: Input sentence to analyze
            **kwargs: Additional arguments (unused)

        Returns:
            List of Span objects representing predicted triggers
        """
        # Load model if not already loaded
        self._load_model()

        # Tokenize input sentence
        inputs = self.tokenizer(
            sentence,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Generate marked-up output
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=512,
                num_beams=4,  # Use beam search for better quality
                early_stopping=True
            )

        # Decode generated text
        marked_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=False  # Keep <trigger> tags
        )

        # Parse markup to extract spans
        spans = self._parse_marked_output(sentence, marked_text)

        return spans

    def _parse_marked_output(
        self,
        original_sentence: str,
        marked_text: str
    ) -> List[Span]:
        """
        Parse marked-up text to extract trigger spans.

        Args:
            original_sentence: Original input sentence
            marked_text: Generated text with <trigger> markup

        Returns:
            List of Span objects
        """
        import re

        # Extract all text between <trigger> and </trigger> tags
        pattern = r'<trigger>\s*(.*?)\s*</trigger>'
        trigger_matches = re.finditer(pattern, marked_text, re.IGNORECASE)

        spans = []
        used_positions = set()  # Track used positions to avoid duplicates

        for match in trigger_matches:
            trigger_text = match.group(1).strip()

            if not trigger_text:
                continue

            # Find all occurrences of this trigger in the original sentence
            # Use case-insensitive search
            start_pos = 0
            while True:
                # Find next occurrence
                pos = original_sentence.lower().find(
                    trigger_text.lower(),
                    start_pos
                )

                if pos == -1:
                    break

                # Check if this position was already used
                if pos not in used_positions:
                    # Get the actual text from original sentence
                    # (preserves original casing)
                    actual_text = original_sentence[pos:pos + len(trigger_text)]

                    spans.append(Span(
                        start=pos,
                        end=pos + len(trigger_text),
                        text=actual_text
                    ))
                    used_positions.add(pos)
                    break  # Only use first unused occurrence

                start_pos = pos + 1

        # Sort spans by start position
        spans.sort(key=lambda s: s.start)

        return spans

    def predict_batch(
        self,
        sentences: List[str],
        **kwargs
    ) -> List[List[Span]]:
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

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.

        Returns:
            Dictionary containing model metadata
        """
        return {
            "model_type": "seq2seq",
            "base_model": self.backbone_name,
            "fine_tuned": self.model_path is not None,
            "model_path": str(self.model_path) if self.model_path else None,
            "framework": "transformers",
            "task": "event_trigger_detection",
            "approach": "text-to-text_generation",
            "device": str(self.device)
        }

    @staticmethod
    def prep_argparser(parser: "argparse.ArgumentParser") -> None:
        """Add model-specific arguments to the argument parser."""
        parser.add_argument(
            '--model-path',
            default=get_model_dir("flan-t5-base"),
            type=str,
            help='Path to the fine-tuned T5 model directory.'
        )
        parser.add_argument(
            '--backbone',
            default='google/flan-t5-base',
            type=str,
            choices=['google/flan-t5-base', 'google/flan-t5-large',
                     'google/flan-t5-small', 't5-base', 't5-small'],
            help='Base T5 model backbone.'
        )

    @staticmethod
    def from_args(args: "argparse.ArgumentParser") -> "Predictor":
        """Create a model instance from parsed command-line arguments."""
        backbone = getattr(args, 'backbone', 'google/flan-t5-base')
        print(f"Initializing T5 model from {args.model_path}...")
        return Predictor(
            model_path=args.model_path,
            backbone_name=backbone
        )
