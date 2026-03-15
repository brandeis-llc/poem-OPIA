"""
VerbNet Parser model wrapper for event trigger detection.

This module provides integration with the VerbNet semantic parser HTTP service
to extract event triggers from sentences using VerbNet frame semantics.
"""

from pathlib import Path
from typing import List, Optional
import requests
from urllib.parse import quote

from .. import PredictionModel, Span


class Predictor(PredictionModel):
    """
    VerbNet Parser model wrapper using HTTP API.

    Extracts event triggers by querying a VerbNet semantic parser service
    and identifying predicate tokens in the semantic parse output.
    """

    def __init__(self, api_url: str = "http://localhost:8372", name: str = "VNP"):
        """
        Initialize VerbNet Parser model.

        Args:
            api_url: Base URL for VerbNet parser service
            name: Model name for identification
        """
        super().__init__(name=name)
        self.api_url = api_url.rstrip('/')
        self.endpoint = f"{self.api_url}/predict/semantics"

    def predict(self, sentence: str, **kwargs) -> List[Span]:
        """
        Predict event triggers in a sentence using VerbNet parser.

        Args:
            sentence: Input sentence
            **kwargs: Additional arguments (unused)

        Returns:
            List of predicted trigger spans
        """
        try:
            # Query VerbNet parser API
            response = requests.get(
                self.endpoint,
                params={"utterance": sentence},
                timeout=10
            )
            response.raise_for_status()
            data = response.json()

            # Extract predicates from response
            spans = self._extract_predicates(sentence, data)
            return spans

        except requests.RequestException as e:
            # Log error and return empty predictions on failure
            print(f"Warning: VerbNet API request failed for sentence: {sentence[:50]}... Error: {e}")
            return []
        except Exception as e:
            print(f"Warning: Failed to parse VerbNet response for: {sentence[:50]}... Error: {e}")
            return []

    def _extract_predicates(self, sentence: str, data: dict) -> List[Span]:
        """
        Extract predicate spans from VerbNet parser output.

        Args:
            sentence: Original sentence
            data: VerbNet parser JSON response

        Returns:
            List of Span objects for predicates
        """
        spans = []
        tokens = data.get('tokens', [])

        # Find tokens marked as predicates
        predicates = [t for t in tokens if t.get('isPredicate', False)]

        for pred_token in predicates:
            # Get predicate text
            pred_text = pred_token.get('text', '').strip()

            # Skip empty or invalid predicates
            if not pred_text or pred_text == '.':
                continue

            # Map token to character position in sentence
            # Strategy: Find first occurrence of predicate text in sentence
            char_start = sentence.find(pred_text)

            if char_start >= 0:
                char_end = char_start + len(pred_text)
                spans.append(Span(
                    start=char_start,
                    end=char_end,
                    text=pred_text,
                    confidence=1.0
                ))

        return spans

    def health_check(self) -> bool:
        """
        Check if VerbNet parser service is running.

        Returns:
            True if service is accessible, False otherwise
        """
        try:
            response = requests.get(
                self.endpoint,
                params={"utterance": "test"},
                timeout=5
            )
            return response.status_code == 200
        except:
            return False

    def get_info(self) -> dict:
        """Get model information."""
        return {
            "model_name": self.name,
            "api_url": self.api_url,
            "endpoint": self.endpoint,
            "approach": "VerbNet semantic parsing",
            "integration": "HTTP API"
        }

    @staticmethod
    def prep_argparser(parser: "argparse.ArgumentParser") -> None:
        """Add model-specific arguments to the argument parser."""
        parser.add_argument('--api-url', type=str, default="http://localhost:8372", help="VerbNet parser API base URL.")

    @staticmethod
    def from_args(args: "argparse.Namespace") -> "Predictor":
        """Create a model instance from parsed command-line arguments."""
        print(f"Initializing VNP running at: {args.api_url}")
        model = Predictor(api_url=args.api_url)
        print("Checking API health...")
        if not model.health_check():
            raise RuntimeError(f"VerbNet parser service not responding at {args.api_url}")
        print("✓ API is accessible")
        return model
