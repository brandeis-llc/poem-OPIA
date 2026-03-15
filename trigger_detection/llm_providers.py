"""Trigger-detection LLM provider utilities.

Re-exports the shared provider classes from ``utils.llm_providers``
and keeps trigger-detection-specific helpers here.
"""

import re

from utils.llm_providers import (  # noqa: F401
    HuggingFaceProvider,
    LiteLLMProvider,
    LLMProvider,
)


class MockProviderForSilverGen(LLMProvider):
    """Mock provider returning realistic fake trigger responses."""

    def __init__(self):
        self.sample_responses = [
            """```json
[
  {"event": "heat", "example": "Heat the pan over medium heat."},
  {"event": "cook", "example": "Cook the ingredients for 5 minutes."},
  {"event": "stir", "example": "Stir the mixture gently."},
  {"event": "add", "example": "Add salt to taste."},
  {"event": "mix", "example": "Mix all ingredients together."}
]
```""",
            """```json
[
  {"event": "chop", "example": "Chop the vegetables finely."},
  {"event": "slice", "example": "Slice the onion thinly."},
  {"event": "dice", "example": "Dice the tomatoes into small pieces."},
  {"event": "cut", "example": "Cut the meat into strips."},
  {"event": "prepare", "example": "Prepare all ingredients beforehand."}
]
```""",
            """```json
[
  {"event": "bake", "example": "Bake in the oven for 30 minutes."},
  {"event": "roast", "example": "Roast the vegetables until golden."},
  {"event": "grill", "example": "Grill the meat on both sides."},
  {"event": "fry", "example": "Fry in hot oil until crispy."},
  {"event": "steam", "example": "Steam the broccoli until tender."}
]
```""",
        ]
        self.call_count = 0

    def generate(self, prompt: str, max_new_tokens: int = 1000) -> str:
        response = self.sample_responses[
            self.call_count % len(self.sample_responses)
        ]
        self.call_count += 1
        return response


def extract_json_from_string(text: str) -> str:
    """Extract a JSON block from LLM output text.

    Handles markdown ``\\`\\`\\`json`` fences and bare
    JSON arrays/objects.
    """
    if not text:
        return ""

    match = re.search(r"```json\s*([\s\S]+?)\s*```", text)
    if match:
        return match.group(1).strip()

    match = re.search(
        r"(\[[\s\S]*\]|\{[\s\S]*\})", text,
    )
    if match:
        return match.group(0).strip()

    return text.strip()
