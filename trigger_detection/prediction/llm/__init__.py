"""
Model wrapper for LLM-based trigger detection to integrate with the evaluation framework.
"""

import json
import re
from typing import List
from string import Template

from trigger_detection.configs.model_config import (
    get_model_config,
    get_batch_config
)
from trigger_detection.prediction import PredictionModel, Span
from trigger_detection.llm_providers import (
    LLMProvider,
    HuggingFaceProvider,
    LiteLLMProvider,
    extract_json_from_string
)


# Common base for both zero-shot and few-shot prompts
PROMPT_BASE = '''Your task is to act as an expert linguist and identify the event triggers in a sentence. An event trigger is the specific word or multi-word phrase that most clearly signifies an event or action.

**Guidelines:**
- Only mark the main predicate, not auxiliaries (e.g., "will cook" → mark "cook", not "will")
- Include particles with phrasal verbs (e.g., "turn on", "break down")
- For light verbs, mark only the verb, not the full phrase (e.g., "take a walk" → mark "take")
- Use conservative judgment for ambiguous cases
- Provide a confidence score (0.0-1.0) for each trigger

**Instructions:**
1.  Identify all event triggers in the sentence.
2.  For each trigger, provide its exact text, start and end character offsets, and confidence.
3.  Respond with a single JSON object containing a key "triggers".
4.  The value of "triggers" should be a list of JSON objects, where each object has the keys "text", "start", "end", and "confidence".
5.  If no triggers are found, return an empty list.'''

ZERO_SHOT_PROMPT = Template(PROMPT_BASE + '''
6.  Character offsets are 0-indexed, with "start" being inclusive and "end" being exclusive.

**Output Format:**
```json
{
  "triggers": [
    {"text": "trigger_word", "start": 0, "end": 12, "confidence": 1.0}
  ]
}
```

Sentence: "${sentence}"
Response:
```
''')


FEW_SHOT_PROMPT = Template(PROMPT_BASE + '''

Examples:

Sentence: "Check the oil level and inflate the tires."
```json
{
"triggers": [
  {"text": "Check", "start": 0, "end": 5, "confidence": 1.0},
  {"text": "inflate", "start": 24, "end": 31, "confidence": 1.0}
]
}
```

Sentence: "You should turn on the headlights before driving."
```json
{
"triggers": [
  {"text": "turn on", "start": 11, "end": 18, "confidence": 1.0},
  {"text": "driving", "start": 41, "end": 48, "confidence": 0.9}
]
}
```

Sentence: "Preheat the oven and grease the baking pan."
```json
{
"triggers": [
  {"text": "Preheat", "start": 0, "end": 7, "confidence": 1.0},
  {"text": "grease", "start": 21, "end": 27, "confidence": 1.0}
]
}
```

Sentence: "The mixing of ingredients takes about 5 minutes."
```json
{
"triggers": [
  {"text": "mixing", "start": 4, "end": 10, "confidence": 1.0},
  {"text": "takes", "start": 26, "end": 31, "confidence": 0.9}
]
}
```

Sentence: "Cut the fabric along the pattern line."
```json
{
"triggers": [
  {"text": "Cut", "start": 0, "end": 3, "confidence": 1.0}
]
}
```

Sentence: "Thread the needle and stitch the seam carefully."
```json
{
"triggers": [
  {"text": "Thread", "start": 0, "end": 6, "confidence": 1.0},
  {"text": "stitch", "start": 22, "end": 28, "confidence": 1.0}
]
}
```

Sentence: "Do not overwater the plants during winter."
```json
{
"triggers": [
  {"text": "overwater", "start": 7, "end": 16, "confidence": 1.0}
]
}
```

Sentence: "Trim the hedges and rake the fallen leaves."
```json
{
"triggers": [
  {"text": "Trim", "start": 0, "end": 4, "confidence": 1.0},
  {"text": "rake", "start": 20, "end": 24, "confidence": 1.0}
]
}
```

Sentence: "Warm up your muscles before starting the workout."
```json
{
"triggers": [
  {"text": "Warm up", "start": 0, "end": 7, "confidence": 1.0},
  {"text": "starting", "start": 32, "end": 40, "confidence": 0.9}
]
}
```

Sentence: "Stretch your hamstrings and hold for 30 seconds."
```json
{
"triggers": [
  {"text": "Stretch", "start": 0, "end": 7, "confidence": 1.0},
  {"text": "hold", "start": 28, "end": 32, "confidence": 1.0}
]
}
```

Sentence: "A simple sentence with no events."
Response:
```json
{
  "triggers": []
}
```

Sentence: "${sentence}"
Response:
```
''')


class Predictor(PredictionModel):
    """
    Wrapper for using a few-shot LLM for trigger detection.
    This class follows the dynamic plugin structure for the evaluation CLI.
    """

    def __init__(self, model_name: str, prompt_type: str = "few-shot"):
        """
        Initialize the LLM prediction model.

        Args:
            model_name: The name of the LLM model to use.
            prompt_type: Type of prompting strategy ('few-shot' or
                'zero-shot'). Default is 'few-shot'.
        """
        model_short_name = model_name.split("/")[-1]
        prompt_suffix = "ZS" if prompt_type == "zero-shot" else "FS"
        super().__init__(name=f"LLM-{model_short_name}-{prompt_suffix}")

        # Store prompt type and select template
        self.prompt_type = prompt_type
        if prompt_type == "zero-shot":
            self.prompt_template = ZERO_SHOT_PROMPT
        elif prompt_type == "few-shot":
            self.prompt_template = FEW_SHOT_PROMPT
        else:
            raise ValueError(
                f"Invalid prompt_type: {prompt_type}. "
                "Must be 'few-shot' or 'zero-shot'"
            )

        if model_short_name == model_name:  # No slash found
            # Get model configuration
            config = get_model_config(model_name)
            provider_type = config.get("provider", "huggingface")
            model_id = config["model_id"]

            # Create provider based on type
            if provider_type == "litellm":
                print(f"Using LiteLLM provider for {model_name}")
                # Get batch configuration for this model
                batch_config = get_batch_config(model_name)
                self.provider = LiteLLMProvider(
                    model_id=model_id,
                    generation_params=config["generation_params"],
                    max_workers=batch_config["max_workers"]
                )
            elif provider_type == "huggingface":
                print(f"Using HuggingFace provider for {model_name}")
                self.provider = HuggingFaceProvider(
                    model_id=model_id,
                    generation_params=config["generation_params"],
                    **config["model_optimizations"]
                )
            else:
                raise ValueError(
                    f"Unknown provider type: {provider_type}"
                )
        else:
            raise NotImplementedError(
                "Direct model paths are not supported. "
                "Use model names from model_config.py"
            )

    @staticmethod
    def prep_argparser(parser):
        """
        Add model-specific arguments to the evaluation CLI.
        """
        parser.add_argument(
            "--model-name",
            type=str,
            default="gemma-7b",
            help="The name of the LLM model to use (e.g., 'gemma-7b', "
                 "'qwen3-14b')."
        )
        parser.add_argument(
            "--prompt-type",
            type=str,
            default="few-shot",
            choices=["few-shot", "zero-shot"],
            help="Prompting strategy: 'few-shot' (5 examples) or "
                 "'zero-shot' (no examples). Default: 'few-shot'."
        )

    @staticmethod
    def from_args(args):
        """
        Create a model instance from parsed arguments.
        """
        return Predictor(
            model_name=args.model_name,
            prompt_type=args.prompt_type
        )

    def predict(self, sentence: str, **kwargs) -> List[Span]:
        """
        Predict event triggers in a sentence using the configured prompt.

        Args:
            sentence: Input sentence to analyze.
            **kwargs: Additional arguments.

        Returns:
            List of Span objects representing predicted triggers.
        """
        prompt = self.prompt_template.substitute(sentence=sentence)

        response_text = self.provider.generate(prompt)
        json_str = extract_json_from_string(response_text)
        try:
            # Parse the JSON response
            response_json = json.loads(json_str)
            triggers = response_json.get("triggers", [])

            spans = []
            for trigger_info in triggers:
                # Ensure required keys are present
                if all(k in trigger_info for k in ['text', 'start', 'end']):
                    # Use LLM-provided confidence if available, else default
                    confidence = trigger_info.get('confidence', 0.9)
                    spans.append(Span(
                        start=trigger_info['start'],
                        end=trigger_info['end'],
                        text=trigger_info['text'],
                        confidence=confidence
                    ))

            return spans

        except json.JSONDecodeError as e:
            print(f"Error decoding JSON from LLM response: {e}")
            print(f"Response was: {response_text}")
            return []
        except Exception as e:
            print(f"Error during LLM prediction for sentence '{sentence[:30]}...': {e}")
            return []

    def predict_batch(self, sentences: List[str],
                      **kwargs) -> List[List[Span]]:
        """
        Batch prediction for multiple sentences using provider's batch
        generation.

        Args:
            sentences: List of input sentences
            **kwargs: Additional arguments

        Returns:
            List of predictions for each sentence (List[Span] for each)
        """
        if not sentences:
            return []

        # Generate all prompts using configured template
        prompts = [
            self.prompt_template.substitute(sentence=s)
            for s in sentences
        ]

        # Batch generate responses
        responses = self.provider.generate_batch(prompts)

        # Parse all responses
        all_spans = []
        for sentence, response_text in zip(sentences, responses):
            try:
                json_str = extract_json_from_string(response_text)
                response_json = json.loads(json_str)
                triggers = response_json.get("triggers", [])

                spans = [
                    Span(
                        start=t['start'],
                        end=t['end'],
                        text=t['text'],
                        confidence=t.get('confidence', 0.9)
                    )
                    for t in triggers
                    if all(k in t for k in ['text', 'start', 'end'])
                ]
                all_spans.append(spans)

            except json.JSONDecodeError as e:
                print(f"⚠️ JSON decode error for sentence "
                      f"'{sentence[:30]}...': {e}")
                all_spans.append([])
            except Exception as e:
                print(f"⚠️ Parse error for sentence "
                      f"'{sentence[:30]}...': {e}")
                all_spans.append([])

        return all_spans


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Test LiteLLM provider with a simple prompt"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Model name from model_config.py (e.g., 'gpt-3.5-turbo', "
             "'claude-sonnet', 'gemini-flash')"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Hello! Please respond with a friendly greeting.",
        help="Test prompt to send (default: hello world prompt)"
    )
    args = parser.parse_args()

    print(f"Testing LiteLLM provider with model: {args.model_name}")
    print(f"Prompt: {args.prompt}")
    print("-" * 60)

    try:
        # Get model configuration
        config = get_model_config(args.model_name)
        provider_type = config.get("provider", "huggingface")

        if provider_type != "litellm":
            print(
                f"⚠️  Warning: Model '{args.model_name}' uses provider "
                f"'{provider_type}', not 'litellm'"
            )
            print("This test is designed for API-based models.")
            print(
                "Try: gpt-3.5-turbo, claude-haiku, gemini-flash, etc."
            )
            exit(1)

        model_id = config["model_id"]
        generation_params = config["generation_params"]

        print(f"✅ Model ID: {model_id}")
        print(f"✅ Generation params: {generation_params}")
        print("-" * 60)

        # Initialize provider
        provider = LiteLLMProvider(
            model_id=model_id,
            generation_params=generation_params
        )

        # Send test prompt
        print("\n🚀 Sending request...")
        response = provider.generate(args.prompt)

        print("\n" + "=" * 60)
        print("RESPONSE:")
        print("=" * 60)
        print(response)
        print("=" * 60)

        print("\n✅ Test successful!")

    except ImportError as e:
        print(f"\n❌ Import error: {e}")
        print("\nMake sure litellm is installed:")
        print("  pip install litellm")
    except ValueError as e:
        print(f"\n❌ Configuration error: {e}")
        print("\nAvailable API models in model_config.py:")
        print("  - gpt-4-turbo, gpt-4, gpt-3.5-turbo")
        print("  - claude-sonnet, claude-opus, claude-haiku")
        print("  - gemini-pro, gemini-flash")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Check API key is set:")
        print("     export OPENAI_API_KEY='...'")
        print("     export ANTHROPIC_API_KEY='...'")
        print("     export GEMINI_API_KEY='...'")
        print("  2. Verify API key is valid")
        print("  3. Check internet connection")
        print("  4. See IMPLEMENTATION.md for more help")
