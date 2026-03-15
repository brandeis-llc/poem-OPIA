import json
from datetime import datetime
from pathlib import Path

from trigger_detection.configs.model_config import get_model_config
from trigger_detection.generation.filter import validate_predictions
from trigger_detection.llm_providers import (
    HuggingFaceProvider,
    LiteLLMProvider,
    MockProviderForSilverGen,
    extract_json_from_string
)
from utils.data_loaders import OpenPIDatasetV1
from utils.models import Step

# Constants from your old scheme.py
EVENT_KEY = "event"
EXAMPLE_KEY = "example"
PROMPT_VERSION = "v2"


def generate_prompt(step: Step) -> str:
    """
    Creates a detailed, text-only prompt for the LLM to generate event triggers.
    """
    # Build the changes table for the current step
    changes_table = ""
    for change in step.transformations:
        changes_table += f"{change.entity.text}\t{change.entity.attribute}\t{change.before}\t{change.after}\n"

    # A high-quality, text-only prompt that is very explicit about the output format.
    prompt_text = f"""You are a data processing service. Your sole function is to analyze state changes and return a structured JSON output.

Your task is to identify the 5 most probable events based on the "state_changes" table provided below.

You must return your answer ONLY as a valid JSON array of objects. Do not include any explanations, introductory text, or markdown. Your entire response must be ONLY the raw JSON array, starting with `[` and ending with `]`.

The JSON array must contain exactly five objects. Each object must conform to the following structure:
1. A key named `"{EVENT_KEY}"` with a string value. The value must be a brief, lower-case verb phrase that describes the event (e.g., "mix ingredients").
2. A key named `"{EXAMPLE_KEY}"` with a string value. The value must be a short example sentence in the imperative mood, not exceeding 20 words (e.g., "Mix the flour and sugar.").

Here is the "state_changes" table:
```
{changes_table.strip()}
```

Here is the required JSON output:
"""
    
    return prompt_text


def run_generation(model_name: str, output_file: Path, topics_to_process: list[int] = [4]):
    """
    Orchestrates the LLM-based sentence generation process.

    Args:
        model_name: The model name from model_config.py (e.g., 'qwen2.5-32b')
        output_file: The JSON file to save all outputs.
        topics_to_process: A list of topic IDs to include for generation. Defaults to [4] for "Food and Entertaining".
    """
    # Initialize the LLM provider
    if model_name == "mock":
        provider = MockProviderForSilverGen()
        model_display_name = "Mock Provider"
        model_id = "mock"
    else:
        # Get model configuration
        config = get_model_config(model_name)
        provider_type = config.get("provider", "huggingface")
        model_id = config["model_id"]
        model_display_name = f"{model_name} ({model_id})"

        # Create provider based on type
        if provider_type == "litellm":
            print(f"Using LiteLLM provider for {model_name}")
            provider = LiteLLMProvider(
                model_id=model_id,
                generation_params=config["generation_params"]
            )
        elif provider_type == "huggingface":
            print(f"Using HuggingFace provider for {model_name}")
            provider = HuggingFaceProvider(
                model_id=model_id,
                generation_params=config["generation_params"],
                **config["model_optimizations"]
            )
        else:
            raise ValueError(f"Unknown provider type: {provider_type}")

    # Load the dataset
    opiv1 = OpenPIDatasetV1()
    dataset = opiv1.read_train()  # Using train set as per your old script

    print(f"🚀 Starting generation with model: {model_display_name}")
    print(f"💾 Output will be saved to: {output_file}")

    # Load existing data if resuming
    existing_data = {}
    if output_file.exists():
        with open(output_file, "r") as f:
            existing_data = json.load(f)
        print(
            f"📂 Found {len(existing_data.get('generated', {}))} existing outputs, will skip those."
        )

    # Initialize output structure
    output_data = {
        "metadata": {
            "model_name": model_name,
            "model_id": model_id,
            "model_display_name": model_display_name,
            "run_timestamp": datetime.now().isoformat(),
            "dataset": "OpenPI-v1-train",
            "prompt_version": PROMPT_VERSION,
            "filter_criteria": {"included_topics": topics_to_process, "concrete_goals_only": True},
        },
        "generated": existing_data.get("generated", {}),
        "statistics": {"processed_count": 0, "error_count": 0, "skipped_count": 0},
    }

    processed_count = 0
    error_count = 0
    skipped_count = len(output_data["generated"])

    for doc_id, doc in dataset.documents.items():
        if doc.topic_id not in topics_to_process or not doc.is_concrete:
            continue

        for step_id, step in doc.steps.items():
            # Use original OpenPI ID format: goal||step
            original_id = f"{doc.goal}||{step_id}"

            # Implement resumability
            if original_id in output_data["generated"]:
                print(f"Skipping {original_id}, already processed.")
                skipped_count += 1
                continue

            print(f"Processing {original_id}...")
            
            # Wrap prompt generation in try-catch to handle template errors
            try:
                prompt = generate_prompt(step)
            except Exception as e:
                print(f"🚨 Prompt generation error for {original_id}: {e}")
                output_data["generated"][original_id] = {
                    "doc_num": doc_id,
                    "step_num": step_id,
                    "gold_sentence": step.text,
                    "generations": [],
                    "timestamp": datetime.now().isoformat(),
                    "raw_output": "Error during prompt generation",
                    "error": f"Prompt generation failed: {str(e)}",
                }
                error_count += 1
                
                # Save immediately after prompt error
                output_data["statistics"] = {
                    "processed_count": processed_count,
                    "error_count": error_count,
                    "skipped_count": skipped_count,
                    "total_examples": len(output_data["generated"]),
                }
                with open(output_file, "w") as f:
                    json.dump(output_data, f, indent=2)
                print(f"💾 Prompt error saved: {processed_count} success, {error_count} errors")
                continue
            
            raw_output = provider.generate(prompt)
            clean_output = extract_json_from_string(raw_output)

            # Parse and save to output data
            try:
                parsed_predictions = validate_predictions(clean_output)
                if parsed_predictions:
                    output_data["generated"][original_id] = {
                        "doc_num": doc_id,
                        "step_num": step_id,
                        "gold_sentence": step.text,
                        "generations": parsed_predictions,
                        "timestamp": datetime.now().isoformat(),
                        "raw_output": raw_output.strip(),
                    }
                    processed_count += 1
                    print(f"✅ Successfully processed {original_id}")
                else:
                    print(f"❌ Failed to parse JSON for {original_id}.")
                    print(f"📝 Raw output preview (first 500 chars):")
                    print("-" * 50)
                    print(repr(raw_output[:500]))
                    print("-" * 50)
                    print(f"📝 Cleaned output preview (first 500 chars):")
                    print("-" * 50)
                    print(repr(clean_output[:500]))
                    print("-" * 50)
                    
                    output_data["generated"][original_id] = {
                        "doc_num": doc_id,
                        "step_num": step_id,
                        "gold_sentence": step.text,
                        "generations": [],
                        "timestamp": datetime.now().isoformat(),
                        "raw_output": raw_output.strip(),
                        "cleaned_output": clean_output,
                        "error": "JSON parsing failed",
                    }
                    error_count += 1
                
                # SAVE IMMEDIATELY after each generation (both success and failure)
                print(f"💾 Saving progress after {original_id}...")
                output_data["statistics"] = {
                    "processed_count": processed_count,
                    "error_count": error_count,
                    "skipped_count": skipped_count,
                    "total_examples": len(output_data["generated"]),
                }
                with open(output_file, "w") as f:
                    json.dump(output_data, f, indent=2)
                print(f"💾 Progress saved: {processed_count} success, {error_count} errors, {len(output_data['generated'])} total")
            except Exception as e:
                print(f"🚨 Unexpected error for {original_id}: {e}")
                output_data["generated"][original_id] = {
                    "doc_num": doc_id,
                    "step_num": step_id,
                    "gold_sentence": step.text,
                    "generations": [],
                    "timestamp": datetime.now().isoformat(),
                    "raw_output": raw_output.strip() if 'raw_output' in locals() else "Error before generation",
                    "error": str(e),
                }
                error_count += 1
                
                # SAVE IMMEDIATELY after errors too
                print(f"💾 Saving progress after error in {original_id}...")
                output_data["statistics"] = {
                    "processed_count": processed_count,
                    "error_count": error_count,
                    "skipped_count": skipped_count,
                    "total_examples": len(output_data["generated"]),
                }
                with open(output_file, "w") as f:
                    json.dump(output_data, f, indent=2)
                print(f"💾 Error saved: {processed_count} success, {error_count} errors, {len(output_data['generated'])} total")

    # Final save
    output_data["statistics"] = {
        "processed_count": processed_count,
        "error_count": error_count,
        "skipped_count": skipped_count,
        "total_examples": len(output_data["generated"]),
    }
    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nGeneration complete!")
    print(f"Successfully processed: {processed_count} examples")
    print(f"Errors encountered: {error_count} examples")
    print(f"Previously processed: {skipped_count} examples")
    print(f"Total examples: {len(output_data['generated'])}")