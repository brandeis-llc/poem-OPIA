import argparse
from pathlib import Path
from datetime import datetime

from trigger_detection.generation.generate import run_generation, PROMPT_VERSION
from trigger_detection.generation.filter import filter_score_and_convert_to_spans
from utils.models import Document
from trigger_detection.configs.model_config import (
    RECOMMENDED_MODELS,
    DEFAULT_MODEL,
    get_model_config,
)
from trigger_detection.configs.paths import get_generation_output_path, get_latest_generation_output


def main():
    parser = argparse.ArgumentParser(
        description="Run the LLM-based trigger generation pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    # --- Generate Subcommand ---
    parser_generate = subparsers.add_parser("generate", help="Generate event triggers using an LLM.")
    parser_generate.add_argument(
        "--model",
        type=str,
        choices=list(RECOMMENDED_MODELS.keys()) + ["mock"],
        default=DEFAULT_MODEL,
        help=f"The model to use for generation (default: {DEFAULT_MODEL}).",
    )
    parser_generate.add_argument(
        "--topics",
        type=int,
        nargs="+",
        default=[4],
        help=f"List of topic IDs to process. Default: [4]. Available: "
             f"{', '.join([f'{name}={id}' for name, id in Document.TOPIC_TO_ID.items()])}",
    )
    parser_generate.add_argument(
        "--list-models",
        action="store_true",
        help="List all available models and exit.",
    )
    parser_generate.add_argument(
        "--force-gen",
        action="store_true",
        help="Force a new generation run, ignoring existing output files.",
    )

    # --- Filter Subcommand ---
    parser_filter = subparsers.add_parser("filter", help="Filter and score generated triggers.")
    parser_filter.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the generated JSON file to filter. The path should end with <MODEL_NAME>/<RUN_ID>.json",
    )
    parser_filter.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="The minimum score for a prediction to be included in the silver dataset.",
    )

    args = parser.parse_args()

    if args.command == "generate":
        if args.list_models:
            print("🔍 Available models:")
            for model_name, config in RECOMMENDED_MODELS.items():
                print(f"  {model_name}: {config['description']} ({config['memory_gb']}GB)")
            return

        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.t{''.join(map(str, args.topics))}.p{PROMPT_VERSION}"

        print(f"🎯 Model: {args.model}")
        if args.model != "mock":
            config = get_model_config(args.model)
            print(f"📋 Model ID: {config['model_id']}")
            print(f"💾 Estimated VRAM: {config['metadata']['memory_gb']}GB")
            print(f"⚡ Speed: {config['metadata']['inference_speed']}")
            print(f"📄 JSON compliance: {config['metadata']['json_compliance']}")

        if args.force_gen:
            output_file = get_generation_output_path(args.model, run_id)
            print(f"🆕 Forcing new generation file: {output_file}")
        else:
            try:
                existing_file = get_latest_generation_output(args.model)
                print(f"📂 Found existing generation file: {existing_file}")
                print(f"🔄 Resuming generation from previous run...")
                output_file = existing_file
            except FileNotFoundError:
                output_file = get_generation_output_path(args.model, run_id)
                print(f"🆕 Creating new generation file: {output_file}")

        print(f"💾 Output: {output_file}")
        print()

        run_generation(args.model, output_file, topics_to_process=args.topics)
        print(f"✅ Generation complete! Output saved to {output_file}")

    elif args.command == "filter":
        input_file = args.input
        run_id = str(input_file.stem)
        model = input_file.parent.name if input_file else "unknown"

        if not input_file.exists():
            parser.error(f"Input file {input_file} does not exist")

        print(f"🔍 Processing predictions from {input_file}...")
        print(f"🎯 Model: {model}")
        print(f"📊 Threshold: {args.threshold}")
        print()

        full_scores_path, silver_path, score_summary_path = filter_score_and_convert_to_spans(
            input_file, model, run_id, args.threshold
        )
        print(f"✅ Processing complete!")
        print(f"📊 Detailed scores: {full_scores_path}")
        print(f"📈 Score summary: {score_summary_path}")
        print(f"🥈 Silver data: {silver_path}")

    return 0


if __name__ == "__main__":
    main()
