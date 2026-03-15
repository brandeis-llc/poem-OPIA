"""
Unified command-line interface for all trigger detection prediction models.

This script provides a single entry point for evaluating different prediction
pipelines, such as PMI, VNP, and BERT-like models.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path to allow direct execution
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from trigger_detection.configs.paths import get_evaluation_output_path, get_td_pipeline_output_basename
from trigger_detection.prediction import (
    EvaluationResult,
    PredictionModel,
    PredictionExample
)
from trigger_detection.prediction.data_readers import load_silver_data, align_predictions
from trigger_detection.prediction.metrics import evaluate_all_metrics
from trigger_detection.prediction.predictor import (
    discover_pipelines,
    load_pipeline_class,
    generate_predictions
)
from utils.data_loaders import OpenPIDatasetV1
from utils.models import Document


class Evaluator:
    """Main evaluator for trigger detection models."""

    @staticmethod
    def evaluate_model(
            model: PredictionModel,
            silver_data_path: Path,
            documents: "Dict[int, Document]",
            max_examples: int = None
    ) -> EvaluationResult:
        """Evaluate a model against silver standard data."""
        silver_data = load_silver_data(silver_data_path)
        if max_examples:
            silver_data = silver_data[:max_examples]

        print(f"Generating predictions with {model.name} for {len(silver_data)} examples...")

        # Use shared prediction function from predictor.py
        predicted_spans_list = generate_predictions(model, silver_data, use_batch=True)

        predictions = []
        for silver_example, pred_spans in zip(silver_data, predicted_spans_list):
            predictions.append(PredictionExample(
                doc_id=silver_example.doc_id,
                step_id=silver_example.step_id,
                sentence=silver_example.sentence,
                spans=pred_spans
            ))

        aligned_data = align_predictions(silver_data, predictions)
        metrics = evaluate_all_metrics(aligned_data, documents)

        result = EvaluationResult(model.name)
        result.metrics = metrics

        for silver, pred in aligned_data:
            # Per-example scoring logic
            is_match = False
            gold_span_tuple = (silver.span.start, silver.span.end)
            pred_span_tuples = [(s.start, s.end) for s in (pred.spans or [])]
            if gold_span_tuple in pred_span_tuples:
                is_match = True

            tp_count = 1 if is_match else 0
            fn_count = 1 - tp_count
            fp_count = len(pred_span_tuples) - tp_count

            # Topic lookup
            doc = documents.get(silver.doc_id)
            topic = doc.topic if doc else "unknown"
            topic_id = doc.topic_id if doc else Document.TOPIC_TO_ID["unknown"]

            result.add_example_result({
                "doc_id": silver.doc_id,
                "step_id": silver.step_id,
                "topic": topic,
                "topic_id": topic_id,
                "sentence": silver.sentence,
                "gold_span": gold_span_tuple,
                "pred_spans": pred_span_tuples,
                "gold_text": silver.span.text,
                "pred_texts": [s.text for s in (pred.spans or []) if s.text],
                "is_match": is_match,
                "tp_count": tp_count,
                "fp_count": fp_count,
                "fn_count": fn_count
            })

        return result


# --- Result Saving Utilities ---
def save_predictions_json(result: EvaluationResult, output_path: Path):
    """Save detailed predictions as a JSON file."""
    with open(output_path, 'w') as f:
        json.dump(result.per_example_results, f, indent=2)


def save_scoring_csv(result: EvaluationResult, output_path: Path):
    """Save per-example scoring results as a CSV file."""
    if not result.per_example_results:
        print("No results to save to CSV.")
        return

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=result.per_example_results[0].keys())
        writer.writeheader()
        writer.writerows(result.per_example_results)

        # Calculate and write summary row
        total_tp = sum(r.get('tp_count', 0) for r in result.per_example_results)
        total_fp = sum(r.get('fp_count', 0) for r in result.per_example_results)
        total_fn = sum(r.get('fn_count', 0) for r in result.per_example_results)

        summary_row = {
            "doc_id": "TOTAL",
            "tp_count": total_tp,
            "fp_count": total_fp,
            "fn_count": total_fn
        }
        writer.writerow(summary_row)


def save_report_markdown(result: EvaluationResult, output_path: Path, dataset_name: str):
    """Save a summary report as a Markdown file."""
    with open(output_path, 'w') as f:
        f.write(f"# {result.model_name} - Evaluation Report\n\n")
        f.write(f"**Dataset**: {dataset_name}\n")
        f.write(f"**Total Examples**: {len(result.per_example_results)}\n")
        f.write(f"**Timestamp**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Define the order of topics
        topic_order = ['all'] + sorted([k for k in result.metrics.keys() if k != 'all'])

        for topic in topic_order:
            if topic not in result.metrics:
                continue

            topic_metrics = result.metrics[topic]
            header = "Overall Performance Metrics" if topic == 'all' else f"Performance for Topic: {topic}"
            f.write(f"## {header}\n\n")

            for name, value in sorted(topic_metrics.items()):
                if isinstance(value, float):
                    f.write(f"- **{name.replace('_', ' ').title()}**: {value:.4f}\n")
                else:
                    f.write(f"- **{name.replace('_', ' ').title()}**: {value}\n")
            f.write("\n")


# --- Main Execution Logic ---

def run_evaluation(model: PredictionModel, args: argparse.Namespace):
    """
    Generic function to run evaluation on any given model.
    """
    silver_data_path = Path(args.silver_data)
    if not silver_data_path.exists():
        raise FileNotFoundError(f"Silver data file not found: {silver_data_path}")
    # Load dataset metadata for topic lookup
    print("Loading OpenPI V1 training split for metadata...")
    try:
        v1_loader = OpenPIDatasetV1()
        train_ds = v1_loader.read_train()
        all_documents = train_ds.documents
        print(f"Loaded metadata for {len(all_documents)} documents.")
    except FileNotFoundError as e:
        print(f"Warning: Could not load OpenPI V1 data for topic lookup: {e}")
        all_documents = {}
    evaluator = Evaluator()
    print(f"\n📊 Running evaluation on {model.name}...")
    result = evaluator.evaluate_model(
        model, silver_data_path, all_documents, args.max_examples
    )

    print("\n✅ Evaluation complete!")
    print("\n" + "=" * 60)
    print("📈 EVALUATION RESULTS SUMMARY")
    print("=" * 60)

    # Define the order of topics
    topic_order = ['all'] + sorted([k for k in result.metrics.keys() if k != 'all'])

    for topic in topic_order:
        if topic not in result.metrics:
            continue

        topic_metrics = result.metrics[topic]
        header = f"OVERALL METRICS" if topic == 'all' else f"METRICS FOR TOPIC: {topic.upper()}"
        print(f"\n--- {header} ---")

        for name, value in sorted(topic_metrics.items()):
            if isinstance(value, float):
                print(f"  {name.replace('_', ' ').title()}: {value:.4f}")
            else:
                print(f"  {name.replace('_', ' ').title()}: {value}")
    print("\n" + "=" * 60)

    if not args.no_save:
        output_dir = Path(args.output_dir) if args.output_dir else get_evaluation_output_path()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_name = silver_data_path.stem
        # dataset name is <generator_name>_<YYMMDD_hhmmss>.<topics>.<prompt_ver>
        # we need to use underscore around model_name and generator_name because they can have dots in them
        # <model_name>_<generator_name>_<generation_timestamp>.<topics>.<prompt_ver>.<num_examples>ex.<evaluation_timestamp>
        base_filename = get_td_pipeline_output_basename(model, dataset_name, len(result.per_example_results), timestamp)

        print(f"\n💾 Saving results to {output_dir} with base name '{base_filename}'...")

        save_predictions_json(result, output_dir / f"{base_filename}.predictions.json")
        save_scoring_csv(result, output_dir / f"{base_filename}.scoring.csv")
        save_report_markdown(result, output_dir / f"{base_filename}.report.md", dataset_name)

        print("  ✅ Predictions, scoring, and report saved.")


def understand_evaluation_output_filename(filename: str) -> "Dict[str, str]":
    """Parse evaluation output filename to extract model and dataset info."""
    # dataset name is <generator_name>_<YYMMDD>_<hhmmss>.<topics>.<prompt_ver>
    # NOTE THAT generator_name can have dot characters in it! (qwen-2.5)
    # ALSO NOTE THAT prediction pipeline name can also have dot characters in it!
    # base_filename = f"{model.name}_{dataset_name}.{len(result.per_example_results)}ex.{timestamp}"
    # then actually filename is base_filename.<doctype>.<ext>
    # so in the end we have 
    # <model_name>.<generator_name>_<generation_timestamp>.<topics>.<prompt_ver>.<num_examples>ex.<evaluation_timestamp>.<doctype>.<ext>
    parts = filename.split('.')
    if parts[-1] in ['md', 'json', 'csv']:
        # meaning we have the full filename with extension
        parts = parts[:-2]  # remove <doctype> and <ext>
    print('===', len(parts), parts)
    rest, topics, gen_prompt_ver, num_examples_ex, eval_timestamp = parts[:-4], parts[-4], parts[-3], parts[-2], parts[-1]
    print('---', rest)
    # now, ideally rest is <model_name>_<generator_name>_<generation_timestamp>
    pipeline, generation_id = '.'.join(rest).split('_', 1)
    num_evaluated_steps = int(num_examples_ex[:-2])  # remove 'ex'
    evaluation_id = f"{pipeline}_{eval_timestamp}"
    return {
        "generation_id": generation_id,
        "gen_prompt_ver": gen_prompt_ver,
        "topics": topics,
        "evaluation_id": evaluation_id,
        "num_evaluated_steps": num_evaluated_steps,
    }


def main():
    """Main entry point for the unified prediction model CLI."""
    parser = argparse.ArgumentParser(
        description="Unified CLI for trigger detection prediction models.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--pipeline',
        type=str,
        required=True,
        choices=discover_pipelines(),
        help="The prediction pipeline to evaluate."
    )
    parser.add_argument('--silver-data', type=str, required=True, help='Path to the silver standard JSONL data file.')
    parser.add_argument('--output-dir', type=str, help='Directory to save evaluation results.')
    parser.add_argument('--max-examples', type=int, help='Maximum number of examples to evaluate for a quick test.')
    parser.add_argument('--no-save', action='store_true', help='Do not save detailed results to files.')

    # --- Dynamically add model-specific arguments ---
    # This first parse is just to get the pipeline name
    temp_args, _ = parser.parse_known_args()

    try:
        # Use shared pipeline loading from predictor.py
        PredictorClass = load_pipeline_class(temp_args.pipeline, parser)
    except (ImportError, AttributeError) as e:
        parser.error(f"Could not load pipeline '{temp_args.pipeline}': {e}")

    # Now, parse the full list of arguments
    try:
        args = parser.parse_args()
        predictor = PredictorClass.from_args(args)
        run_evaluation(predictor, args)
        print(f"\n🏁 {args.pipeline.upper()} pipeline finished successfully!")

    except (FileNotFoundError, ValueError, RuntimeError, NotImplementedError) as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        import traceback
        print(f"❌ An unexpected error occurred: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
