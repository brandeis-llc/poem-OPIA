"""
Prediction utilities and CLI for generating OIPA (OpenPI Augmented).

This module provides:
1. Shared prediction utilities (used by evaluator.py)
2. CLI for running any pipeline on full OPI dataset

Shared functions for import by evaluator.py:
- discover_pipelines()
- load_pipeline_class()
- generate_predictions()
"""

import argparse
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Type

from trigger_detection.configs.paths import get_prediction_output_path, get_td_pipeline_output_basename
from trigger_detection.prediction import PredictionModel
from utils.data_loaders import OpenPIDatasetV1
from utils.models import Document


# ==================== Shared Utilities (for evaluator.py) ====================

def discover_pipelines() -> List[str]:
    """Dynamically find all available pipeline subpackages."""
    prediction_dir = Path(__file__).parent
    return sorted([
        path.name for path in prediction_dir.iterdir()
        if path.is_dir() and not path.name.startswith('_')
    ])


def load_pipeline_class(
    pipeline_name: str,
    parser: argparse.ArgumentParser
) -> 'Type[PredictionModel]':
    """
    Load pipeline class and inject arguments (for evaluator.py).

    Args:
        pipeline_name: Name of pipeline module
        parser: ArgumentParser to inject args into

    Returns:
        PredictorClass with prep_argparser and from_args methods
    """
    module = importlib.import_module(
        f".{pipeline_name}",
        package="trigger_detection.prediction"
    )
    PredictorClass = getattr(module, "Predictor")
    PredictorClass.prep_argparser(parser)
    return PredictorClass


def generate_predictions(
    model: PredictionModel,
    examples: List,
    use_batch: bool = True
) -> List:
    """
    Generate predictions using batch or individual mode (for evaluator.py).

    This follows evaluator.py's pattern (source of truth) for compatibility.

    Args:
        model: Prediction model instance
        examples: List of examples with 'sentence' attribute/key
        use_batch: Whether to use batch prediction if available

    Returns:
        List of predicted spans (one per example)
    """
    # Extract sentences
    if hasattr(examples[0], 'sentence'):
        # SilverExample objects
        sentences = [ex.sentence for ex in examples]
    else:
        # Dict format
        sentences = [ex['sentence'] for ex in examples]

    # Check for batch prediction capability
    has_batch = (use_batch and
                 hasattr(model, 'predict_batch') and
                 callable(getattr(model, 'predict_batch')))

    if has_batch:
        print("Using batch prediction for improved performance...")
        predicted_spans_list = model.predict_batch(sentences)
    else:
        print("Using individual predictions...")
        predicted_spans_list = [model.predict(s) for s in sentences]

    return predicted_spans_list


# --- Output Functions ---

def _save_predictions(
    predictions: List[Dict],
    model: PredictionModel,
    args: argparse.Namespace,
    dataset_info: Dict
):
    """
    Save predictions to JSONL file in OIPA format.

    Args:
        predictions: List of prediction dicts
        model: Prediction model (for name)
        args: Parsed arguments
        dataset_info: Dict with version, split, num_examples
    """
    # Build filters for filename
    filters = []
    if args.topics:
        topic_ids = sorted([Document.TOPIC_TO_ID.get(t, 0) for t in args.topics])
        filters.append(f"t{''.join(map(str, topic_ids))}")
    if args.concrete_only:
        filters.append("concrete")
    if args.max_examples and args.max_examples < dataset_info['num_examples']:
        filters.append(f"{args.max_examples}ex")

    # Use unified path function from paths.py
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = get_prediction_output_path()
    dataset_name = f"{dataset_info['version']}{dataset_info['split']}"
    base_filename = get_td_pipeline_output_basename(model, dataset_name, len(predictions), timestamp)
    output_path = output_dir / f"{base_filename}.jsonl"

    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            for pred in predictions:
                # Format spans as dicts
                formatted_spans = [
                    {
                        'start': s.start,
                        'end': s.end,
                        'text': s.text,
                        'confidence': s.confidence if s.confidence is not None else 0.5
                    }
                    for s in (pred['spans'] or [])
                ]

                # Create OIPA format record
                record = {
                    'doc_id': pred['doc_id'],
                    'step_id': pred['step_id'],
                    'topic': pred['topic'],
                    'topic_id': pred['topic_id'],
                    'sentence': pred['sentence'],
                    'spans': formatted_spans,
                    'model': model.name,
                    'timestamp': datetime.now().isoformat(),
                    'dataset_version': dataset_info['version'],
                    'dataset_split': dataset_info['split']
                }

                f.write(json.dumps(record) + '\n')

        print(f"\n💾 Predictions saved to: {output_path}")

        # Print summary statistics
        total_spans = sum(len(p['spans']) for p in predictions)
        avg_spans = total_spans / len(predictions) if predictions else 0

        print(f"   ✅ Total: {len(predictions)} predictions")
        print(f"   📊 Total spans: {total_spans} "
              f"(avg: {avg_spans:.2f} per step)")

    except IOError as e:
        raise RuntimeError(
            f"Failed to save predictions to {output_path}: {e}"
        )


def print_prediction_summary(
    predictions: List[Dict],
    model_name: str
):
    """
    Print summary statistics after prediction.

    Args:
        predictions: List of prediction dicts
        model_name: Name of model
    """
    print("\n" + "=" * 60)
    print(f"📊 PREDICTION SUMMARY - {model_name}")
    print("=" * 60)

    # Overall stats
    total = len(predictions)

    # Span statistics
    total_spans = sum(len(p['spans']) for p in predictions)
    predictions_with_spans = sum(1 for p in predictions if len(p['spans']) > 0)

    # Topic breakdown
    topic_stats = {}
    for pred in predictions:
        topic = pred['topic']
        if topic not in topic_stats:
            topic_stats[topic] = {'count': 0, 'spans': 0}
        topic_stats[topic]['count'] += 1
        topic_stats[topic]['spans'] += len(pred['spans'])

    print(f"Total examples: {total}")
    print(f"Total spans: {total_spans}")
    print(f"Avg spans/example: {total_spans/total:.2f}")
    print(f"Examples with spans: {predictions_with_spans} "
          f"({predictions_with_spans/total*100:.1f}%)")

    if topic_stats:
        print(f"\n--- By Topic ---")
        for topic in sorted(topic_stats.keys()):
            stats = topic_stats[topic]
            avg = stats['spans'] / stats['count']
            print(f"  {topic}: {stats['count']} examples, "
                  f"{stats['spans']} spans (avg: {avg:.2f})")

    print("=" * 60)


# --- Main Execution ---

def run_prediction(
    model: PredictionModel,
    args: argparse.Namespace
):
    """
    Main prediction workflow.

    Args:
        model: Prediction model instance
        args: Parsed arguments
    """
    # 1. Load OpenPI dataset
    print(f"Loading OpenPI V1 {args.split} split...")
    loader = OpenPIDatasetV1()
    dataset = getattr(loader, f'read_{args.split}')()
    print(f"Loaded {len(dataset.documents)} documents")

    # 2. Filter by topic and concreteness
    print("Filtering documents...")
    filtered_docs = {}
    for doc_id, doc in dataset.documents.items():
        if args.topics and doc.topic not in args.topics:
            continue
        if args.concrete_only and not doc.is_concrete:
            continue
        filtered_docs[doc_id] = doc

    total_steps = sum(len(d.steps) for d in filtered_docs.values())
    print(f"Filtered to {len(filtered_docs)} documents "
          f"({total_steps} steps)")

    # 3. Extract examples
    examples = []
    for doc_id, doc in filtered_docs.items():
        for step_id, step in doc.steps.items():
            examples.append({
                'doc_id': doc_id,
                'step_id': step_id,
                'sentence': step.text,
                'topic': doc.topic,
                'topic_id': doc.topic_id
            })

    if args.max_examples and args.max_examples < len(examples):
        examples = examples[:args.max_examples]
        print(f"Limited to {args.max_examples} examples for testing")

    print(f"\n📝 Total examples to process: {len(examples)}")

    # 4. Generate predictions
    print(f"\n🚀 Starting prediction with {model.name}...\n")

    # Use shared prediction function (same as evaluator.py)
    predicted_spans_list = generate_predictions(model, examples, use_batch=True)

    # Package predictions in OIPA format
    predictions = []
    for example, pred_spans in zip(examples, predicted_spans_list):
        predictions.append({
            'doc_id': example['doc_id'],
            'step_id': example['step_id'],
            'topic': example['topic'],
            'topic_id': example['topic_id'],
            'sentence': example['sentence'],
            'spans': pred_spans
        })

    # 5. Save results
    if not args.no_save:
        dataset_info = {
            'version': 'v1',
            'split': args.split,
            'num_examples': len(examples)
        }
        _save_predictions(predictions, model, args, dataset_info)

    # 6. Print summary
    print_prediction_summary(predictions, model.name)

    print(f"\n✅ Prediction complete! "
          f"Generated {len(predictions)} predictions.")


def main():
    """Main entry point for the prediction CLI."""
    parser = argparse.ArgumentParser(
        description="Generate OIPA predictions using any trigger detection "
                    "pipeline. Generated predictions are saved in JSONL format."
                    "in `out/trigger_detection/predictions/` based on prediction "
                    "output dir naming convention.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    # Core arguments
    parser.add_argument(
        '--pipeline',
        type=str,
        required=True,
        choices=discover_pipelines(),
        help="The prediction pipeline to use."
    )
    parser.add_argument(
        '--split',
        type=str,
        default='train',
        choices=['train', 'dev', 'test'],
        help='Dataset split to process (default: train)'
    )

    # Filtering options
    parser.add_argument(
        '--topics',
        type=str,
        nargs='+',
        choices=list(Document.TOPIC_TO_ID.keys()),
        help='Filter by specific topics (default: all topics)'
    )
    parser.add_argument(
        '--max-examples',
        type=int,
        help='Limit number of steps to process (for testing)'
    )
    parser.add_argument(
        '--concrete-only',
        action='store_true',
        help='Only process concrete goals (uses 0.8 threshold)'
    )

    # Execution control
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save results to file (dry run)'
    )

    # Dynamically add pipeline-specific arguments
    temp_args, _ = parser.parse_known_args()

    try:
        module = importlib.import_module(
            f".{temp_args.pipeline}",
            package="trigger_detection.prediction"
        )
        PredictorClass = getattr(module, "Predictor")
        PredictorClass.prep_argparser(parser)
    except (ImportError, AttributeError) as e:
        parser.error(f"Could not load pipeline '{temp_args.pipeline}': {e}")

    # Parse full arguments
    try:
        args = parser.parse_args()
        predictor = PredictorClass.from_args(args)
        run_prediction(predictor, args)
        print(f"\n🏁 {args.pipeline.upper()} pipeline finished successfully!")

    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        import traceback
        print(f"❌ An unexpected error occurred: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
