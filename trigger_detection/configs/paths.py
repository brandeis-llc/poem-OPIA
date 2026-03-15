"""
Path configuration for trigger detection project.

External datasets (OpenPI, MAVEN) are not bundled with this repo.
Set environment variables to point to your local copies:
  OPENPI_DATASET_PATH  — path to openpi-dataset/
  MAVEN_DATASET_PATH   — path to MAVEN-Event-Detection/
"""

import os
from pathlib import Path

# Base project directory
PROJECT_ROOT = Path(__file__).parent.parent.parent
OUT_DIR = PROJECT_ROOT / "out"

# Bundled data
SILVER_STANDARD_PATH = PROJECT_ROOT / "data"
FINAL_SILVER_PATH = SILVER_STANDARD_PATH / "silver_standard.jsonl"

# External dataset paths (configurable via env vars)
RES_OPENPI_DATASET_PATH = Path(
    os.environ.get(
        "OPENPI_DATASET_PATH",
        str(PROJECT_ROOT / "external" / "openpi-dataset"),
    )
)
RES_MAVEN_DATASET_PATH = Path(
    os.environ.get(
        "MAVEN_DATASET_PATH",
        str(PROJECT_ROOT / "external" / "MAVEN-Event-Detection"),
    )
)

# Output paths for generation pipeline
GENERATED_OUTPUT_BASE = OUT_DIR / "trigger_detection" / "generated"

# Output paths for prediction pipelines
PREDICTION_OUTPUT_BASE = OUT_DIR / "trigger_detection" / "predictions"
EVALUATION_OUTPUT_BASE = OUT_DIR / "trigger_detection" / "evaluations"

# Pipeline aliases
PIPELINE_ALIASES = {
    "pmi": "PMI-based statistical approaches",
    "evita": "Event recognition in Text using linguistic Analysis",
    "trips": "TRIPS natural language understanding system",
    "verbnet": "VerbNet semantic role labeling parser",
    "bertlike": (
        "BERT-like transformer models (RoBERTa, BERT variants)"
    ),
    "llm": "Large Language Model few-shot approaches",
}


def get_generation_output_path(
    model_name: str, run_id: str,
) -> Path:
    """Get output path for a specific model and run."""
    output_dir = GENERATED_OUTPUT_BASE / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{run_id}.json"


def get_latest_generation_output(model_name: str) -> Path:
    """Get the most recent generation output for a model."""
    model_dir = GENERATED_OUTPUT_BASE / model_name
    if not model_dir.exists():
        raise FileNotFoundError(
            f"No outputs found for model {model_name}"
        )

    json_files = list(model_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found in {model_dir}"
        )

    return max(json_files, key=lambda x: x.name)


def float_to_percent_str(value: float) -> str:
    """Convert a float to a percent string without decimal point."""
    return str(int(value * 100))


def get_scored_output_path(
    model_name: str, run_id: str, filter_threshold: float,
) -> Path:
    """Get output path for scored results."""
    output_dir = GENERATED_OUTPUT_BASE / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold_str = float_to_percent_str(filter_threshold)
    return output_dir / f"{run_id}.{threshold_str}.scoring.csv"


def get_silver_data_path(
    model_name: str, run_id: str, filter_threshold: float,
) -> Path:
    """Get output path for final silver data."""
    SILVER_STANDARD_PATH.mkdir(parents=True, exist_ok=True)
    threshold_str = float_to_percent_str(filter_threshold)
    return (
        SILVER_STANDARD_PATH
        / f"{model_name}_{run_id}_{threshold_str}.jsonl"
    )


def get_evaluation_output_path() -> Path:
    """Get output directory for evaluation results."""
    EVALUATION_OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    return EVALUATION_OUTPUT_BASE


def get_prediction_output_path() -> Path:
    """Get output path for full dataset predictions."""
    PREDICTION_OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    return PREDICTION_OUTPUT_BASE


def get_td_pipeline_output_basename(
    model, dataset: str, num_results: int, timestamp,
):
    """Get base filename for trigger detection pipeline outputs."""
    return f"{model.name}_{dataset}.{num_results}ex.{timestamp}"
