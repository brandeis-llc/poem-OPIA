"""
Configuration management for T5-based models.

This module defines configuration classes and default hyperparameters
for training and inference with T5/FLAN-T5 models.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
from pathlib import Path
import json


@dataclass
class TrainingConfig:
    """Configuration for training T5-based models."""

    # Model configuration
    model_name: str = "google/flan-t5-base"
    max_input_length: int = 512
    max_target_length: int = 512

    # Training hyperparameters
    batch_size: int = 8  # Smaller for seq2seq models
    learning_rate: float = 5e-5  # Higher for T5
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 2

    # Generation parameters
    generation_max_length: int = 512
    generation_num_beams: int = 1  # Greedy by default
    predict_with_generate: bool = True

    # Training settings
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 100
    save_total_limit: int = 3
    evaluation_strategy: str = "steps"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "exact_match"

    # Data configuration
    train_split_ratio: float = 0.8
    valid_split_ratio: float = 0.1
    test_split_ratio: float = 0.1
    random_seed: int = 42

    # Hardware configuration
    use_cuda: bool = True
    fp16: bool = True  # Mixed precision training
    dataloader_num_workers: int = 4

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "model_name": self.model_name,
            "max_input_length": self.max_input_length,
            "max_target_length": self.max_target_length,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "warmup_ratio": self.warmup_ratio,
            "weight_decay": self.weight_decay,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "generation_max_length": self.generation_max_length,
            "generation_num_beams": self.generation_num_beams,
            "predict_with_generate": self.predict_with_generate,
            "save_steps": self.save_steps,
            "eval_steps": self.eval_steps,
            "logging_steps": self.logging_steps,
            "save_total_limit": self.save_total_limit,
            "evaluation_strategy": self.evaluation_strategy,
            "load_best_model_at_end": self.load_best_model_at_end,
            "metric_for_best_model": self.metric_for_best_model,
            "train_split_ratio": self.train_split_ratio,
            "valid_split_ratio": self.valid_split_ratio,
            "test_split_ratio": self.test_split_ratio,
            "random_seed": self.random_seed,
            "use_cuda": self.use_cuda,
            "fp16": self.fp16,
            "dataloader_num_workers": self.dataloader_num_workers
        }

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        """Create configuration from dictionary."""
        return cls(**config_dict)

    @classmethod
    def from_file(cls, config_path: Path) -> 'TrainingConfig':
        """Load configuration from JSON file."""
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    def save_to_file(self, config_path: Path):
        """Save configuration to JSON file."""
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


@dataclass
class InferenceConfig:
    """Configuration for inference with T5-based models."""

    # Model settings
    model_path: Optional[Path] = None
    model_name: str = "google/flan-t5-base"
    max_input_length: int = 512
    max_output_length: int = 512

    # Generation settings
    batch_size: int = 16
    use_cuda: bool = True
    num_beams: int = 1
    temperature: float = 1.0
    top_p: float = 1.0

    # Output settings
    return_confidence: bool = False  # T5 doesn't provide span confidence
    parse_errors: str = "skip"  # Options: skip, keep, raise

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "model_path": str(self.model_path) if self.model_path else None,
            "model_name": self.model_name,
            "max_input_length": self.max_input_length,
            "max_output_length": self.max_output_length,
            "batch_size": self.batch_size,
            "use_cuda": self.use_cuda,
            "num_beams": self.num_beams,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "return_confidence": self.return_confidence,
            "parse_errors": self.parse_errors
        }


# Default configurations for different T5 model variants
MODEL_CONFIGS = {
    "google/flan-t5-small": TrainingConfig(
        model_name="google/flan-t5-small",
        batch_size=16,
        learning_rate=5e-5,
        num_epochs=3,
        gradient_accumulation_steps=1
    ),
    "google/flan-t5-base": TrainingConfig(
        model_name="google/flan-t5-base",
        batch_size=8,
        learning_rate=5e-5,
        num_epochs=3,
        gradient_accumulation_steps=2
    ),
    "google/flan-t5-large": TrainingConfig(
        model_name="google/flan-t5-large",
        batch_size=4,
        learning_rate=3e-5,
        num_epochs=2,
        gradient_accumulation_steps=4
    ),
    "t5-small": TrainingConfig(
        model_name="t5-small",
        batch_size=16,
        learning_rate=5e-5,
        num_epochs=4,  # May need more epochs than FLAN-T5
        gradient_accumulation_steps=1
    ),
    "t5-base": TrainingConfig(
        model_name="t5-base",
        batch_size=8,
        learning_rate=5e-5,
        num_epochs=4,
        gradient_accumulation_steps=2
    )
}


def get_default_config(model_name: str) -> TrainingConfig:
    """
    Get default configuration for a specific model.

    Args:
        model_name: Name of the model

    Returns:
        TrainingConfig object with appropriate defaults
    """
    return MODEL_CONFIGS.get(
        model_name,
        TrainingConfig(model_name=model_name)
    )


# Special tokens for trigger markup
SPECIAL_TOKENS = {
    "trigger_start": "<trigger>",
    "trigger_end": "</trigger>",
    "additional_special_tokens": ["<trigger>", "</trigger>"]
}


# MAVEN dataset configuration (same as bertlike)
MAVEN_CONFIG = {
    "repository_url": "https://github.com/THU-KEG/MAVEN-dataset",
    "data_dir": "res/data/MAVEN-Event-Detection",
    "dataset_files": {
        "train": "train.jsonl",
        "valid": "valid.jsonl",
        "test": "test.jsonl"
    },
    "num_event_types": 168,
    "total_documents": 4480,
    "total_event_mentions": 118732,
    "splits": {
        "train": {"documents": 2913, "event_mentions": 73939},
        "valid": {"documents": 710, "event_mentions": 17780},
        "test": {"documents": 857, "event_mentions": 20557}
    }
}
