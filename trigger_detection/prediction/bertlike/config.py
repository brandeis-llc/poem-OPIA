"""
Configuration management for BERT-like models.

This module defines configuration classes and default hyperparameters
for training and inference with BERT-like models.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
from pathlib import Path
import json


@dataclass
class TrainingConfig:
    """Configuration for training BERT-like models."""

    # Model configuration
    model_name: str = "roberta-base"
    num_labels: int = 3  # O, B-TRIGGER, I-TRIGGER
    max_length: int = 512

    # Training hyperparameters
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1

    # Training settings
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 100
    save_total_limit: int = 3
    evaluation_strategy: str = "steps"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1"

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
            "num_labels": self.num_labels,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "warmup_ratio": self.warmup_ratio,
            "weight_decay": self.weight_decay,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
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
    """Configuration for inference with BERT-like models."""

    # Model settings
    model_path: Optional[Path] = None
    model_name: str = "roberta-base"
    max_length: int = 512

    # Inference settings
    batch_size: int = 32
    use_cuda: bool = True
    confidence_threshold: float = 0.5

    # Output settings
    return_confidence: bool = True
    return_all_predictions: bool = False  # If False, only return top prediction per span

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "model_path": str(self.model_path) if self.model_path else None,
            "model_name": self.model_name,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "use_cuda": self.use_cuda,
            "confidence_threshold": self.confidence_threshold,
            "return_confidence": self.return_confidence,
            "return_all_predictions": self.return_all_predictions
        }


# Default configurations for different model variants
MODEL_CONFIGS = {
    "roberta-base": TrainingConfig(
        model_name="roberta-base",
        batch_size=16,
        learning_rate=2e-5,
        num_epochs=3
    ),
    "roberta-large": TrainingConfig(
        model_name="roberta-large",
        batch_size=8,  # Smaller batch size for larger model
        learning_rate=1e-5,  # Lower learning rate for larger model
        num_epochs=2,
        gradient_accumulation_steps=2
    ),
    "bert-base-uncased": TrainingConfig(
        model_name="bert-base-uncased",
        batch_size=16,
        learning_rate=2e-5,
        num_epochs=3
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
    return MODEL_CONFIGS.get(model_name, TrainingConfig(model_name=model_name))


# Label mappings for BIO tagging
LABEL_MAPPINGS = {
    "label2id": {
        "O": 0,
        "B-TRIGGER": 1,
        "I-TRIGGER": 2
    },
    "id2label": {
        0: "O",
        1: "B-TRIGGER",
        2: "I-TRIGGER"
    }
}


# MAVEN dataset configuration
MAVEN_CONFIG = {
    "repository_url": "https://github.com/THU-KEG/MAVEN-dataset",
    "data_dir": "res/data/MAVEN-Event-Detection",  # Default data directory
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