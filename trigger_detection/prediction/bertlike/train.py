"""
Training pipeline for BERT-like models on event trigger detection.

This module implements the training logic for fine-tuning transformer models
on the MAVEN dataset for event trigger detection using BIO tagging.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)

from . import get_model_dir
from .config import TrainingConfig
from .data_processor import MAVENDataProcessor, create_tokenizer_alignment


class BIODataset(Dataset):
    """Dataset class for BIO-tagged examples."""

    def __init__(self, bio_examples: list, tokenizer, max_length: int = 512):
        """
        Initialize dataset.

        Args:
            bio_examples: List of BIOExample objects
            tokenizer: Transformer tokenizer
            max_length: Maximum sequence length
        """
        self.examples = bio_examples
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Label mapping
        self.label2id = {"O": 0, "B-TRIGGER": 1, "I-TRIGGER": 2}
        self.id2label = {v: k for k, v in self.label2id.items()}

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        """Get a single example with proper tokenization and label alignment."""
        example = self.examples[idx]

        # Use create_tokenizer_alignment to properly align BIO labels with subwords
        aligned = create_tokenizer_alignment(
            sentence=example.sentence,
            bio_labels=example.labels,
            token_spans=example.token_spans,
            tokenizer=self.tokenizer
        )

        return {
            "input_ids": aligned["input_ids"],
            "attention_mask": aligned["attention_mask"],
            "labels": torch.tensor(aligned["labels"], dtype=torch.long)
        }


def compute_metrics(eval_pred):
    """
    Compute evaluation metrics for validation during training.

    Args:
        eval_pred: Tuple of (predictions, labels) from trainer

    Returns:
        Dictionary with precision, recall, f1 scores
    """
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)

    # Remove padding and special tokens (label = -100)
    true_predictions = []
    true_labels = []

    for prediction, label in zip(predictions, labels):
        for pred, lab in zip(prediction, label):
            if lab != -100:  # Skip special tokens and padding
                true_predictions.append(pred)
                true_labels.append(lab)

    # Calculate metrics using sklearn
    # For token-level BIO evaluation
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        true_predictions,
        average="weighted",  # Weighted by support
        zero_division=0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def train_model(
    model_name: str = "roberta-base",
    config_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    max_train_samples: Optional[int] = None
) -> Path:
    """
    Train a BERT-like model on MAVEN dataset.

    Args:
        model_name: Name of base model to fine-tune
        config_path: Path to training configuration file
        output_dir: Directory to save trained model
        max_train_samples: Limit training samples (for testing)

    Returns:
        Path to saved model
    """
    print(f"🚀 Starting training of {model_name} on MAVEN dataset")

    # Step 1: Load configuration
    if config_path and config_path.exists():
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        config = TrainingConfig(**config_dict)
    else:
        config = TrainingConfig(model_name=model_name)

    print(f"📋 Training configuration:")
    print(f"   Model: {config.model_name}")
    print(f"   Batch size: {config.batch_size}")
    print(f"   Learning rate: {config.learning_rate}")
    print(f"   Epochs: {config.num_epochs}")

    # Step 2: Set output directory
    if output_dir is None:
        output_dir = get_model_dir(model_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 3: Load MAVEN data
    print("📊 Loading MAVEN dataset...")
    from ...configs.paths import RES_MAVEN_DATASET_PATH
    maven_data_dir = RES_MAVEN_DATASET_PATH
    data_processor = MAVENDataProcessor(maven_data_dir)

    # Load and convert to BIO format
    train_maven = data_processor.load_maven_data("train")
    valid_maven = data_processor.load_maven_data("valid")

    if not train_maven:
        raise ValueError(f"No training data found in {maven_data_dir}")

    # Limit samples for testing if specified
    if max_train_samples:
        train_maven = train_maven[:max_train_samples]
        valid_maven = valid_maven[:min(max_train_samples // 5, len(valid_maven))]
        print(f"⚠️  Limited to {len(train_maven)} training samples for testing")

    print(f"   Train examples: {len(train_maven)}")
    print(f"   Valid examples: {len(valid_maven)}")

    # Convert to BIO format
    train_bio = data_processor.convert_to_bio_format(train_maven)
    valid_bio = data_processor.convert_to_bio_format(valid_maven)

    # Step 4: Initialize tokenizer and model
    print(f"🤖 Initializing {model_name} model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=3,  # O, B-TRIGGER, I-TRIGGER
        id2label={0: "O", 1: "B-TRIGGER", 2: "I-TRIGGER"},
        label2id={"O": 0, "B-TRIGGER": 1, "I-TRIGGER": 2}
    )

    # Step 5: Create datasets
    print("📦 Creating datasets...")
    train_dataset = BIODataset(train_bio, tokenizer, max_length=config.max_length)
    valid_dataset = BIODataset(valid_bio, tokenizer, max_length=config.max_length)

    # Step 6: Configure training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        eval_strategy=config.evaluation_strategy,  # Changed from evaluation_strategy
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=3,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        logging_dir=str(output_dir / "logs"),
        logging_steps=100,
        report_to=[],  # Disable tensorboard for now
        fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
    )

    # Step 7: Create data collator
    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True
    )

    # Step 8: Initialize Trainer
    print("🏋️  Initializing Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    # Step 9: Train!
    print("🚂 Starting training...")
    print(f"   Total training steps: ~{len(train_dataset) // config.batch_size * config.num_epochs}")
    print(f"   Device: {training_args.device}")

    train_result = trainer.train()

    # Step 10: Save final model
    print("💾 Saving model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    # Evaluate on validation set
    print("📊 Running final evaluation...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)

    print(f"\\n✅ Training completed!")
    print(f"   Final validation F1: {eval_metrics.get('eval_f1', 0):.4f}")
    print(f"   Model saved to: {output_dir}")

    return output_dir


class ModelTrainer:
    """Enhanced trainer class for BERT-like models (Phase 2 - not yet implemented)."""

    def __init__(self, config: TrainingConfig):
        """Initialize trainer with configuration."""
        self.config = config

    def prepare_datasets(self, train_path: Path, valid_path: Path, tokenizer):
        """Prepare training and validation datasets."""
        raise NotImplementedError("Phase 2: Dataset preparation not yet implemented")

    def train(self, model, train_dataset, eval_dataset, tokenizer):
        """Run the training loop."""
        raise NotImplementedError("Phase 2: Training loop not yet implemented")

    def evaluate(self, model, eval_dataset):
        """Evaluate model performance."""
        raise NotImplementedError("Phase 2: Model evaluation not yet implemented")


if __name__ == "__main__":
    # Add project root to path to allow direct execution
    project_root = Path(__file__).resolve().parent.parent.parent
    import sys 
    import argparse
    sys.path.insert(0, str(project_root))

    parser = argparse.ArgumentParser(
        description="Train a BERT-like model for event trigger detection on the MAVEN dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--model-name', type=str, default='roberta-base', choices=['roberta-base', 'roberta-large', 'bert-base-uncased'], help='Base model to fine-tune.')
    parser.add_argument('--output-dir', type=str, help='Directory to save the trained model. Defaults to bertlike/models/<model_name>-maven-ft.')
    parser.add_argument('--config', type=str, help='Path to a custom training configuration file.')
    parser.add_argument('--max-samples', type=int, help='Limit training samples for a quick test run.')

    args = parser.parse_args()

    try:
        train_model(
            model_name=args.model_name,
            config_path=Path(args.config) if args.config else None,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            max_train_samples=args.max_samples
        )
    except (ValueError, FileNotFoundError) as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)