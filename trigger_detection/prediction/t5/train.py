"""
Training pipeline for T5-based models on event trigger detection.

This module implements the training logic for fine-tuning T5/FLAN-T5 models
on the MAVEN dataset using a text-to-text generation approach.
"""

import gc
import json
import re
from functools import partial
from pathlib import Path
from typing import Optional, List, Dict

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    TrainerCallback
)

from trigger_detection.prediction.t5 import get_model_dir
from trigger_detection.prediction.t5.config import TrainingConfig, SPECIAL_TOKENS
from trigger_detection.prediction.t5.data_processor import MAVENDataProcessor, Seq2SeqExample


class T5Dataset(Dataset):
    """Dataset class for T5 text-to-text examples."""

    def __init__(
        self,
        seq2seq_examples: List[Seq2SeqExample],
        tokenizer,
        max_input_length: int = 512,
        max_target_length: int = 512
    ):
        """
        Initialize dataset.

        Args:
            seq2seq_examples: List of Seq2SeqExample objects
            tokenizer: T5 tokenizer
            max_input_length: Maximum input sequence length
            max_target_length: Maximum target sequence length
        """
        self.examples = seq2seq_examples
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        """Get a single tokenized example."""
        example = self.examples[idx]

        # Tokenize input (original sentence)
        model_inputs = self.tokenizer(
            example.input_text,
            max_length=self.max_input_length,
            padding=False,  # Padding handled by collator
            truncation=True,
            return_tensors=None  # Return lists, not tensors
        )

        # Tokenize target (marked-up sentence)
        labels = self.tokenizer(
            example.target_text,
            max_length=self.max_target_length,
            padding=False,
            truncation=True,
            return_tensors=None
        )

        # Add labels to model inputs
        model_inputs["labels"] = labels["input_ids"]

        return model_inputs


class ClearCacheCallback(TrainerCallback):
    """Callback to clear CUDA cache after evaluation to prevent memory leaks."""

    def on_evaluate(self, args, state, control, **kwargs):
        """Clear CUDA cache and force garbage collection after each evaluation round."""
        # Force Python garbage collection
        gc.collect()

        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    def on_step_end(self, args, state, control, **kwargs):
        """Periodic cleanup every 100 steps to prevent gradual accumulation."""
        if state.global_step % 100 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class TagAwareLossTrainer(Seq2SeqTrainer):
    """
    Custom Seq2SeqTrainer that adds auxiliary loss to penalize missing tags.

    This trainer modifies the standard seq2seq loss to heavily penalize
    the model when it fails to generate trigger tags in examples that
    should have them.
    """

    def __init__(self, *args, trigger_token_ids=None, tag_penalty_weight=5.0, **kwargs):
        """
        Initialize trainer with tag-aware loss.

        Args:
            trigger_token_ids: Tuple of (trigger_start_id, trigger_end_id)
            tag_penalty_weight: Weight for tag presence penalty (default: 5.0)
        """
        super().__init__(*args, **kwargs)
        self.trigger_start_id = trigger_token_ids[0] if trigger_token_ids else None
        self.trigger_end_id = trigger_token_ids[1] if trigger_token_ids else None
        self.tag_penalty_weight = tag_penalty_weight

        # Track statistics
        self.tag_penalty_count = 0
        self.total_steps = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute loss with additional tag presence penalty.

        Standard seq2seq loss + penalty for missing trigger tags.
        Uses logits-based approach for efficiency (no generation during training).

        Args:
            model: The model being trained
            inputs: Input batch dict
            return_outputs: Whether to return outputs along with loss
            num_items_in_batch: Number of items in batch (for newer transformers versions)
        """
        # Get labels
        labels = inputs.get("labels")

        # Forward pass with standard loss
        outputs = model(**inputs)
        loss_lm = outputs.loss

        # Add tag presence penalty if we have trigger token IDs
        tag_penalty = 0.0
        if self.trigger_start_id is not None and labels is not None:
            # Get logits from decoder output
            logits = outputs.logits  # Shape: [batch_size, seq_len, vocab_size]

            # Check each example in the batch
            batch_size = labels.shape[0]
            penalties = []

            for i in range(batch_size):
                example_labels = labels[i]

                # Check if target has trigger tags (ignore padding -100)
                valid_mask = example_labels != -100
                valid_labels = example_labels[valid_mask]
                has_trigger_in_target = (valid_labels == self.trigger_start_id).any().item()

                # Only penalize if target has triggers
                if has_trigger_in_target:
                    # Get predicted tokens (argmax of logits)
                    example_logits = logits[i]  # Shape: [seq_len, vocab_size]
                    predicted_ids = torch.argmax(example_logits, dim=-1)

                    # Check if prediction contains trigger start token
                    # Only check valid positions (where we have labels)
                    predicted_valid = predicted_ids[valid_mask]
                    has_trigger_in_pred = (predicted_valid == self.trigger_start_id).any().item()

                    # Apply penalty if tags are missing from predictions
                    if not has_trigger_in_pred:
                        penalties.append(self.tag_penalty_weight)
                        self.tag_penalty_count += 1
                    else:
                        penalties.append(0.0)

            # Average penalty across batch
            if penalties:
                tag_penalty = sum(penalties) / len(penalties)

        # Combined loss
        total_loss = loss_lm + tag_penalty

        # Track statistics
        self.total_steps += 1
        if self.total_steps % 100 == 0 and self.tag_penalty_count > 0:
            penalty_rate = self.tag_penalty_count / (self.total_steps * batch_size) * 100
            print(f"\n   📊 Tag penalty: {self.tag_penalty_count} examples penalized ({penalty_rate:.1f}% of training examples)")

        return (total_loss, outputs) if return_outputs else total_loss


def extract_triggers_from_markup(text: str) -> List[str]:
    """
    Extract trigger phrases from marked-up text.

    Args:
        text: Text with <trigger>...</trigger> markup

    Returns:
        List of trigger phrases (text between tags)
    """
    if not text:
        return []

    # Pattern to match <trigger>...</trigger> pairs
    # Use non-greedy matching to handle multiple triggers
    pattern = r'<trigger>\s*(.*?)\s*</trigger>'

    triggers = re.findall(pattern, text, re.IGNORECASE)

    # Handle malformed markup - check for unpaired tags
    open_count = text.count('<trigger>')
    close_count = text.count('</trigger>')

    if open_count != close_count:
        # Log warning about malformed markup
        import warnings
        warnings.warn(
            f"Malformed markup detected: {open_count} opening tags, "
            f"{close_count} closing tags. Text: {text[:100]}..."
        )

    return triggers


def compute_text_metrics(
    predictions: List[str],
    references: List[str]
) -> Dict[str, float]:
    """
    Compute text-level metrics comparing predictions to references.

    Args:
        predictions: List of predicted marked-up sentences
        references: List of reference (gold) marked-up sentences

    Returns:
        Dictionary with metrics: exact_match, trigger_count_accuracy,
        avg_trigger_f1, rouge_l
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"Predictions and references must have same length. "
            f"Got {len(predictions)} vs {len(references)}"
        )

    if len(predictions) == 0:
        return {
            "exact_match": 0.0,
            "trigger_count_acc": 0.0,
            "avg_trigger_f1": 0.0,
            "rouge_l": 0.0
        }

    exact_matches = 0
    trigger_count_matches = 0
    trigger_f1_scores = []

    for pred, ref in zip(predictions, references):
        # Exact match
        if pred.strip() == ref.strip():
            exact_matches += 1

        # Extract triggers
        pred_triggers = extract_triggers_from_markup(pred)
        ref_triggers = extract_triggers_from_markup(ref)

        # Trigger count accuracy
        if len(pred_triggers) == len(ref_triggers):
            trigger_count_matches += 1

        # Trigger phrase F1 (treat as sets)
        pred_set = set(pred_triggers)
        ref_set = set(ref_triggers)

        if len(pred_set) == 0 and len(ref_set) == 0:
            trigger_f1_scores.append(1.0)
        elif len(pred_set) == 0 or len(ref_set) == 0:
            trigger_f1_scores.append(0.0)
        else:
            intersection = len(pred_set & ref_set)
            precision = intersection / len(pred_set)
            recall = intersection / len(ref_set)

            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
                trigger_f1_scores.append(f1)
            else:
                trigger_f1_scores.append(0.0)

    # Compute ROUGE-L (simplified version using LCS)
    rouge_l_scores = []
    for pred, ref in zip(predictions, references):
        # Simple word-level LCS
        pred_words = pred.split()
        ref_words = ref.split()
        lcs_length = _lcs_length(pred_words, ref_words)

        if len(pred_words) == 0 and len(ref_words) == 0:
            rouge_l_scores.append(1.0)
        elif len(pred_words) == 0 or len(ref_words) == 0:
            rouge_l_scores.append(0.0)
        else:
            # ROUGE-L F-measure
            r_lcs = lcs_length / len(ref_words)
            p_lcs = lcs_length / len(pred_words)

            if r_lcs + p_lcs > 0:
                f_lcs = 2 * r_lcs * p_lcs / (r_lcs + p_lcs)
                rouge_l_scores.append(f_lcs)
            else:
                rouge_l_scores.append(0.0)

    return {
        "exact_match": exact_matches / len(predictions),
        "trigger_count_acc": trigger_count_matches / len(predictions),
        "avg_trigger_f1": sum(trigger_f1_scores) / len(trigger_f1_scores),
        "rouge_l": sum(rouge_l_scores) / len(rouge_l_scores)
    }


def _lcs_length(seq1: List[str], seq2: List[str]) -> int:
    """
    Compute length of longest common subsequence.

    Args:
        seq1: First sequence
        seq2: Second sequence

    Returns:
        Length of LCS
    """
    if not seq1 or not seq2:
        return 0

    m, n = len(seq1), len(seq2)
    # Use space-optimized DP (only keep current and previous row)
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, prev

    return prev[n]


def compute_metrics(eval_pred, tokenizer):
    """
    Compute evaluation metrics for validation during training.

    Uses simple text-level metrics that work within Seq2SeqTrainer
    constraints (no access to original input sentences).

    Args:
        eval_pred: Tuple of (predictions, labels) from trainer
        tokenizer: T5 tokenizer for decoding

    Returns:
        Dictionary with exact_match, trigger_count_acc, avg_trigger_f1,
        rouge_l
    """
    predictions, labels = eval_pred

    # Validate predictions - check for NaN, inf, or out-of-range values
    import numpy as np

    # Check for NaN or inf
    if np.any(np.isnan(predictions)) or np.any(np.isinf(predictions)):
        print("⚠️  Warning: NaN or inf detected in predictions, "
              "replacing with pad_token_id")
        predictions = np.nan_to_num(
            predictions,
            nan=tokenizer.pad_token_id,
            posinf=tokenizer.pad_token_id,
            neginf=tokenizer.pad_token_id
        )

    # Clip predictions to valid vocabulary range
    vocab_size = tokenizer.vocab_size
    predictions = np.clip(predictions, 0, vocab_size - 1).astype(np.int64)

    # Decode predictions (skip special tokens)
    # predictions are token IDs, potentially with -100 for padding
    decoded_preds = tokenizer.batch_decode(
        predictions,
        skip_special_tokens=False  # Keep <trigger> tags
    )

    # Replace -100 in labels (used for padding) with pad_token_id
    # so tokenizer can decode them
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    # Decode labels
    decoded_labels = tokenizer.batch_decode(
        labels,
        skip_special_tokens=False  # Keep <trigger> tags
    )

    # Remove any remaining special tokens (pad, eos, etc.) but keep triggers
    # Clean up the decoded text
    decoded_preds = [
        pred.replace(tokenizer.pad_token, '').replace(
            tokenizer.eos_token, ''
        ).strip()
        for pred in decoded_preds
    ]
    decoded_labels = [
        label.replace(tokenizer.pad_token, '').replace(
            tokenizer.eos_token, ''
        ).strip()
        for label in decoded_labels
    ]

    # Compute text-level metrics
    metrics = compute_text_metrics(decoded_preds, decoded_labels)

    # Explicitly clean up large string lists to prevent memory leaks
    del decoded_preds
    del decoded_labels
    del predictions
    del labels

    # Force garbage collection to immediately free memory
    gc.collect()

    # TODO: Future enhancement - implement span-level F1 using character
    # offsets. This would require access to original input sentences,
    # which needs custom Trainer or callbacks. Current text-level metrics
    # are sufficient for monitoring training progress.

    return metrics


def train_model(
    model_name: str = "google/flan-t5-base",
    config_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    max_train_samples: Optional[int] = None
) -> Path:
    """
    Train a T5 model on MAVEN dataset.

    Args:
        model_name: Name of base T5 model to fine-tune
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
    print(f"   Warmup ratio: {config.warmup_ratio}")
    print(f"   Epochs: {config.num_epochs}")

    # Debug: Check if config values are valid
    if config.learning_rate == 0:
        raise ValueError("Learning rate is 0! Check config file.")
    if config.batch_size == 0:
        raise ValueError("Batch size is 0! Check config file.")

    # Step 2: Set output directory
    if output_dir is None:
        output_dir = get_model_dir(model_name.split('/')[-1])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 3: Initialize tokenizer and add special tokens
    print(f"🤖 Initializing {model_name} tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Add special <trigger> tokens
    num_added = tokenizer.add_special_tokens({
        'additional_special_tokens': SPECIAL_TOKENS['additional_special_tokens']  # noqa: E501
    })
    print(f"   Added {num_added} special tokens: {SPECIAL_TOKENS['additional_special_tokens']}")  # noqa: E501

    # Get trigger token IDs for modified loss function
    trigger_start_id = tokenizer.convert_tokens_to_ids('<trigger>')
    trigger_end_id = tokenizer.convert_tokens_to_ids('</trigger>')
    print(f"   Trigger token IDs: <trigger>={trigger_start_id}, </trigger>={trigger_end_id}")

    # Step 4: Initialize model
    print(f"🤖 Initializing {model_name} model...")
    model = T5ForConditionalGeneration.from_pretrained(model_name)

    # Resize embeddings to accommodate new special tokens
    # IMPORTANT: Don't shrink! Keep original size if it's larger
    old_embedding_size = model.get_input_embeddings().weight.shape[0]
    new_size = max(len(tokenizer), old_embedding_size)

    if new_size != old_embedding_size:
        model.resize_token_embeddings(new_size)
        print(f"   Model embeddings resized from {old_embedding_size} to {new_size} tokens")

        # Initialize new token embeddings properly (average of existing embeddings)
        with torch.no_grad():
            # Get embedding weights
            input_embeddings = model.get_input_embeddings().weight
            output_embeddings = model.get_output_embeddings().weight

            # Compute mean of existing embeddings
            input_mean = input_embeddings[:old_embedding_size].mean(dim=0)
            output_mean = output_embeddings[:old_embedding_size].mean(dim=0)

            # Initialize new embeddings with the mean
            input_embeddings[old_embedding_size:] = input_mean
            output_embeddings[old_embedding_size:] = output_mean

        print(f"   ✅ Initialized {new_size - old_embedding_size} new token embeddings")
    else:
        print(f"   Model embeddings already large enough ({old_embedding_size} tokens), no resize needed")

    # Sanity check: Verify model weights are valid (not NaN)
    print("🔍 Checking model weights for NaN/inf...")
    has_nan = False
    has_inf = False
    for name, param in model.named_parameters():
        if torch.isnan(param).any():
            print(f"   ⚠️  WARNING: NaN detected in {name}")
            has_nan = True
        if torch.isinf(param).any():
            print(f"   ⚠️  WARNING: Inf detected in {name}")
            has_inf = True

    if has_nan or has_inf:
        raise ValueError("Model has NaN or Inf weights after initialization!")
    else:
        print(f"   ✅ Model weights are valid")

    # Step 5: Load MAVEN data
    print("📊 Loading MAVEN dataset...")
    from trigger_detection.configs.paths import RES_MAVEN_DATASET_PATH
    maven_data_dir = RES_MAVEN_DATASET_PATH

    if not maven_data_dir.exists():
        raise FileNotFoundError(
            f"MAVEN data directory not found at {maven_data_dir}. "
            f"Please ensure MAVEN dataset is available."
        )

    data_processor = MAVENDataProcessor(maven_data_dir)

    # Load train and validation data
    train_maven = data_processor.load_maven_data("train")
    valid_maven = data_processor.load_maven_data("valid")

    # Apply max_train_samples if specified
    if max_train_samples is not None and max_train_samples < len(train_maven):  # noqa: E501
        print(f"📉 Sampling {max_train_samples} from {len(train_maven)} "
              f"training examples")
        import random
        random.seed(config.random_seed)
        train_maven = random.sample(train_maven, max_train_samples)

        # Also sample proportionally from validation set
        valid_sample_size = int(
            len(valid_maven) * (max_train_samples / len(
                data_processor.load_maven_data("train")
            ))
        )
        valid_sample_size = max(valid_sample_size, 50)  # At least 50
        if valid_sample_size < len(valid_maven):
            print(f"📉 Sampling {valid_sample_size} from "
                  f"{len(valid_maven)} validation examples")
            valid_maven = random.sample(valid_maven, valid_sample_size)

    print(f"✅ Loaded {len(train_maven)} training examples")
    print(f"✅ Loaded {len(valid_maven)} validation examples")

    # Step 6: Create datasets
    print("📦 Creating T5 datasets...")
    train_dataset = T5Dataset(
        train_maven,
        tokenizer,
        config.max_input_length,
        config.max_target_length
    )
    valid_dataset = T5Dataset(
        valid_maven,
        tokenizer,
        config.max_input_length,
        config.max_target_length
    )
    print(f"✅ Created training dataset with {len(train_dataset)} examples")
    print(f"✅ Created validation dataset with {len(valid_dataset)} "
          f"examples")

    # Debug: Check first training example
    print("\n🔍 Inspecting first training example:")
    first_example = train_dataset[0]
    print(f"   Input IDs shape: {len(first_example['input_ids'])}")
    print(f"   Labels shape: {len(first_example['labels'])}")
    print(f"   Input text (decoded): {tokenizer.decode(first_example['input_ids'][:50])}...")
    print(f"   Label text (decoded): {tokenizer.decode(first_example['labels'][:50])}...")

    # Step 6.5: Create metrics function with tokenizer
    print("📊 Setting up evaluation metrics...")
    metrics_fn = partial(compute_metrics, tokenizer=tokenizer)

    # Step 7: Configure training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=max(1, config.batch_size // 2),  # Half batch for eval (generation uses more memory)
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        max_grad_norm=1.0,  # Gradient clipping to prevent explosion
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        eval_strategy=config.evaluation_strategy,
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        logging_dir=str(output_dir / "logs"),
        logging_steps=config.logging_steps,
        report_to=[],
        fp16=config.fp16 if hasattr(config, 'fp16') else False,  # Use config, default to False
        gradient_checkpointing=True,  # Save memory during backprop
        predict_with_generate=True,  # Important for seq2seq
        generation_max_length=config.generation_max_length,
        generation_num_beams=config.generation_num_beams,
    )

    # Step 8: Create data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )

    # Step 9: Initialize Trainer with modified loss
    print("🎯 Initializing TagAwareLossTrainer with tag presence penalty...")
    print(f"   Tag penalty weight: 5.0")
    trainer = TagAwareLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=metrics_fn,
        callbacks=[ClearCacheCallback()],  # Clear CUDA cache after eval
        trigger_token_ids=(trigger_start_id, trigger_end_id),
        tag_penalty_weight=5.0
    )

    # Step 10: Train
    print(f"\n{'='*70}")
    print(f"🚀 Starting training...")
    print(f"   Total steps: {len(train_dataset) // (config.batch_size * config.gradient_accumulation_steps) * config.num_epochs}")
    print(f"   Warmup steps: {int((len(train_dataset) // (config.batch_size * config.gradient_accumulation_steps) * config.num_epochs) * config.warmup_ratio)}")
    print(f"   Initial LR: {config.learning_rate}")
    print(f"{'='*70}\n")

    # Debug: Check if trainer has correct LR
    print(f"🔍 Trainer LR sanity check:")
    print(f"   args.learning_rate = {trainer.args.learning_rate}")
    print(f"   args.warmup_ratio = {trainer.args.warmup_ratio}")
    print()

    train_result = trainer.train()

    print(f"\n{'='*70}")
    print(f"📊 Training Results")
    print(f"{'='*70}")
    print(f"Training loss: {train_result.training_loss:.4f}")
    if hasattr(train_result, 'metrics'):
        for key, value in train_result.metrics.items():
            print(f"{key}: {value}")

    # Step 11: Save model
    print(f"\n💾 Saving model and tokenizer...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\n{'='*70}")
    print(f"✅ Training completed successfully!")
    print(f"{'='*70}")
    print(f"Model saved to: {output_dir}")
    print(f"You can now use this model for prediction with:")
    print(f"  python -m trigger_detection.prediction.evaluator \\")
    print(f"    --pipeline t5 \\")
    print(f"    --model-path {output_dir}")
    print(f"{'='*70}\n")

    return output_dir


if __name__ == "__main__":
    # Add project root to path to allow direct execution
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    import sys
    import argparse
    sys.path.insert(0, str(project_root))

    parser = argparse.ArgumentParser(
        description="Train a T5/FLAN-T5 model for event trigger detection on the MAVEN dataset.",  # noqa: E501
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--model-name',
        type=str,
        default='google/flan-t5-base',
        choices=['google/flan-t5-small', 'google/flan-t5-base',
                 'google/flan-t5-large', 't5-small', 't5-base'],
        help='Base T5 model to fine-tune.'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Directory to save the trained model. Defaults to t5/models/<model_name>-maven-ft.'  # noqa: E501
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to a custom training configuration file.'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        help='Limit training samples for a quick test run.'
    )

    args = parser.parse_args()

    try:
        train_model(
            model_name=args.model_name,
            config_path=Path(args.config) if args.config else None,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            max_train_samples=args.max_samples
        )
    except (ValueError, FileNotFoundError, NotImplementedError) as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
