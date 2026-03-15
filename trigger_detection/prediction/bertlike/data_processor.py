"""
Data processing utilities for MAVEN dataset and BIO tag conversion.

This module handles downloading, preprocessing, and converting the MAVEN dataset
for use in training BERT-like models for event trigger detection.
"""

import json
import zipfile
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import requests
from tqdm import tqdm


@dataclass
class MAVENExample:
    """Data class for MAVEN dataset examples."""
    doc_id: str
    sentence_id: str
    sentence: str
    events: List[Dict]  # List of event mentions with spans and types
    tokens: List[str]
    token_spans: List[Tuple[int, int]]  # Character spans for each token


@dataclass
class BIOExample:
    """Data class for BIO-tagged examples."""
    sentence: str
    tokens: List[str]
    labels: List[str]  # BIO tags: B-TRIGGER, I-TRIGGER, O
    token_spans: List[Tuple[int, int]]  # Character spans for alignment


class MAVENDataProcessor:
    """Processor for MAVEN dataset."""

    def __init__(self, data_dir: Path):
        """
        Initialize processor.

        Args:
            data_dir: Directory to store MAVEN dataset
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_maven_dataset(self, force_download: bool = False) -> bool:
        """
        Download MAVEN dataset from official repository.

        Args:
            force_download: Whether to re-download if already exists

        Returns:
            True if successful, False otherwise
        """
        maven_file = self.data_dir / "maven_dataset.zip"

        if maven_file.exists() and not force_download:
            print(f"MAVEN dataset already exists at {maven_file}")
            return True

        # TODO: Implement actual download from MAVEN repository
        # GitHub repository: https://github.com/THU-KEG/MAVEN-dataset
        # For now, this is a placeholder

        print("📥 Downloading MAVEN dataset...")
        print("⚠️  Note: Download functionality not yet implemented.")
        print("Please manually download MAVEN dataset from:")
        print("https://github.com/THU-KEG/MAVEN-dataset")
        print(f"Extract to: {self.data_dir}")

        return False

    def load_maven_data(self, split: str = "train") -> List[MAVENExample]:
        """
        Load MAVEN dataset from local files.

        Args:
            split: Dataset split (train, valid, test)

        Returns:
            List of MAVEN examples (one per sentence)
        """
        # Try both naming conventions
        maven_file = self.data_dir / f"{split}.jsonl"
        if not maven_file.exists():
            maven_file = self.data_dir / f"maven_{split}.jsonl"

        if not maven_file.exists():
            print(f"⚠️  MAVEN {split} file not found: {maven_file}")
            return []

        examples = []
        with open(maven_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                if not line.strip():
                    continue

                data = json.loads(line)
                doc_id = data.get("id", f"doc_{line_num}")

                # MAVEN format has content array with sentences
                content = data.get("content", [])
                events_dict = {}

                # Build event lookup by sentence
                for event in data.get("events", []):
                    for mention in event.get("mention", []):
                        sent_id = mention.get("sent_id", 0)
                        if sent_id not in events_dict:
                            events_dict[sent_id] = []

                        # Store event mention with TOKEN offsets (not character offsets)
                        # offset format: [start_token_idx, end_token_idx) where end is exclusive
                        events_dict[sent_id].append({
                            "trigger_word": mention.get("trigger_word", ""),
                            "offset": mention.get("offset", [0, 0]),  # [start_token, end_token)
                            "type": event.get("type", ""),
                            "type_id": event.get("type_id", 0)
                        })

                # Create one example per sentence
                for sent_idx, sent_data in enumerate(content):
                    sentence = sent_data.get("sentence", "")
                    tokens = sent_data.get("tokens", [])

                    # Calculate character spans from tokens for later alignment
                    # This is for RoBERTa subword alignment
                    token_spans = []
                    char_idx = 0
                    for token in tokens:
                        # Find token in sentence (whitespace-based alignment)
                        start = sentence.find(token, char_idx)
                        if start >= 0:
                            end = start + len(token)
                            token_spans.append((start, end))
                            char_idx = end
                        else:
                            # Fallback: try to estimate position
                            token_spans.append((char_idx, char_idx + len(token)))
                            char_idx += len(token) + 1

                    example = MAVENExample(
                        doc_id=doc_id,
                        sentence_id=f"{doc_id}_sent{sent_idx}",
                        sentence=sentence,
                        events=events_dict.get(sent_idx, []),
                        tokens=tokens,
                        token_spans=token_spans
                    )
                    examples.append(example)

        print(f"✅ Loaded {len(examples)} sentence examples from MAVEN {split} split")
        return examples

    def convert_to_bio_format(self, maven_examples: List[MAVENExample]) -> List[BIOExample]:
        """
        Convert MAVEN examples to BIO tagging format.

        Args:
            maven_examples: List of MAVEN examples

        Returns:
            List of BIO-tagged examples
        """
        bio_examples = []

        for example in maven_examples:
            # Initialize all tokens as O (Outside)
            labels = ["O"] * len(example.tokens)

            # Process each event mention using TOKEN indices
            # MAVEN offset format: [start_token_idx, end_token_idx) where end is exclusive
            for event in example.events:
                token_offset = event.get("offset", [0, 0])
                start_token = token_offset[0]
                end_token = token_offset[1]  # Exclusive

                # Validate token indices
                if start_token < 0 or start_token >= len(example.tokens):
                    continue
                if end_token <= start_token or end_token > len(example.tokens):
                    end_token = start_token + 1  # Single token trigger

                # Apply BIO tagging
                labels[start_token] = "B-TRIGGER"
                for token_idx in range(start_token + 1, end_token):
                    labels[token_idx] = "I-TRIGGER"

            bio_example = BIOExample(
                sentence=example.sentence,
                tokens=example.tokens,
                labels=labels,
                token_spans=example.token_spans
            )
            bio_examples.append(bio_example)

        return bio_examples

    def save_bio_dataset(self, bio_examples: List[BIOExample], output_path: Path):
        """
        Save BIO-tagged dataset to file.

        Args:
            bio_examples: List of BIO examples
            output_path: Output file path
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            for example in bio_examples:
                data = {
                    "sentence": example.sentence,
                    "tokens": example.tokens,
                    "labels": example.labels,
                    "token_spans": example.token_spans
                }
                f.write(json.dumps(data, ensure_ascii=False) + "\\n")

        print(f"✅ Saved {len(bio_examples)} BIO examples to {output_path}")

    def prepare_training_data(self) -> Tuple[Path, Path, Path]:
        """
        Prepare complete training dataset pipeline.

        Returns:
            Tuple of (train_path, valid_path, test_path) for BIO-tagged data
        """
        print("🔄 Preparing MAVEN dataset for training...")

        # Step 1: Download dataset (if needed)
        if not self.download_maven_dataset():
            print("❌ Failed to download MAVEN dataset")
            # Return placeholder paths for now
            return (
                self.data_dir / "bio_train.jsonl",
                self.data_dir / "bio_valid.jsonl",
                self.data_dir / "bio_test.jsonl"
            )

        # Step 2: Process each split
        train_path = self.data_dir / "bio_train.jsonl"
        valid_path = self.data_dir / "bio_valid.jsonl"
        test_path = self.data_dir / "bio_test.jsonl"

        for split, output_path in [("train", train_path), ("valid", valid_path), ("test", test_path)]:
            # Load MAVEN data
            maven_examples = self.load_maven_data(split)

            if maven_examples:
                # Convert to BIO format
                bio_examples = self.convert_to_bio_format(maven_examples)

                # Save processed data
                self.save_bio_dataset(bio_examples, output_path)

        print("✅ MAVEN dataset preparation completed")
        return train_path, valid_path, test_path


def create_tokenizer_alignment(
    sentence: str,
    bio_labels: List[str],
    token_spans: List[Tuple[int, int]],
    tokenizer
) -> Dict:
    """
    Create alignment between original BIO labels and tokenizer subwords.

    Args:
        sentence: Original sentence
        bio_labels: BIO labels for original tokens
        token_spans: Character spans for original tokens
        tokenizer: Transformer tokenizer (RoBERTa, BERT, etc.)

    Returns:
        Dictionary with aligned labels and tokenization info
    """
    # Tokenize with offsets for alignment
    encoded = tokenizer(
        sentence,
        return_offsets_mapping=True,
        add_special_tokens=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"][0]
    offset_mapping = encoded["offset_mapping"][0]
    attention_mask = encoded["attention_mask"][0]

    # Create aligned labels for subword tokens
    aligned_labels = []

    for idx, (start, end) in enumerate(offset_mapping.tolist()):
        # Special tokens (CLS, SEP, PAD) have offset (0, 0) or are padding
        if start == 0 and end == 0:
            aligned_labels.append(-100)  # Ignore in loss calculation
            continue

        # Find which original token this subword belongs to
        original_token_idx = -1
        for orig_idx, (orig_start, orig_end) in enumerate(token_spans):
            # Check if subword is inside original token span
            if start >= orig_start and start < orig_end:
                original_token_idx = orig_idx
                break

        if original_token_idx >= 0 and original_token_idx < len(bio_labels):
            label = bio_labels[original_token_idx]

            # For subword tokens, only label the first subword
            # Check if this is the first subword of the original token
            if start == token_spans[original_token_idx][0]:
                # First subword keeps the label
                if label == "O":
                    aligned_labels.append(0)
                elif label == "B-TRIGGER":
                    aligned_labels.append(1)
                elif label == "I-TRIGGER":
                    aligned_labels.append(2)
                else:
                    aligned_labels.append(0)  # Default to O
            else:
                # Subsequent subwords of same token
                if label in ["B-TRIGGER", "I-TRIGGER"]:
                    aligned_labels.append(2)  # Mark as I-TRIGGER
                else:
                    aligned_labels.append(0)  # O
        else:
            aligned_labels.append(0)  # Default to O

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": aligned_labels,
        "offset_mapping": offset_mapping
    }