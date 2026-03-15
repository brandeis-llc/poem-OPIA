"""
Data processing utilities for T5-based training on MAVEN dataset.

This module handles converting MAVEN dataset to T5's text-to-text format
with <trigger> markup tags.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Seq2SeqExample:
    """Data class for text-to-text training examples."""
    doc_id: str
    sentence_id: str
    input_text: str   # Original sentence
    target_text: str  # Sentence with <trigger> markup
    tokens: List[str]  # Original MAVEN tokens (for reference)


class MAVENDataProcessor:
    """
    Processor for converting MAVEN dataset to T5 text-to-text format.
    """

    def __init__(self, data_dir: Path):
        """
        Initialize processor.

        Args:
            data_dir: Directory containing MAVEN dataset files
        """
        self.data_dir = Path(data_dir)

    def load_maven_data(self, split: str = "train") -> List[Seq2SeqExample]:
        """
        Load MAVEN dataset and convert to text-to-text format.

        Args:
            split: Dataset split (train, valid, test)

        Returns:
            List of Seq2SeqExample objects
        """
        # Determine file path based on split
        split_files = {
            "train": "train.jsonl",
            "valid": "valid.jsonl",
            "test": "test.jsonl"
        }

        if split not in split_files:
            raise ValueError(
                f"Invalid split '{split}'. Must be one of: "
                f"{list(split_files.keys())}"
            )

        file_path = self.data_dir / split_files[split]
        if not file_path.exists():
            raise FileNotFoundError(
                f"MAVEN {split} file not found at {file_path}"
            )

        print(f"Loading MAVEN {split} data from {file_path}...")

        examples = []
        num_docs = 0
        num_sentences = 0
        num_events = 0

        # Read JSONL file
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                doc = json.loads(line.strip())
                num_docs += 1

                doc_id = doc.get("id", f"doc_{num_docs}")

                # Create a mapping of sentence_id -> events
                sent_events = {}
                for event in doc.get("events", []):
                    for mention in event.get("mention", []):
                        sent_id = mention.get("sent_id")
                        if sent_id not in sent_events:
                            sent_events[sent_id] = []
                        sent_events[sent_id].append({
                            "trigger_word": mention.get("trigger_word"),
                            "offset": mention.get("offset"),
                            "event_type": event.get("type")
                        })

                # Process each sentence
                for sent_idx, sent_data in enumerate(doc.get("content", [])):
                    tokens = sent_data.get("tokens", [])

                    if not tokens:
                        continue

                    num_sentences += 1

                    # Get events for this sentence (sent_id is the index)
                    events = sent_events.get(sent_idx, [])
                    num_events += len(events)

                    # Convert to seq2seq format
                    example = self.convert_to_seq2seq_format(
                        doc_id=doc_id,
                        sent_id=str(sent_idx),
                        tokens=tokens,
                        events=events
                    )
                    examples.append(example)

        print(f"✅ Loaded {len(examples)} sentences from {num_docs} docs")
        print(f"   Total events: {num_events}")

        return examples

    def convert_to_seq2seq_format(
        self,
        doc_id: str,
        sent_id: str,
        tokens: List[str],
        events: List[Dict]
    ) -> Seq2SeqExample:
        """
        Convert a single MAVEN sentence to seq2seq format.

        Args:
            doc_id: Document ID
            sent_id: Sentence ID
            tokens: List of tokens (from MAVEN)
            events: List of event mentions with token offsets

        Returns:
            Seq2SeqExample with input and marked-up target
        """
        # Reconstruct sentence from tokens
        input_text = tokens_to_sentence(tokens)

        # If no events, target is same as input
        if not events:
            return Seq2SeqExample(
                doc_id=doc_id,
                sentence_id=sent_id,
                input_text=input_text,
                target_text=input_text,
                tokens=tokens
            )

        # Convert token offsets to character offsets
        trigger_spans = []
        for event in events:
            offset = event.get("offset")
            if offset and len(offset) == 2:
                char_start, char_end = get_char_offset(tokens, tuple(offset))
                trigger_spans.append((char_start, char_end))

        # Create marked sentence with <trigger> tags
        target_text = create_marked_sentence(input_text, trigger_spans)

        return Seq2SeqExample(
            doc_id=doc_id,
            sentence_id=sent_id,
            input_text=input_text,
            target_text=target_text,
            tokens=tokens
        )

    def save_seq2seq_dataset(
        self,
        examples: List[Seq2SeqExample],
        output_path: Path
    ):
        """
        Save text-to-text dataset to file.

        Args:
            examples: List of Seq2SeqExample objects
            output_path: Output file path
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            for example in examples:
                data = {
                    "doc_id": example.doc_id,
                    "sentence_id": example.sentence_id,
                    "input_text": example.input_text,
                    "target_text": example.target_text,
                    "tokens": example.tokens
                }
                f.write(json.dumps(data, ensure_ascii=False) + "\n")

        print(f"✅ Saved {len(examples)} seq2seq examples to {output_path}")


# --- Helper Functions for Token/Character Conversion ---

def tokens_to_sentence(tokens: List[str]) -> str:
    """
    Reconstruct sentence from tokens with proper spacing.

    Args:
        tokens: List of tokens

    Returns:
        Reconstructed sentence
    """
    if not tokens:
        return ""

    # Join tokens with spaces
    sentence = " ".join(tokens)

    # Fix punctuation spacing
    sentence = fix_punctuation_spacing(sentence)

    return sentence


def get_char_offset(
    tokens: List[str],
    token_offset: Tuple[int, int]
) -> Tuple[int, int]:
    """
    Convert token offset to character offset.

    Args:
        tokens: List of tokens in the sentence
        token_offset: (start_token, end_token) exclusive end

    Returns:
        (char_start, char_end) character positions in reconstructed sentence
    """
    start_token_idx, end_token_idx = token_offset

    # Reconstruct the sentence to match how tokens are joined
    sentence = tokens_to_sentence(tokens)

    # Build character positions by iterating through tokens
    char_start = 0
    char_end = 0

    # Find the character offset for the start token
    for i in range(start_token_idx):
        # Find this token in the reconstructed sentence
        token_in_sent = tokens[i]
        idx = sentence.find(token_in_sent, char_start)
        if idx != -1:
            char_start = idx + len(token_in_sent)
            # Account for space after token (if not last token)
            if char_start < len(sentence) and sentence[char_start] == ' ':
                char_start += 1

    # Find the start position of the first trigger token
    if start_token_idx < len(tokens):
        token_in_sent = tokens[start_token_idx]
        idx = sentence.find(token_in_sent, char_start)
        if idx != -1:
            char_start = idx

    # Find the end position after the last trigger token
    char_end = char_start
    for i in range(start_token_idx, end_token_idx):
        if i < len(tokens):
            token_in_sent = tokens[i]
            idx = sentence.find(token_in_sent, char_end)
            if idx != -1:
                char_end = idx + len(token_in_sent)

    return (char_start, char_end)


def create_marked_sentence(
    sentence: str,
    trigger_spans: List[Tuple[int, int]]
) -> str:
    """
    Insert <trigger> tags at specified character positions.

    Args:
        sentence: Original sentence text
        trigger_spans: List of (char_start, char_end) tuples,
                       must be sorted and non-overlapping

    Returns:
        Sentence with markup tags inserted
    """
    if not trigger_spans:
        return sentence

    # Sort spans by start position
    sorted_spans = sorted(trigger_spans, key=lambda x: x[0])

    # Insert tags from right to left to maintain offsets
    result = sentence
    for start, end in reversed(sorted_spans):
        # Insert closing tag
        result = result[:end] + " </trigger>" + result[end:]
        # Insert opening tag
        result = result[:start] + "<trigger> " + result[start:]

    return result


def fix_punctuation_spacing(sentence: str) -> str:
    """
    Fix common punctuation spacing issues in reconstructed sentences.

    Args:
        sentence: Sentence with potential spacing issues

    Returns:
        Sentence with corrected punctuation spacing
    """
    # Common patterns to fix
    sentence = re.sub(r'\s+([.,!?;:])', r'\1', sentence)  # Remove space before punctuation  # noqa: E501
    sentence = re.sub(r'\(\s+', '(', sentence)  # Remove space after (
    sentence = re.sub(r'\s+\)', ')', sentence)  # Remove space before )
    sentence = re.sub(r'\s+\'', '\'', sentence)  # Remove space before '
    return sentence


if __name__ == "__main__":
    import sys
    import argparse

    # Add project root to path for direct execution
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    sys.path.insert(0, str(project_root))

    parser = argparse.ArgumentParser(
        description="Test MAVEN data processing for T5 training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        'maven_data_dir',
        type=str,
        help='Path to MAVEN dataset directory'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='valid',
        choices=['train', 'valid', 'test'],
        help='Dataset split to test'
    )
    parser.add_argument(
        '--max-examples',
        type=int,
        default=10,
        help='Maximum number of examples to display'
    )

    args = parser.parse_args()

    # Initialize processor
    print(f"\n{'='*70}")
    print(f"Testing MAVEN Data Processing")
    print(f"{'='*70}\n")

    maven_dir = Path(args.maven_data_dir)
    if not maven_dir.exists():
        print(f"❌ Error: Directory not found: {maven_dir}")
        sys.exit(1)

    processor = MAVENDataProcessor(maven_dir)

    # Load data
    try:
        examples = processor.load_maven_data(split=args.split)
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        sys.exit(1)

    # Display statistics
    print(f"\n{'='*70}")
    print(f"Dataset Statistics ({args.split} split)")
    print(f"{'='*70}")
    print(f"Total examples: {len(examples)}")

    # Count examples with/without triggers
    with_triggers = sum(
        1 for ex in examples if ex.input_text != ex.target_text
    )
    without_triggers = len(examples) - with_triggers

    print(f"Examples with triggers: {with_triggers}")
    print(f"Examples without triggers: {without_triggers}")

    # Display sample examples
    print(f"\n{'='*70}")
    print(f"Sample Examples (showing up to {args.max_examples})")
    print(f"{'='*70}\n")

    for i, example in enumerate(examples[:args.max_examples]):
        print(f"Example {i+1}:")
        print(f"  Doc ID: {example.doc_id}")
        print(f"  Sentence ID: {example.sentence_id}")
        print(f"  Input:  {example.input_text}")
        print(f"  Target: {example.target_text}")

        if example.input_text != example.target_text:
            # Count triggers
            num_triggers = example.target_text.count("<trigger>")
            print(f"  Triggers: {num_triggers}")
        else:
            print(f"  Triggers: 0")

        print()

    print(f"{'='*70}")
    print(f"✅ Data processing test completed successfully!")
    print(f"{'='*70}\n")
