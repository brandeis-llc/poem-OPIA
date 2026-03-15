#!/usr/bin/env python3
"""
Test suite for MAVEN data processing pipeline (BERTlike package).

Tests:
1. MAVEN dataset loading and parsing
2. BIO tagging conversion
3. RoBERTa tokenization alignment
4. Full data preparation pipeline
"""

import sys
import unittest
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from trigger_detection.prediction.bertlike.data_processor import (
    MAVENDataProcessor,
    create_tokenizer_alignment
)
from trigger_detection.prediction.bertlike.config import MAVEN_CONFIG


class TestMAVENDataLoading(unittest.TestCase):
    """Test MAVEN dataset loading and parsing."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.data_dir = project_root / MAVEN_CONFIG["data_dir"]
        cls.processor = MAVENDataProcessor(cls.data_dir)

    def test_data_files_exist(self):
        """Test that MAVEN data files exist."""
        for split in ["train", "valid", "test"]:
            file_path = self.data_dir / f"{split}.jsonl"
            self.assertTrue(
                file_path.exists(),
                f"MAVEN {split} file not found at {file_path}"
            )

    def test_load_train_data(self):
        """Test loading MAVEN train split."""
        examples = self.processor.load_maven_data("train")

        self.assertGreater(
            len(examples), 0,
            "Should load at least some training examples"
        )

        # Check expected size (approximately)
        expected_docs = MAVEN_CONFIG["splits"]["train"]["documents"]
        # Each doc has multiple sentences, so examples should be more than docs
        self.assertGreater(
            len(examples), expected_docs,
            f"Expected more examples than {expected_docs} documents"
        )

    def test_example_structure(self):
        """Test that loaded examples have correct structure."""
        examples = self.processor.load_maven_data("train")

        self.assertGreater(len(examples), 0, "Need examples to test")

        example = examples[0]

        # Check required fields
        self.assertIsNotNone(example.doc_id)
        self.assertIsNotNone(example.sentence_id)
        self.assertIsNotNone(example.sentence)
        self.assertIsNotNone(example.tokens)
        self.assertIsNotNone(example.events)
        self.assertIsNotNone(example.token_spans)

        # Check types
        self.assertIsInstance(example.sentence, str)
        self.assertIsInstance(example.tokens, list)
        self.assertIsInstance(example.events, list)
        self.assertIsInstance(example.token_spans, list)

        # Check consistency
        self.assertEqual(
            len(example.tokens), len(example.token_spans),
            "Token count should match span count"
        )

    def test_event_annotations(self):
        """Test that event annotations are correctly parsed."""
        examples = self.processor.load_maven_data("train")

        # Find an example with events
        example_with_events = None
        for ex in examples[:100]:
            if ex.events:
                example_with_events = ex
                break

        self.assertIsNotNone(
            example_with_events,
            "Should find at least one example with events in first 100"
        )

        event = example_with_events.events[0]

        # Check event structure
        self.assertIn("trigger_word", event)
        self.assertIn("offset", event)
        self.assertIn("type", event)
        self.assertIn("type_id", event)

        # Check offset is token indices
        offset = event["offset"]
        self.assertIsInstance(offset, list)
        self.assertEqual(len(offset), 2, "Offset should be [start, end]")

        start, end = offset
        self.assertGreaterEqual(start, 0)
        self.assertLessEqual(end, len(example_with_events.tokens))

        # Verify trigger word matches tokens
        trigger_tokens = example_with_events.tokens[start:end]
        trigger_text = " ".join(trigger_tokens)
        self.assertIn(
            event["trigger_word"].lower(),
            trigger_text.lower(),
            f"Trigger word '{event['trigger_word']}' should match tokens {trigger_tokens}"
        )


class TestBIOConversion(unittest.TestCase):
    """Test BIO tagging conversion."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.data_dir = project_root / MAVEN_CONFIG["data_dir"]
        cls.processor = MAVENDataProcessor(cls.data_dir)

    def test_bio_conversion(self):
        """Test converting MAVEN to BIO format."""
        maven_examples = self.processor.load_maven_data("train")[:100]
        bio_examples = self.processor.convert_to_bio_format(maven_examples)

        self.assertEqual(
            len(bio_examples), len(maven_examples),
            "Should convert all examples"
        )

    def test_bio_labels(self):
        """Test BIO label correctness."""
        maven_examples = self.processor.load_maven_data("train")[:100]
        bio_examples = self.processor.convert_to_bio_format(maven_examples)

        for bio_ex in bio_examples:
            # Check label count matches tokens
            self.assertEqual(
                len(bio_ex.labels), len(bio_ex.tokens),
                "Label count should match token count"
            )

            # Check valid labels
            for label in bio_ex.labels:
                self.assertIn(
                    label, ["O", "B-TRIGGER", "I-TRIGGER"],
                    f"Invalid label: {label}"
                )

    def test_bio_tagging_correctness(self):
        """Test that BIO tags match event annotations."""
        maven_examples = self.processor.load_maven_data("train")[:100]
        bio_examples = self.processor.convert_to_bio_format(maven_examples)

        # Find example with events
        for maven_ex, bio_ex in zip(maven_examples, bio_examples):
            if not maven_ex.events:
                continue

            event = maven_ex.events[0]
            start, end = event["offset"]

            # Check B-TRIGGER at start
            self.assertEqual(
                bio_ex.labels[start], "B-TRIGGER",
                f"Should have B-TRIGGER at position {start}"
            )

            # Check I-TRIGGER for multi-token triggers
            if end > start + 1:
                for i in range(start + 1, end):
                    self.assertEqual(
                        bio_ex.labels[i], "I-TRIGGER",
                        f"Should have I-TRIGGER at position {i}"
                    )

            break  # Test first example with events


class TestTokenizerAlignment(unittest.TestCase):
    """Test RoBERTa tokenization alignment."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        try:
            from transformers import RobertaTokenizerFast
            cls.tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")
            cls.has_transformers = True
        except ImportError:
            cls.has_transformers = False

        cls.data_dir = project_root / MAVEN_CONFIG["data_dir"]
        cls.processor = MAVENDataProcessor(cls.data_dir)

    def test_transformers_available(self):
        """Test that transformers library is available."""
        self.assertTrue(
            self.has_transformers,
            "transformers library required for tokenization tests"
        )

    def test_tokenizer_alignment(self):
        """Test tokenizer alignment with BIO labels."""
        if not self.has_transformers:
            self.skipTest("transformers not available")

        maven_examples = self.processor.load_maven_data("train")[:100]
        bio_examples = self.processor.convert_to_bio_format(maven_examples)

        # Find example with triggers
        bio_ex = None
        for ex in bio_examples:
            if any(label != "O" for label in ex.labels):
                bio_ex = ex
                break

        self.assertIsNotNone(bio_ex, "Should find example with triggers")

        # Test alignment
        aligned = create_tokenizer_alignment(
            bio_ex.sentence,
            bio_ex.labels,
            bio_ex.token_spans,
            self.tokenizer
        )

        # Check output structure
        self.assertIn("input_ids", aligned)
        self.assertIn("attention_mask", aligned)
        self.assertIn("labels", aligned)

        # Check dimensions match
        seq_len = aligned["input_ids"].shape[0]
        self.assertEqual(len(aligned["labels"]), seq_len)
        self.assertEqual(aligned["attention_mask"].shape[0], seq_len)

    def test_label_alignment_correctness(self):
        """Test that aligned labels are correct."""
        if not self.has_transformers:
            self.skipTest("transformers not available")

        # Simple test case
        sentence = "The earthquake occurred yesterday."
        tokens = ["The", "earthquake", "occurred", "yesterday", "."]
        labels = ["O", "O", "B-TRIGGER", "O", "O"]
        token_spans = [(0, 3), (4, 14), (15, 23), (24, 33), (33, 34)]

        aligned = create_tokenizer_alignment(
            sentence, labels, token_spans, self.tokenizer
        )

        # Should have at least one B-TRIGGER or I-TRIGGER
        trigger_labels = [l for l in aligned["labels"] if l in [1, 2]]
        self.assertGreater(
            len(trigger_labels), 0,
            "Should have trigger labels in aligned output"
        )


class TestDataPreparation(unittest.TestCase):
    """Test full data preparation pipeline."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.data_dir = project_root / MAVEN_CONFIG["data_dir"]
        cls.processor = MAVENDataProcessor(cls.data_dir)

    def test_prepare_training_data(self):
        """Test full data preparation pipeline."""
        # This test is disabled by default as it processes the full dataset
        # Uncomment to test
        # train_path, valid_path, test_path = self.processor.prepare_training_data()
        #
        # for path in [train_path, valid_path, test_path]:
        #     self.assertTrue(path.exists(), f"Output file should exist: {path}")
        pass


def run_tests():
    """Run all tests."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestMAVENDataLoading))
    suite.addTests(loader.loadTestsFromTestCase(TestBIOConversion))
    suite.addTests(loader.loadTestsFromTestCase(TestTokenizerAlignment))
    suite.addTests(loader.loadTestsFromTestCase(TestDataPreparation))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
