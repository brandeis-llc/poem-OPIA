import unittest
import json

from trigger_detection.generation.filter import (
    validate_predictions,
    score_verb,
    score_example,
    generate_quality_report,
)


class TestFilterLogic(unittest.TestCase):

    def test_validate_predictions_valid(self):
        """Tests that valid JSON with code blocks is parsed correctly."""
        valid_json_string = """```json
[{"event": "heat", "example": "heat the pan"}]```"""
        expected = [{"event": "heat", "example": "heat the pan"}]
        self.assertEqual(validate_predictions(valid_json_string), expected)

    def test_validate_predictions_invalid(self):
        """Tests that a malformed string returns an empty list."""
        invalid_string = "this is not json"
        self.assertEqual(validate_predictions(invalid_string), [])

    def test_validate_predictions_no_codeblock(self):
        """Tests that valid JSON without code blocks is also parsed."""
        valid_json_string = '[{"event": "mix", "example": "mix the ingredients"}]'
        expected = [{"event": "mix", "example": "mix the ingredients"}]
        self.assertEqual(validate_predictions(valid_json_string), expected)

    def test_score_verb(self):
        """Tests the verb scoring logic."""
        # This test will be slow on the first run as it downloads the model.
        score = score_verb("heat", "heat the pan on the stove")
        self.assertIsInstance(score, float)
        self.assertGreater(score, 0.9)  # Expecting a high score for a direct match

    def test_score_example(self):
        """Tests the example sentence scoring logic."""
        # This test will be slow on the first run as it downloads the model.
        score = score_example("heat the pan", "heat the pan on the stove")
        self.assertIsInstance(score, float)
        self.assertGreater(score, 0.7)  # Expecting a reasonably high similarity


class TestQualityReport(unittest.TestCase):
    def test_generate_quality_report(self):
        """Tests the quality report generation logic."""
        silver_examples = [
            {
                "scores": {"verb_score": 0.8, "example_score": 0.9, "combined_score": 0.72},
                "confidence": 1.0,
                "match_method": "exact"
            },
            {
                "scores": {"verb_score": 0.6, "example_score": 0.7, "combined_score": 0.42},
                "confidence": 0.9,
                "match_method": "lemma"
            },
            {
                "scores": {"verb_score": 1.0, "example_score": 1.0, "combined_score": 1.0},
                "confidence": 1.0,
                "match_method": "exact"
            }
        ]

        report = generate_quality_report(silver_examples)

        self.assertEqual(report["total_silver_examples"], 3)
        self.assertAlmostEqual(report["average_verb_score"], (0.8 + 0.6 + 1.0) / 3)
        self.assertAlmostEqual(report["average_example_score"], (0.9 + 0.7 + 1.0) / 3)
        self.assertAlmostEqual(report["average_combined_score"], (0.72 + 0.42 + 1.0) / 3)
        self.assertAlmostEqual(report["average_span_confidence"], (1.0 + 0.9 + 1.0) / 3)
        
        self.assertEqual(report["span_method_distribution"]["exact"], 2 / 3)
        self.assertEqual(report["span_method_distribution"]["lemma"], 1 / 3)

    def test_generate_quality_report_empty(self):
        """Tests the quality report with no silver examples."""
        report = generate_quality_report([])
        self.assertEqual(report["total_silver_examples"], 0)
        self.assertIn("No silver examples", report["quality_assessment"])


if __name__ == "__main__":
    unittest.main()