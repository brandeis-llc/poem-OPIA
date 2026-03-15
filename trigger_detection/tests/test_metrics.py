import unittest
from trigger_detection.prediction.metrics import calculate_accuracy, exact_match_score
from trigger_detection.prediction import SilverExample, PredictionExample, Span


class TestMetrics(unittest.TestCase):
    def test_calculate_accuracy(self):
        self.assertAlmostEqual(calculate_accuracy([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(calculate_accuracy([1, 2, 3], [1, 2, 4]), 2 / 3)
        self.assertAlmostEqual(calculate_accuracy([], []), 0.0)
        self.assertAlmostEqual(calculate_accuracy([1, 2], [1, 3]), 0.5)

    def test_exact_match_score_no_match(self):
        """Test exact_match_score when no prediction matches the gold span."""
        # The last 4 arguments for SilverExample are not used by exact_match_score,
        # but are required for instantiation.
        gold = SilverExample(
            doc_id=1, step_id=1, sentence="sentence", span=Span(10, 15, "gold"),
            predicted_trigger="", predicted_example="", match_method="", scores={}
        )
        # Two incorrect predictions
        preds = PredictionExample(doc_id=1, step_id=1, sentence="sentence", spans=[Span(20, 25, "pred1"), Span(30, 35, "pred2")])
        aligned_data = [(gold, preds)]
        
        metrics = exact_match_score(aligned_data)
        
        self.assertEqual(metrics["true_positives"], 0)
        self.assertEqual(metrics["false_negatives"], 1)
        # With 2 predictions and no match, we expect 2 false positives.
        self.assertEqual(metrics["false_positives"], 2)
        self.assertEqual(metrics["exact_match_f1"], 0.0)

    def test_exact_match_score_with_match(self):
        """Test exact_match_score when one prediction matches the gold span."""
        gold = SilverExample(
            doc_id=1, step_id=1, sentence="sentence", span=Span(10, 15, "gold"),
            predicted_trigger="", predicted_example="", match_method="", scores={}
        )
        # One correct and one incorrect prediction
        preds = PredictionExample(doc_id=1, step_id=1, sentence="sentence", spans=[Span(20, 25, "pred1"), Span(10, 15, "gold")])
        aligned_data = [(gold, preds)]
        
        metrics = exact_match_score(aligned_data)
        
        self.assertEqual(metrics["true_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 0)
        # With 1 match and 1 extra prediction, we expect 1 false positive.
        self.assertEqual(metrics["false_positives"], 1)
        self.assertAlmostEqual(metrics["exact_match_precision"], 0.5)
        self.assertAlmostEqual(metrics["exact_match_recall"], 1.0)
        self.assertAlmostEqual(metrics["exact_match_f1"], 2/3)
