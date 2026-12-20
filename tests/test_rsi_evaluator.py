
import unittest

from ai.rsi.evaluator import SelfEvaluator


class TestSelfEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = SelfEvaluator()

    def test_success_evaluation(self):
        result = self.evaluator.evaluate(100, 100, 0)

        self.assertEqual(result["score"], 100.0)
        self.assertEqual(result["status"], "success")

    def test_failed_evaluation(self):
        result = self.evaluator.evaluate(100, 80, 20)

        self.assertEqual(result["score"], 80.0)
        self.assertEqual(
            result["status"],
            "needs_improvement"
        )

    def test_history(self):
        self.evaluator.evaluate(10, 8, 2)
        self.evaluator.evaluate(10, 9, 1)

        self.assertEqual(len(self.evaluator.get_history()), 2)

    def test_latest_result(self):
        self.evaluator.evaluate(10, 8, 2)
        result = self.evaluator.evaluate(10, 9, 1)

        self.assertEqual(
            self.evaluator.get_latest_result(),
            result
        )

    def test_empty_history(self):
        self.assertIsNone(
            self.evaluator.get_latest_result()
        )

    def test_invalid_total(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(0, 0, 0)

    def test_invalid_counts(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(10, -1, 11)

    def test_mismatched_counts(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(10, 5, 2)


if __name__ == "__main__":
    unittest.main()
