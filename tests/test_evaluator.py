
import unittest
import numpy as np

from ai.evaluator import Evaluator


class DummyModel:

    def __init__(self):
        self.training = True
        self.eval_called = False
        self.train_called = False

    def eval(self):
        self.training = False
        self.eval_called = True

    def train(self):
        self.training = True
        self.train_called = True

    def forward(self, source_ids, decoder_input_ids):
        # Batch size 1, sequence length 2, vocabulary size 3
        return np.array([[
            [5.0, 1.0, 0.0],
            [0.0, 5.0, 1.0]
        ]])


class TestEvaluator(unittest.TestCase):

    def setUp(self):
        self.model = DummyModel()
        self.evaluator = Evaluator()

        self.dataset = [
            (
                np.array([1, 2]),
                np.array([1, 2]),
                np.array([0, 1])
            )
        ]

    def test_evaluate_returns_metrics(self):

        result = self.evaluator.evaluate(
            self.model,
            self.dataset
        )

        self.assertIn("loss", result)
        self.assertIn("accuracy", result)
        self.assertIn("correct_tokens", result)
        self.assertIn("total_tokens", result)

    def test_token_accuracy(self):

        result = self.evaluator.evaluate(
            self.model,
            self.dataset
        )

        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["correct_tokens"], 2)
        self.assertEqual(result["total_tokens"], 2)

    def test_loss_is_finite(self):

        result = self.evaluator.evaluate(
            self.model,
            self.dataset
        )

        self.assertTrue(np.isfinite(result["loss"]))

    def test_training_mode_is_restored(self):

        self.evaluator.evaluate(
            self.model,
            self.dataset
        )

        self.assertTrue(self.model.training)
        self.assertTrue(self.model.train_called)

    def test_eval_mode_is_preserved(self):

        self.model.training = False

        self.evaluator.evaluate(
            self.model,
            self.dataset
        )

        self.assertFalse(self.model.training)

    def test_empty_dataset_raises_error(self):

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                self.model,
                []
            )

    def test_invalid_sample_raises_error(self):

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                self.model,
                [(np.array([1]),)]
            )


if __name__ == "__main__":
    unittest.main()
