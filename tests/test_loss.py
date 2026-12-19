
import unittest
import numpy as np

from ai.loss import CrossEntropyLoss


class TestCrossEntropyLoss(unittest.TestCase):

    def setUp(self):
        self.loss = CrossEntropyLoss()

        self.logits = np.array([
            [2.0, 1.0, 0.1],
            [0.5, 2.5, 0.3]
        ])

        self.targets = np.array([0, 1])

    def test_loss_is_positive(self):
        result = self.loss.forward(
            self.logits, self.targets
        )

        self.assertGreater(result, 0)

    def test_loss_is_finite(self):
        result = self.loss.forward(
            self.logits, self.targets
        )

        self.assertTrue(np.isfinite(result))

    def test_backward_shape(self):
        gradient = self.loss.backward(
            self.logits, self.targets
        )

        self.assertEqual(gradient.shape, (2, 3))

    def test_backward_is_finite(self):
        gradient = self.loss.backward(
            self.logits, self.targets
        )

        self.assertTrue(np.all(np.isfinite(gradient)))

    def test_invalid_logits(self):
        with self.assertRaises(ValueError):
            self.loss.forward(
                np.array([1.0, 2.0]),
                np.array([0])
            )

    def test_batch_mismatch(self):
        with self.assertRaises(ValueError):
            self.loss.forward(
                self.logits,
                np.array([0])
            )

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            self.loss.forward(
                self.logits,
                np.array([5, 1])
            )

    def test_empty_batch(self):
        with self.assertRaises(ValueError):
            self.loss.forward(
                np.empty((0, 3)),
                np.array([], dtype=int)
            )


if __name__ == "__main__":
    unittest.main()
