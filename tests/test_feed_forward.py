
import unittest
import numpy as np

from ai.feed_forward import FeedForward


class TestFeedForward(unittest.TestCase):

    def setUp(self):
        self.model = FeedForward(
            dimension=8,
            hidden_dimension=16
        )

    def test_forward_shape(self):
        inputs = np.random.randn(5, 8)
        output = self.model.forward(inputs)

        self.assertEqual(output.shape, (5, 8))

    def test_single_input(self):
        inputs = np.random.randn(8)
        output = self.model.forward(inputs)

        self.assertEqual(output.shape, (8,))

    def test_output_is_finite(self):
        inputs = np.random.randn(5, 8)
        output = self.model.forward(inputs)

        self.assertTrue(np.all(np.isfinite(output)))

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            self.model.forward(np.random.randn(5, 10))


if __name__ == "__main__":
    unittest.main()
