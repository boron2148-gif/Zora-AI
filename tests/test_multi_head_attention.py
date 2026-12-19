
import unittest
import numpy as np

from ai.multi_head_attention import MultiHeadAttention


class TestMultiHeadAttention(unittest.TestCase):

    def setUp(self):
        self.attention = MultiHeadAttention(
            dimension=8,
            num_heads=2
        )

        self.inputs = np.random.randn(5, 8)

    def test_output_shape(self):
        output = self.attention.forward(self.inputs)

        self.assertEqual(output.shape, (5, 8))

    def test_output_is_finite(self):
        output = self.attention.forward(self.inputs)

        self.assertTrue(np.all(np.isfinite(output)))

    def test_single_token(self):
        inputs = np.random.randn(1, 8)

        output = self.attention.forward(inputs)

        self.assertEqual(output.shape, (1, 8))

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            MultiHeadAttention(7, 2)

    def test_invalid_heads(self):
        with self.assertRaises(ValueError):
            MultiHeadAttention(8, 0)

    def test_wrong_input_dimension(self):
        inputs = np.random.randn(5, 4)

        with self.assertRaises(ValueError):
            self.attention.forward(inputs)

    def test_empty_input(self):
        inputs = np.empty((0, 8))

        with self.assertRaises(ValueError):
            self.attention.forward(inputs)


if __name__ == "__main__":
    unittest.main()
