import unittest
import numpy as np

from ai.positional_encoding import PositionalEncoding


class TestPositionalEncoding(unittest.TestCase):

    def setUp(self):
        self.encoding = PositionalEncoding(
            dimension=8,
            max_length=20
        )

    def test_encoding_shape(self):
        self.assertEqual(
            self.encoding.encoding.shape,
            (20, 8)
        )

    def test_forward_shape(self):
        embeddings = np.zeros((5, 8))
        result = self.encoding.forward(embeddings)

        self.assertEqual(result.shape, (5, 8))

    def test_forward_adds_encoding(self):
        embeddings = np.zeros((3, 8))
        result = self.encoding.forward(embeddings)

        np.testing.assert_array_equal(
            result,
            self.encoding.encoding[:3]
        )

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            PositionalEncoding(0)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            self.encoding.forward(np.zeros(8))


if __name__ == "__main__":
    unittest.main()
  
