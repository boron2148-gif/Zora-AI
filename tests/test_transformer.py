
import unittest
from ai.transformer import SelfAttention


class TestSelfAttention(unittest.TestCase):

    def setUp(self):
        self.attention = SelfAttention(dimension=2)

    def test_output_shape(self):
        result = self.attention.forward(
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 1.0], [1.0, 3.0]]
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[0]), 2)

    def test_output_is_numeric(self):
        result = self.attention.forward(
            [[1.0, 0.0]],
            [[1.0, 0.0]],
            [[2.0, 3.0]]
        )

        self.assertAlmostEqual(result[0][0], 2.0)
        self.assertAlmostEqual(result[0][1], 3.0)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            self.attention.forward([], [], [])

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            SelfAttention(dimension=0)

    def test_key_value_mismatch(self):
        with self.assertRaises(ValueError):
            self.attention.forward(
                [[1.0, 0.0]],
                [[1.0, 0.0]],
                []
            )


if __name__ == "__main__":
    unittest.main()
