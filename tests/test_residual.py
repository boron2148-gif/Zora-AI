import unittest
import numpy as np

from ai.residual import ResidualConnection


class TestResidualConnection(unittest.TestCase):

    def setUp(self):
        self.layer = ResidualConnection()

    def test_output(self):
        x = np.array([[1.0, 2.0]])
        y = np.array([[3.0, 4.0]])

        result = self.layer.forward(x, y)

        np.testing.assert_array_equal(
            result, [[4.0, 6.0]]
        )

    def test_output_shape(self):
        x = np.random.randn(3, 8)
        y = np.random.randn(3, 8)

        result = self.layer.forward(x, y)

        self.assertEqual(result.shape, (3, 8))

    def test_shape_mismatch(self):
        x = np.ones((2, 3))
        y = np.ones((2, 4))

        with self.assertRaises(ValueError):
            self.layer.forward(x, y)

    def test_non_finite_input(self):
        x = np.array([[np.nan]])
        y = np.array([[1.0]])

        with self.assertRaises(ValueError):
            self.layer.forward(x, y)

    def test_non_finite_output(self):
        x = np.array([[1.0]])
        y = np.array([[np.inf]])

        with self.assertRaises(ValueError):
            self.layer.forward(x, y)


if __name__ == "__main__":
    unittest.main()
  
