
import unittest
import numpy as np

from ai.layer_norm import LayerNorm


class TestLayerNorm(unittest.TestCase):

    def setUp(self):
        self.layer = LayerNorm(dimension=8)

    def test_output_shape(self):
        inputs = np.random.randn(4, 8)
        output = self.layer.forward(inputs)

        self.assertEqual(output.shape, (4, 8))

    def test_normalized_mean(self):
        inputs = np.random.randn(4, 8)
        output = self.layer.forward(inputs)

        means = np.mean(output, axis=-1)

        np.testing.assert_allclose(
            means, np.zeros(4), atol=1e-5
        )

    def test_normalized_variance(self):
        inputs = np.random.randn(4, 8)
        output = self.layer.forward(inputs)

        variances = np.var(output, axis=-1)

        np.testing.assert_allclose(
            variances, np.ones(4), atol=1e-4
        )

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            self.layer.forward(np.random.randn(4, 10))


if __name__ == "__main__":
    unittest.main()
