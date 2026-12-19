
import unittest
import numpy as np

from ai.dropout import Dropout


class TestDropout(unittest.TestCase):

    def test_output_shape(self):
        layer = Dropout(rate=0.5, seed=42)
        x = np.ones((10, 8))

        output = layer.forward(x)

        self.assertEqual(output.shape, x.shape)

    def test_eval_mode(self):
        layer = Dropout(rate=0.5)
        layer.eval()

        x = np.ones((5, 5))
        output = layer.forward(x)

        np.testing.assert_array_equal(output, x)

    def test_zero_dropout(self):
        layer = Dropout(rate=0)
        x = np.ones((3, 3))

        output = layer.forward(x)

        np.testing.assert_array_equal(output, x)

    def test_invalid_rate(self):
        with self.assertRaises(ValueError):
            Dropout(rate=1.0)

    def test_non_finite_input(self):
        layer = Dropout()
        x = np.array([[np.nan]])

        with self.assertRaises(ValueError):
            layer.forward(x)

    def test_training_mode(self):
        layer = Dropout()
        layer.eval()
        layer.train()

        self.assertTrue(layer.training)


if __name__ == "__main__":
    unittest.main()
