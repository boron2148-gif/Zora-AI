
import unittest
import numpy as np

from ai.optimizer import SGD


class TestSGD(unittest.TestCase):

    def setUp(self):
        self.optimizer = SGD(learning_rate=0.1)

        self.parameters = {
            "weight": np.array([1.0, 2.0])
        }

        self.gradients = {
            "weight": np.array([0.5, 1.0])
        }

    def test_parameter_update(self):
        self.optimizer.step(
            self.parameters,
            self.gradients
        )

        np.testing.assert_allclose(
            self.parameters["weight"],
            np.array([0.95, 1.9])
        )

    def test_shape_mismatch(self):
        gradients = {
            "weight": np.array([1.0])
        }

        with self.assertRaises(ValueError):
            self.optimizer.step(
                self.parameters,
                gradients
            )

    def test_invalid_learning_rate(self):
        with self.assertRaises(ValueError):
            SGD(learning_rate=0)

    def test_parameter_gradient_keys(self):
        gradients = {
            "bias": np.array([1.0])
        }

        with self.assertRaises(ValueError):
            self.optimizer.step(
                self.parameters,
                gradients
            )


if __name__ == "__main__":
    unittest.main()
