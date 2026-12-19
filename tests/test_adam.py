
import unittest
import numpy as np

from ai.adam import Adam


class TestAdam(unittest.TestCase):

    def setUp(self):
        self.optimizer = Adam(learning_rate=0.01)

        self.parameters = {
            "weight": np.array([1.0, 2.0])
        }

        self.gradients = {
            "weight": np.array([0.5, 1.0])
        }

    def test_parameter_update(self):
        original = self.parameters["weight"].copy()

        self.optimizer.step(
            self.parameters,
            self.gradients
        )

        self.assertFalse(
            np.array_equal(
                original,
                self.parameters["weight"]
            )
        )

    def test_step_counter(self):
        self.optimizer.step(
            self.parameters,
            self.gradients
        )

        self.assertEqual(self.optimizer.t, 1)

    def test_invalid_learning_rate(self):
        with self.assertRaises(ValueError):
            Adam(learning_rate=0)

    def test_shape_mismatch(self):
        gradients = {
            "weight": np.array([1.0])
        }

        with self.assertRaises(ValueError):
            self.optimizer.step(
                self.parameters,
                gradients
            )

    def test_invalid_gradient(self):
        gradients = {
            "weight": np.array([np.nan, 1.0])
        }

        with self.assertRaises(ValueError):
            self.optimizer.step(
                self.parameters,
                gradients
            )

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
