
import unittest
import numpy as np

from ai.transformer_model import TransformerModel
from ai.loss import CrossEntropyLoss
from ai.adam import Adam


class TestOptimizerIntegration(unittest.TestCase):

    def setUp(self):

        np.random.seed(42)

        self.model = TransformerModel(
            vocab_size=10,
            dimension=4,
            num_heads=2,
            hidden_size=8,
            num_layers=1,
            max_length=8,
            dropout_rate=0.0
        )

        self.loss = CrossEntropyLoss()

        self.optimizer = Adam(
            learning_rate=0.001
        )

        self.source_ids = np.array([1, 2, 3])
        self.target_ids = np.array([4, 5, 6])
        self.targets = np.array([5, 6, 7])

    def test_parameter_gradient_matching(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        gradient = self.loss.backward(
            logits,
            self.targets
        )

        self.model.backward(gradient)

        parameters = self.model.get_parameters()
        gradients = self.model.get_flat_gradients()

        self.assertEqual(
            set(parameters.keys()),
            set(gradients.keys())
        )

        for name in parameters:

            self.assertEqual(
                parameters[name].shape,
                gradients[name].shape,
                msg=f"Shape mismatch: {name}"
            )

    def test_adam_updates_parameters(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        gradient = self.loss.backward(
            logits,
            self.targets
        )

        self.model.backward(gradient)

        parameters = self.model.get_parameters()
        gradients = self.model.get_flat_gradients()

        original = {
            name: value.copy()
            for name, value in parameters.items()
        }

        self.optimizer.step(
            parameters,
            gradients
        )

        changed = False

        for name in parameters:

            self.assertTrue(
                np.all(np.isfinite(parameters[name]))
            )

            if not np.array_equal(
                original[name],
                parameters[name]
            ):
                changed = True

        self.assertTrue(
            changed,
            "Adam did not update any parameters"
        )

    def test_adam_step_counter(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        gradient = self.loss.backward(
            logits,
            self.targets
        )

        self.model.backward(gradient)

        self.optimizer.step(
            self.model.get_parameters(),
            self.model.get_flat_gradients()
        )

        self.assertEqual(self.optimizer.t, 1)

    def test_invalid_gradient_rejected(self):

        parameters = {
            "weight": np.ones((2, 2))
        }

        gradients = {
            "weight": np.full((2, 2), np.nan)
        }

        with self.assertRaises(ValueError):
            self.optimizer.step(parameters, gradients)


if __name__ == "__main__":
    unittest.main()
