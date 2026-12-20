
import unittest
import numpy as np

from ai.transformer_model import TransformerModel
from ai.loss import CrossEntropyLoss


class TestFiniteDifference(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        self.model = TransformerModel(
            vocab_size=8,
            dimension=4,
            num_heads=2,
            hidden_size=8,
            num_layers=1,
            max_length=8,
            dropout_rate=0.0
        )

        self.loss = CrossEntropyLoss()

        self.source_ids = np.array([1, 2])
        self.target_ids = np.array([3, 4])
        self.targets = np.array([4, 5])

        self.epsilon = 1e-5

    def calculate_loss(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        return self.loss.forward(
            logits,
            self.targets
        )

    def test_output_weight_gradient(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        output = self.model._last_decoder_output.copy()

        grad = self.loss.backward(
            logits,
            self.targets
        )

        self.model.backward(grad)

        analytical = self.model.gradients[
            "output_weights"
        ]

        numerical = np.zeros_like(
            self.model.output_weights
        )

        for index in np.ndindex(numerical.shape):

            original = self.model.output_weights[index]

            self.model.output_weights[index] = (
                original + self.epsilon
            )
            loss_plus = self.calculate_loss()

            self.model.output_weights[index] = (
                original - self.epsilon
            )
            loss_minus = self.calculate_loss()

            self.model.output_weights[index] = original

            numerical[index] = (
                loss_plus - loss_minus
            ) / (2 * self.epsilon)

        np.testing.assert_allclose(
            analytical,
            numerical,
            rtol=1e-4,
            atol=1e-5
        )

    def test_output_bias_gradient(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        grad = self.loss.backward(
            logits,
            self.targets
        )

        self.model.backward(grad)

        analytical = self.model.gradients[
            "output_bias"
        ]

        numerical = np.zeros_like(
            self.model.output_bias
        )

        for index in range(len(numerical)):

            original = self.model.output_bias[index]

            self.model.output_bias[index] = (
                original + self.epsilon
            )
            loss_plus = self.calculate_loss()

            self.model.output_bias[index] = (
                original - self.epsilon
            )
            loss_minus = self.calculate_loss()

            self.model.output_bias[index] = original

            numerical[index] = (
                loss_plus - loss_minus
            ) / (2 * self.epsilon)

        np.testing.assert_allclose(
            analytical,
            numerical,
            rtol=1e-4,
            atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
