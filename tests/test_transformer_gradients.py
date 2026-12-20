
import unittest
import numpy as np

from ai.transformer_model import TransformerModel
from ai.loss import CrossEntropyLoss


class TestTransformerGradients(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        self.model = TransformerModel(
            vocab_size=12,
            dimension=4,
            num_heads=2,
            hidden_size=8,
            num_layers=1,
            max_length=8,
            dropout_rate=0.0
        )

        self.loss = CrossEntropyLoss()

        self.source_ids = np.array([1, 2, 3])
        self.target_ids = np.array([4, 5, 6])
        self.targets = np.array([5, 6, 7])

    def test_output_gradient_shape(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        gradient = self.loss.backward(
            logits,
            self.targets
        )

        self.assertEqual(
            gradient.shape,
            (len(self.target_ids), self.model.vocab_size)
        )

    def test_output_weight_gradient(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        output = self.model._last_decoder_output.copy()

        gradient = self.loss.backward(
            logits,
            self.targets
        )

        self.model.backward(gradient)

        expected = output.T @ gradient

        np.testing.assert_allclose(
            self.model.gradients["output_weights"],
            expected,
            rtol=1e-7,
            atol=1e-7
        )

    def test_output_bias_gradient(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        gradient = self.loss.backward(
            logits,
            self.targets
        )

        self.model.backward(gradient)

        expected = np.sum(gradient, axis=0)

        np.testing.assert_allclose(
            self.model.gradients["output_bias"],
            expected,
            rtol=1e-7,
            atol=1e-7
        )

    def test_all_gradients_are_finite(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        gradient = self.loss.backward(
            logits,
            self.targets
        )

        gradients = self.model.backward(gradient)

        def check(value):

            if isinstance(value, dict):
                return all(check(v) for v in value.values())

            if isinstance(value, list):
                return all(check(v) for v in value)

            return np.all(np.isfinite(value))

        self.assertTrue(check(gradients))

    def test_embedding_gradients_exist(self):

        logits = self.model.forward(
            self.source_ids,
            self.target_ids
        )

        gradient = self.loss.backward(
            logits,
            self.targets
        )

        self.model.backward(gradient)

        self.assertIn(
            "weights",
            self.model.gradients["source_embedding"]
        )

        self.assertIn(
            "weights",
            self.model.gradients["target_embedding"]
        )


if __name__ == "__main__":
    unittest.main()
