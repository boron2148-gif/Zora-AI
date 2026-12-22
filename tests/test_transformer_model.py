
import unittest
import numpy as np

from ai.transformer_model import TransformerModel


class TestTransformerModel(unittest.TestCase):

    def setUp(self):
        self.model = TransformerModel(
            vocab_size=50,
            dimension=8,
            num_heads=2,
            hidden_size=16,
            num_layers=2,
            max_length=20,
            dropout_rate=0.1
        )

        self.source = np.array([1, 2, 3, 4])
        self.target = np.array([1, 5, 6])

    def test_output_shape(self):
        output = self.model.forward(
            self.source, self.target
        )
        self.assertEqual(output.shape, (3, 50))

    def test_output_is_finite(self):
        output = self.model.forward(
            self.source, self.target
        )
        self.assertTrue(np.all(np.isfinite(output)))

    def test_cached_encoder_matches_normal_forward(self):
        self.model.eval()
        encoded = self.model.encode_source(self.source)
        cached_output = self.model.forward(
            self.source, self.target, encoder_memory=encoded
        )
        normal_output = self.model.forward(self.source, self.target)
        np.testing.assert_allclose(cached_output, normal_output, rtol=1e-6, atol=1e-6)

    def test_cached_encoder_rejects_invalid_shape(self):
        with self.assertRaises(ValueError):
            self.model.forward(
                self.source, self.target,
                encoder_memory=np.zeros((2, 7))
            )

    def test_eval_mode(self):
        self.model.eval()

        output1 = self.model.forward(
            self.source, self.target
        )
        output2 = self.model.forward(
            self.source, self.target
        )

        np.testing.assert_allclose(output1, output2)

    def test_train_mode(self):
        self.model.eval()
        self.model.train()

        self.assertTrue(self.model.training)

    def test_empty_source(self):
        with self.assertRaises(ValueError):
            self.model.forward(
                np.array([], dtype=int), self.target
            )

    def test_empty_target(self):
        with self.assertRaises(ValueError):
            self.model.forward(
                self.source, np.array([], dtype=int)
            )

    def test_invalid_token(self):
        with self.assertRaises(ValueError):
            self.model.forward(
                np.array([100]), self.target
            )

    def test_invalid_num_heads(self):
        with self.assertRaises(ValueError):
            TransformerModel(
                vocab_size=50,
                dimension=8,
                num_heads=0
            )


if __name__ == "__main__":
    unittest.main()
