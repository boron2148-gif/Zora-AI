
import unittest
import numpy as np

from ai.decoder import DecoderLayer


class TestDecoderLayer(unittest.TestCase):

    def setUp(self):
        self.decoder = DecoderLayer(
            dimension=8,
            num_heads=2,
            hidden_size=16,
            dropout_rate=0.1
        )

        self.inputs = np.random.randn(4, 8)
        self.encoder_output = np.random.randn(5, 8)

    def test_output_shape(self):
        output = self.decoder.forward(
            self.inputs, self.encoder_output
        )

        self.assertEqual(output.shape, (4, 8))

    def test_output_is_finite(self):
        output = self.decoder.forward(
            self.inputs, self.encoder_output
        )

        self.assertTrue(np.all(np.isfinite(output)))

    def test_eval_mode(self):
        self.decoder.eval()

        output1 = self.decoder.forward(
            self.inputs, self.encoder_output
        )

        output2 = self.decoder.forward(
            self.inputs, self.encoder_output
        )

        np.testing.assert_allclose(output1, output2)

    def test_train_mode(self):
        self.decoder.eval()
        self.decoder.train()

        self.assertTrue(self.decoder.dropout1.training)
        self.assertTrue(self.decoder.dropout2.training)
        self.assertTrue(self.decoder.dropout3.training)

    def test_empty_decoder_input(self):
        with self.assertRaises(ValueError):
            self.decoder.forward(
                np.empty((0, 8)),
                self.encoder_output
            )

    def test_empty_encoder_output(self):
        with self.assertRaises(ValueError):
            self.decoder.forward(
                self.inputs,
                np.empty((0, 8))
            )

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            self.decoder.forward(
                self.inputs,
                np.random.randn(5, 4)
            )

    def test_invalid_input_rank(self):
        with self.assertRaises(ValueError):
            self.decoder.forward(
                np.array([1, 2, 3]),
                self.encoder_output
            )


if __name__ == "__main__":
    unittest.main()
