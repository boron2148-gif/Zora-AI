
import unittest
import numpy as np

from ai.encoder import EncoderLayer


class TestEncoderLayer(unittest.TestCase):

    def setUp(self):
        self.encoder = EncoderLayer(
            dimension=8,
            num_heads=2,
            hidden_size=16,
            dropout_rate=0.1
        )

        self.inputs = np.random.randn(5, 8)

    def test_output_shape(self):
        output = self.encoder.forward(self.inputs)
        self.assertEqual(output.shape, (5, 8))

    def test_output_is_finite(self):
        output = self.encoder.forward(self.inputs)
        self.assertTrue(np.all(np.isfinite(output)))

    def test_eval_mode(self):
        self.encoder.eval()
        output1 = self.encoder.forward(self.inputs)
        output2 = self.encoder.forward(self.inputs)

        np.testing.assert_allclose(output1, output2)

    def test_train_mode(self):
        self.encoder.eval()
        self.encoder.train()

        self.assertTrue(self.encoder.dropout1.training)
        self.assertTrue(self.encoder.dropout2.training)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            self.encoder.forward(np.empty((0, 8)))

    def test_invalid_input_dimension(self):
        with self.assertRaises(ValueError):
            self.encoder.forward(np.random.randn(5, 4))

    def test_wrong_input_rank(self):
        with self.assertRaises(ValueError):
            self.encoder.forward(np.array([1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
