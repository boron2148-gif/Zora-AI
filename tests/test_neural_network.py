
import random
import unittest

from ai.neural_network import NeuralNetwork


class TestNeuralNetwork(unittest.TestCase):

    def setUp(self):
        random.seed(42)
        self.model = NeuralNetwork(
            input_size=2,
            hidden_size=4,
            output_size=1
        )

    def test_forward_output(self):
        output = self.model.predict([1, 0])

        self.assertEqual(len(output), 1)
        self.assertTrue(0 <= output[0] <= 1)

    def test_training_updates_weights(self):
        old_weights = [
            row[:] for row in self.model.weights1
        ]

        self.model.train([1, 0], [1])

        self.assertNotEqual(
            old_weights,
            self.model.weights1
        )

    def test_training_reduces_error(self):
        inputs = [1, 0]
        target = [1]

        initial_loss = (
            target[0] - self.model.predict(inputs)[0]
        ) ** 2

        for _ in range(500):
            self.model.train(inputs, target)

        final_loss = (
            target[0] - self.model.predict(inputs)[0]
        ) ** 2

        self.assertLess(final_loss, initial_loss)


if __name__ == "__main__":
    unittest.main()
