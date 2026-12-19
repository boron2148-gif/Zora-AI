
import unittest
import numpy as np

from ai.embeddings import Embedding


class TestEmbedding(unittest.TestCase):

    def setUp(self):
        self.embedding = Embedding(
            vocab_size=100,
            dimension=16
        )

    def test_weight_shape(self):
        self.assertEqual(
            self.embedding.weights.shape,
            (100, 16)
        )

    def test_forward_shape(self):
        result = self.embedding.forward([1, 2, 3])

        self.assertEqual(result.shape, (3, 16))

    def test_get_vector_shape(self):
        result = self.embedding.get_vector(5)

        self.assertEqual(result.shape, (16,))

    def test_invalid_token(self):
        with self.assertRaises(ValueError):
            self.embedding.forward([101])

    def test_invalid_vector_id(self):
        with self.assertRaises(IndexError):
            self.embedding.get_vector(100)


if __name__ == "__main__":
    unittest.main()
