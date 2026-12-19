
import unittest

from ai.language_model import ZoraLanguageModel


class TestLanguageModel(unittest.TestCase):

    def setUp(self):
        self.model = ZoraLanguageModel(order=2)

        self.model.train([
            "hello welcome to zora",
            "hello welcome to zora",
            "zora ai is learning"
        ])

    def test_training(self):
        self.assertGreater(len(self.model.model), 0)

    def test_prediction(self):
        self.assertEqual(
            self.model.predict_next("hello welcome"),
            "to"
        )

    def test_generation(self):
        result = self.model.generate("hello welcome")
        self.assertTrue(result.startswith("hello welcome"))

    def test_empty_prompt(self):
        result = self.model.generate("")
        self.assertIsInstance(result, str)

    def test_invalid_order(self):
        with self.assertRaises(ValueError):
            ZoraLanguageModel(order=0)


if __name__ == "__main__":
    unittest.main()
