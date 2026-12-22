import unittest

from ai.dataset import load_data, prepare_tokenizer


class TestZoraDataset(unittest.TestCase):

    def test_dataset_loads(self):
        data = load_data()
        self.assertGreater(len(data), 0)

    def test_required_languages(self):
        data = load_data()
        languages = {item["language"] for item in data}
        self.assertTrue(
            {"English", "Hindi", "Bodo"}.issubset(languages)
        )

    def test_english_word_bank_is_included_in_vocabulary(self):
        data = load_data()
        tokenizer = prepare_tokenizer(data)
        self.assertIn("beautiful", tokenizer.vocabulary)
        self.assertIn("computer", tokenizer.vocabulary)
        self.assertIn("knowledge", tokenizer.vocabulary)

    def test_required_fields(self):
        data = load_data()
        for item in data:
            self.assertIn("question", item)
            self.assertIn("answer", item)
            self.assertTrue(item["question"])
            self.assertTrue(item["answer"])


if __name__ == "__main__":
    unittest.main()
