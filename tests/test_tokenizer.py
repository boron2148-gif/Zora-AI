
import os
import tempfile
import unittest

from ai.tokenizer import Tokenizer


class TestTokenizer(unittest.TestCase):

    def setUp(self):
        self.tokenizer = Tokenizer()
        self.tokenizer.build_vocabulary([
            "Hello Zora AI",
            "Namaste Zora",
            "Ang mwsayw"
        ])

    def test_encode_decode(self):
        text = "Hello Zora"
        tokens = self.tokenizer.encode(text)

        self.assertEqual(
            self.tokenizer.decode(tokens),
            text.lower()
        )

    def test_unknown_word(self):
        tokens = self.tokenizer.encode("unknownword")
        self.assertEqual(tokens, [1])

    def test_save_and_load(self):

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "vocabulary.json")

            self.tokenizer.save(path)

            new_tokenizer = Tokenizer()
            new_tokenizer.load(path)

            self.assertEqual(
                new_tokenizer.vocabulary,
                self.tokenizer.vocabulary
            )


if __name__ == "__main__":
    unittest.main()
