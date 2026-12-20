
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
            "Ang mwsayw",
            "नमस्ते ज़ोरा",
            "Jwbwr mwjang",
            "Hello, Zora!"
        ])

    def test_encode_decode(self):
        text = "Hello Zora"
        tokens = self.tokenizer.encode(text)

        self.assertEqual(
            self.tokenizer.decode(tokens),
            text.lower()
        )

    def test_punctuation_handling(self):
        text = "Hello, Zora!"
        tokens = self.tokenizer.encode(text)

        self.assertEqual(
            self.tokenizer.decode(tokens),
            "hello, zora!"
        )

    def test_punctuation_tokenization(self):
        tokens = self.tokenizer.tokenize("Hello, world!")

        self.assertEqual(
            tokens,
            ["hello", ",", "world", "!"]
        )

    def test_hindi_unicode(self):
        text = "नमस्ते ज़ोरा"
        tokens = self.tokenizer.encode(text)

        self.assertEqual(
            self.tokenizer.decode(tokens),
            text
        )

    def test_bodo_text(self):
        text = "Jwbwr mwjang"
        tokens = self.tokenizer.encode(text)

        self.assertEqual(
            self.tokenizer.decode(tokens),
            text.lower()
        )

    def test_unicode_normalization(self):
        normalized = self.tokenizer.normalize("ＨＥＬＬＯ")
        self.assertEqual(normalized, "hello")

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

    def test_special_tokens(self):
        self.assertEqual(self.tokenizer.vocabulary["<pad>"], 0)
        self.assertEqual(self.tokenizer.vocabulary["<unk>"], 1)
        self.assertEqual(self.tokenizer.vocabulary["<bos>"], 2)
        self.assertEqual(self.tokenizer.vocabulary["<eos>"], 3)

    def test_add_special_tokens(self):
        tokens = self.tokenizer.encode(
            "Hello Zora",
            add_special_tokens=True
        )

        self.assertEqual(tokens[0], 2)
        self.assertEqual(tokens[-1], 3)

    def test_decode_ignores_special_tokens(self):
        tokens = [2, 4, 3]
        decoded = self.tokenizer.decode(tokens)

        self.assertNotIn("<bos>", decoded)
        self.assertNotIn("<eos>", decoded)

    def test_empty_text(self):
        self.assertEqual(self.tokenizer.encode(""), [])
        self.assertEqual(self.tokenizer.decode([]), "")

    def test_invalid_vocabulary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bad.json")

            with open(path, "w", encoding="utf-8") as file:
                file.write('{"hello": 0}')

            with self.assertRaises(ValueError):
                Tokenizer().load(path)


if __name__ == "__main__":
    unittest.main()
    
