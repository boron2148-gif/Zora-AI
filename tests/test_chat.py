
import unittest

from ai.chat import ZoraAI


class TestZoraChat(unittest.TestCase):

    def setUp(self):
        self.ai = ZoraAI()

    def test_english_reply(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("Hello"),
            "Hello! Welcome to Zora AI."
        )

    def test_hindi_reply(self):
        self.ai.set_language("Hindi")
        self.assertEqual(
            self.ai.reply("Namaste"),
            "Namaste! Main Zora AI hoon."
        )

    def test_bodo_reply(self):
        self.ai.set_language("Bodo")
        self.assertEqual(
            self.ai.reply("Ang"),
            "I"
        )

    def test_empty_question(self):
        self.assertEqual(
            self.ai.reply(""),
            "Please enter a question."
        )

    def test_invalid_language(self):
        with self.assertRaises(ValueError):
            self.ai.set_language("French")


if __name__ == "__main__":
    unittest.main()
