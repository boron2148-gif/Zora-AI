
import unittest

from ai.chat import ZoraAI


class TestZoraConversation(unittest.TestCase):

    def setUp(self):
        self.ai = ZoraAI()

    def test_english_conversation(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("Hello"),
            "Hello! Welcome to Zora AI."
        )

    def test_hindi_conversation(self):
        self.ai.set_language("Hindi")
        self.assertEqual(
            self.ai.reply("Namaste"),
            "Namaste! Main Zora AI hoon."
        )

    def test_bodo_conversation(self):
        self.ai.set_language("Bodo")
        self.assertEqual(
            self.ai.reply("Ang mwsayw"),
            "I dance."
        )

    def test_partial_question(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("Hello there"),
            "Hello! Welcome to Zora AI."
        )

    def test_unknown_question(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("Unknown question xyz"),
            "I am still learning. Please teach me!"
        )

    def test_empty_question(self):
        self.assertEqual(
            self.ai.reply("   "),
            "Please enter a question."
        )

    def test_invalid_language(self):
        with self.assertRaises(ValueError):
            self.ai.set_language("French")


if __name__ == "__main__":
    unittest.main()
