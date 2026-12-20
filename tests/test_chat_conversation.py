
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from ai.chat import ZoraAI


class TestZoraConversation(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        memory_path = Path(self.temp_dir.name) / "memory.json"
        self.ai = ZoraAI(memory_path=memory_path)
        self.generator = Mock()

    def tearDown(self):
        self.temp_dir.cleanup()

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

    def test_transformer_generates_response(self):
        self.generator.generate.return_value = "Generated answer"
        self.ai.set_generator(self.generator)

        answer = self.ai.reply("Unknown question xyz")

        self.assertEqual(answer, "Generated answer")
        self.generator.generate.assert_called_once()

    def test_transformer_receives_context(self):
        self.ai.reply("Hello")

        self.generator.generate.return_value = "Contextual answer"
        self.ai.set_generator(self.generator)

        self.ai.reply("Unknown question xyz")

        prompt = self.generator.generate.call_args[0][0]
        self.assertIn("Hello", prompt)
        self.assertIn("Unknown question xyz", prompt)

    def test_transformer_failure_uses_fallback(self):
        self.generator.generate.side_effect = RuntimeError(
            "Model unavailable"
        )
        self.ai.set_generator(self.generator)

        answer = self.ai.reply("Unknown question xyz")

        self.assertEqual(
            answer,
            "I am still learning. Please teach me!"
        )

    def test_dataset_reply_has_priority(self):
        self.ai.set_generator(self.generator)

        answer = self.ai.reply("Hello")

        self.assertEqual(answer, "Hello! Welcome to Zora AI.")
        self.generator.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
    
