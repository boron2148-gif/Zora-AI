import tempfile
import unittest
from pathlib import Path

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

    def test_greeting_matches_extra_spaces_and_punctuation(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("   HELLO!!!   "),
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

    def test_hindi_exact_answer_even_if_language_selector_is_not_set(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("कृत्रिम बुद्धिमत्ता क्या है?"),
            "कृत्रिम बुद्धिमत्ता (AI) कंप्यूटर विज्ञान का एक क्षेत्र है। इसमें ऐसे सिस्टम बनाए जाते हैं जो डेटा से सीख सकते हैं, भाषा समझ सकते हैं, पैटर्न पहचान सकते हैं और समस्याएँ हल करने में मदद कर सकते हैं।"
        )

    def test_bodo_exact_answer_even_if_language_selector_is_not_set(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("Ang mwsayw"),
            "I dance."
        )

    def test_user_name_exact_answer_even_if_language_selector_is_not_set(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("Mera naam kya hai?"),
            "Aapka naam Nayan Boro hai."
        )

    def test_learned_answer_is_used_by_reply(self):
        with tempfile.TemporaryDirectory() as directory:
            learning_path = Path(directory) / "learned_data.json"
            memory_path = Path(directory) / "chat_memory.json"
            ai = ZoraAI(
                learning_path=learning_path,
                memory_path=memory_path
            )

            ai.learn("What is Zora's new skill?", "It can learn new answers.")

            self.assertEqual(
                ai.reply("WHAT IS ZORA'S NEW SKILL!!!"),
                "It can learn new answers."
            )

    def test_learned_answer_persists_between_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            learning_path = Path(directory) / "learned_data.json"
            memory_path = Path(directory) / "chat_memory.json"

            first_ai = ZoraAI(
                learning_path=learning_path,
                memory_path=memory_path
            )
            first_ai.learn("Who taught Zora this fact?", "Nayan Boro")

            second_ai = ZoraAI(
                learning_path=learning_path,
                memory_path=memory_path
            )

            self.assertEqual(
                second_ai.reply("WHO TAUGHT ZORA THIS FACT???"),
                "Nayan Boro"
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
