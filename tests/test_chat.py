import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from ai.chat import ZoraAI


class TestZoraChat(unittest.TestCase):

    def setUp(self):
        self.ai = ZoraAI()


    def test_default_storage_uses_configured_data_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("ai.chat.DATA_DIR", Path(directory)):
                ai = ZoraAI()

            self.assertEqual(
                ai.learning.file_path,
                Path(directory) / "learned_data.json"
            )
            self.assertEqual(
                ai.memory.file_path,
                Path(directory) / "chat_memory.json"
            )

    def test_english_reply(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("Hello"),
            "Hello! Welcome to Zora AI."
        )

    def test_gravity_question_returns_gravity_knowledge(self):
        self.ai.set_language("English")
        answer = self.ai.reply("What is gravity?")
        self.assertIn("force of attraction", answer)
        self.assertIn("Earth's gravity", answer)


    def test_atom_and_molecule_question_returns_relevant_answer(self):
        self.ai.set_language("English")
        answer = self.ai.reply(
            "What is the difference between an atom and a molecule?"
        )
        self.assertIn("basic unit of a chemical element", answer)
        self.assertIn("two or more atoms", answer)
        self.assertNotIn("Machine learning", answer)

    def test_dna_question_returns_a_relevant_answer(self):
        self.ai.set_language("English")
        answer = self.ai.reply("What is DNA and what does it do?")
        self.assertIn("stores genetic instructions", answer)
        self.assertIn("grow, develop and function", answer)
        self.assertNotIn("triangle", answer.casefold())

    def test_explain_artificial_intelligence_uses_local_knowledge(self):
        self.ai.set_language("English")
        answer = self.ai.reply("Explain artificial intelligence.")
        self.assertIn("science of creating computer systems", answer)
        self.assertIn("learn from data", answer)
        self.assertNotIn("Search source:", answer)

    def test_english_user_name_uses_known_creator_name(self):
        self.ai.set_language("English")
        self.assertEqual(
            self.ai.reply("What is my name?"),
            "Your name is Nayan Boro."
        )

    def test_zora_ai_purpose_question_returns_relevant_answer(self):
        self.ai.set_language("English")
        answer = self.ai.reply("What is the purpose of Zora AI?")
        self.assertIn("answer questions", answer)
        self.assertIn("support learning", answer)
        self.assertNotIn("synonym", answer.casefold())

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

    def test_previous_conversation_is_in_generator_prompt(self):
        class RecordingGenerator:
            def __init__(self):
                self.prompts = []

            def generate(self, prompt):
                self.prompts.append(prompt)
                return "Generated response."

        with tempfile.TemporaryDirectory() as directory:
            generator = RecordingGenerator()
            ai = ZoraAI(
                generator=generator,
                learning_path=Path(directory) / "learned_data.json",
                memory_path=Path(directory) / "chat_memory.json"
            )

            ai.reply("Tell me an unusual fact.")
            ai.reply("Can you explain that more?")

            self.assertEqual(len(generator.prompts), 2)
            self.assertIn("User: Tell me an unusual fact.", generator.prompts[1])
            self.assertIn("Zora: Generated response.", generator.prompts[1])
            self.assertIn("User: Can you explain that more?", generator.prompts[1])

    def test_fragmentary_generator_output_is_rejected(self):
        class FragmentGenerator:
            def generate(self, prompt):
                return "who"

        with tempfile.TemporaryDirectory() as directory:
            ai = ZoraAI(
                generator=FragmentGenerator(),
                learning_path=Path(directory) / "learned_data.json",
                memory_path=Path(directory) / "chat_memory.json"
            )

            self.assertEqual(
                ai.reply("Tell me an unusual fact."),
                "I am still learning. Please teach me!"
            )

    def test_valid_multiword_generator_output_is_kept(self):
        class ValidGenerator:
            def generate(self, prompt):
                return "Generated response."

        with tempfile.TemporaryDirectory() as directory:
            ai = ZoraAI(
                generator=ValidGenerator(),
                learning_path=Path(directory) / "learned_data.json",
                memory_path=Path(directory) / "chat_memory.json"
            )

            self.assertEqual(
                ai.reply("Tell me an unusual fact."),
                "Generated response."
            )

    def test_context_recalls_name_from_previous_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            ai = ZoraAI(
                learning_path=Path(directory) / "learned_data.json",
                memory_path=Path(directory) / "chat_memory.json"
            )

            self.assertEqual(
                ai.reply("My name is Nayan"),
                "Nice to meet you, Nayan!"
            )
            self.assertEqual(
                ai.reply("What is my name?"),
                "Your name is Nayan."
            )

    def test_context_recalls_favourite_project_from_previous_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            ai = ZoraAI(
                learning_path=Path(directory) / "learned_data.json",
                memory_path=Path(directory) / "chat_memory.json"
            )

            ai.reply("My favourite project is Zora AI")
            self.assertEqual(
                ai.reply("What is my favourite project?"),
                "Your favourite project is Zora AI."
            )

    def test_context_does_not_guess_unknown_personal_facts(self):
        with tempfile.TemporaryDirectory() as directory:
            ai = ZoraAI(
                learning_path=Path(directory) / "learned_data.json",
                memory_path=Path(directory) / "chat_memory.json"
            )

            self.assertIsNone(
                ai._get_contextual_answer("What is my name?")
            )


    def test_personal_facts_persist_between_ai_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            learning_path = Path(directory) / "learned_data.json"
            memory_path = Path(directory) / "chat_memory.json"

            first_ai = ZoraAI(
                learning_path=learning_path,
                memory_path=memory_path
            )
            self.assertEqual(
                first_ai.reply("My favourite project is Zora AI"),
                "I'll remember that your favourite project is Zora AI."
            )

            second_ai = ZoraAI(
                learning_path=learning_path,
                memory_path=memory_path
            )
            self.assertEqual(
                second_ai.reply("What is my favourite project?"),
                "Your favourite project is Zora AI."
            )

    def test_personal_memory_supports_other_explicit_facts(self):
        with tempfile.TemporaryDirectory() as directory:
            ai = ZoraAI(
                learning_path=Path(directory) / "learned_data.json",
                memory_path=Path(directory) / "chat_memory.json"
            )
            self.assertEqual(
                ai.reply("My favourite colour is blue"),
                "I'll remember that your favourite colour is blue."
            )
            self.assertEqual(
                ai.reply("What is my favourite colour?"),
                "Your favourite colour is blue."
            )

    def test_personal_fact_can_be_forgotten(self):
        with tempfile.TemporaryDirectory() as directory:
            ai = ZoraAI(
                learning_path=Path(directory) / "learned_data.json",
                memory_path=Path(directory) / "chat_memory.json"
            )
            ai.reply("My hobby is drawing")
            self.assertTrue(ai.forget_personal_fact("hobby"))
            self.assertIsNone(
                ai.personal_memory.recall_question("What is my hobby?")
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
