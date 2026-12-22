
import tempfile
import unittest
from pathlib import Path

from ai.learning import LearningSystem


class TestLearningSystem(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = Path(self.temp_dir.name) / "learned_data.json"
        self.ai = LearningSystem(file_path=self.file_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_learn_question(self):
        self.ai.learn("What is AI?", "Artificial Intelligence")
        self.assertEqual(
            self.ai.get_answer("What is AI?"),
            "Artificial Intelligence"
        )

    def test_case_insensitive_question(self):
        self.ai.learn("Hello", "Hi")
        self.assertEqual(self.ai.get_answer("HELLO"), "Hi")

    def test_persistent_learning(self):
        self.ai.learn("Who created Zora?", "Nayan Boro")

        new_ai = LearningSystem(file_path=self.file_path)

        self.assertEqual(
            new_ai.get_answer("Who created Zora?"),
            "Nayan Boro"
        )

    def test_question_lookup_ignores_case_and_punctuation(self):
        self.ai.learn("What is AI?", "Artificial Intelligence")

        self.assertEqual(
            self.ai.get_answer("  WHAT IS AI!!!  "),
            "Artificial Intelligence"
        )

    def test_question_lookup_normalizes_extra_spaces(self):
        self.ai.learn("Who created Zora?", "Nayan Boro")

        self.assertEqual(
            self.ai.get_answer("Who   created   Zora"),
            "Nayan Boro"
        )

    def test_forget_ignores_punctuation(self):
        self.ai.learn("What is AI?", "Artificial Intelligence")

        self.assertTrue(self.ai.forget("WHAT IS AI!!!"))
        self.assertIsNone(self.ai.get_answer("What is AI?"))

    def test_duplicate_question_updates_answer(self):
        self.ai.learn("Hello", "Hi")
        self.ai.learn("Hello", "Hello again")

        self.assertEqual(
            self.ai.get_answer("Hello"),
            "Hello again"
        )

    def test_forget_question(self):
        self.ai.learn("Hello", "Hi")

        self.assertTrue(self.ai.forget("Hello"))
        self.assertIsNone(self.ai.get_answer("Hello"))

    def test_forget_missing_question(self):
        self.assertFalse(self.ai.forget("Unknown"))

    def test_empty_question_rejected(self):
        with self.assertRaises(ValueError):
            self.ai.learn("   ", "Answer")

    def test_empty_answer_rejected(self):
        with self.assertRaises(ValueError):
            self.ai.learn("Question", "   ")

    def test_invalid_question_type(self):
        with self.assertRaises(TypeError):
            self.ai.learn(123, "Answer")

    def test_invalid_answer_type(self):
        with self.assertRaises(TypeError):
            self.ai.learn("Question", 123)

    def test_get_all_knowledge(self):
        self.ai.learn("Hello", "Hi")

        knowledge = self.ai.get_all_knowledge()

        self.assertEqual(knowledge, {"hello": "Hi"})

    def test_clear_knowledge(self):
        self.ai.learn("Hello", "Hi")

        self.ai.clear()

        self.assertEqual(len(self.ai), 0)

    def test_length(self):
        self.ai.learn("Hello", "Hi")
        self.ai.learn("Bye", "Goodbye")

        self.assertEqual(len(self.ai), 2)


if __name__ == "__main__":
    unittest.main()
