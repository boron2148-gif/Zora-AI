import unittest
from unittest.mock import Mock

from ai.context_manager import ContextManager


class TestContextManager(unittest.TestCase):

    def setUp(self):
        self.memory = Mock()
        self.memory.get_history.return_value = []
        self.ai_context = ContextManager(
            memory=self.memory,
            max_context_turns=5,
            max_context_chars=12000
        )

    def test_empty_history(self):
        self.assertEqual(self.ai_context.build_context(), "")

    def test_recent_five_turns(self):
        self.memory.get_history.return_value = [
            {"user": f"Question {i}", "assistant": f"Answer {i}"}
            for i in range(10)
        ]

        result = self.ai_context.build_context()

        self.assertIn("Question 5", result)
        self.assertIn("Answer 9", result)
        self.assertNotIn("Question 4", result)

    def test_context_format(self):
        self.memory.get_history.return_value = [
            {"user": "Hello", "assistant": "Hi"}
        ]

        result = self.ai_context.build_context()

        self.assertIn("User: Hello", result)
        self.assertIn("Zora: Hi", result)

    def test_character_limit(self):
        self.ai_context = ContextManager(
            memory=self.memory,
            max_context_turns=5,
            max_context_chars=50
        )
        self.memory.get_history.return_value = [
            {"user": "A" * 100, "assistant": "B" * 100}
        ]

        result = self.ai_context.build_context()

        self.assertLessEqual(len(result), 50)

    def test_add_current_message(self):
        result = self.ai_context.add_current_message("Hello Zora")

        self.assertEqual(result, "User: Hello Zora")

    def test_add_message_with_history(self):
        self.memory.get_history.return_value = [
            {"user": "Hello", "assistant": "Hi"}
        ]

        result = self.ai_context.add_current_message("How are you?")

        self.assertIn("User: Hello", result)
        self.assertIn("Zora: Hi", result)
        self.assertIn("User: How are you?", result)

    def test_empty_message_rejected(self):
        with self.assertRaises(ValueError):
            self.ai_context.add_current_message("")

    def test_whitespace_message_rejected(self):
        with self.assertRaises(ValueError):
            self.ai_context.add_current_message("   ")

    def test_clear_context(self):
        self.ai_context.clear_context()
        self.memory.clear.assert_called_once()

    def test_context_size(self):
        self.memory.get_history.return_value = [
            {"user": "Q1", "assistant": "A1"},
            {"user": "Q2", "assistant": "A2"}
        ]

        self.assertEqual(self.ai_context.get_context_size(), 2)

    def test_context_character_count(self):
        self.memory.get_history.return_value = [
            {"user": "Hello", "assistant": "Hi"}
        ]

        self.assertEqual(
            self.ai_context.get_context_char_count(),
            len("User: Hello\nZora: Hi")
        )

    def test_invalid_max_context_turns(self):
        with self.assertRaises(ValueError):
            ContextManager(self.memory, max_context_turns=0)

    def test_invalid_max_context_chars(self):
        with self.assertRaises(ValueError):
            ContextManager(self.memory, max_context_chars=0)


if __name__ == "__main__":
    unittest.main()
