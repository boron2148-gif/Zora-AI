
import tempfile
import unittest
from pathlib import Path

from ai.context_manager import ContextManager
from ai.persistent_memory import PersistentMemory


class TestContextManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = Path(self.temp_dir.name) / "chat_memory.json"

        self.memory = PersistentMemory(
            file_path=self.file_path
        )

        self.context = ContextManager(self.memory)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_empty_context(self):
        self.assertEqual(self.context.build_context(), "")

    def test_build_context(self):
        self.memory.add_turn("Hello", "Hi!")

        result = self.context.build_context()

        self.assertIn("User: Hello", result)
        self.assertIn("Zora: Hi!", result)

    def test_recent_history_limit(self):
        for i in range(7):
            self.memory.add_turn(f"Question {i}", f"Answer {i}")

        history = self.context.get_recent_history()

        self.assertEqual(len(history), 5)
        self.assertEqual(history[0]["user"], "Question 2")

    def test_add_current_message(self):
        result = self.context.add_current_message("How are you?")

        self.assertIn("User: How are you?", result)

    def test_add_current_message_with_history(self):
        self.memory.add_turn("Hello", "Hi!")

        result = self.context.add_current_message("How are you?")

        self.assertIn("User: Hello", result)
        self.assertIn("User: How are you?", result)

    def test_clear_context(self):
        self.memory.add_turn("Hello", "Hi!")
        self.context.clear_context()

        self.assertEqual(self.context.build_context(), "")

    def test_context_size(self):
        self.memory.add_turn("Hello", "Hi!")

        self.assertEqual(self.context.get_context_size(), 1)

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            ContextManager(self.memory, max_context_turns=0)

    def test_invalid_memory(self):
        with self.assertRaises(TypeError):
            ContextManager(None)


if __name__ == "__main__":
    unittest.main()
    
