
import json
import tempfile
import unittest
from pathlib import Path

from ai.persistent_memory import PersistentMemory


class TestPersistentMemory(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = Path(self.temp_dir.name) / "chat_memory.json"
        self.memory = PersistentMemory(file_path=self.file_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_empty_memory(self):
        self.assertEqual(self.memory.get_history(), [])
        self.assertEqual(len(self.memory), 0)

    def test_add_turn(self):
        self.memory.add_turn("Hello", "Hi")

        self.assertEqual(len(self.memory), 1)
        self.assertEqual(
            self.memory.get_history(),
            [{"user": "Hello", "assistant": "Hi"}]
        )

    def test_save_and_reload(self):
        self.memory.add_turn("Who are you?", "I am Zora.")

        new_memory = PersistentMemory(file_path=self.file_path)

        self.assertEqual(
            new_memory.get_history(),
            [{"user": "Who are you?", "assistant": "I am Zora."}]
        )

    def test_max_turns_limit(self):
        memory = PersistentMemory(
            file_path=self.file_path,
            max_turns=3
        )

        for i in range(5):
            memory.add_turn(f"Question {i}", f"Answer {i}")

        history = memory.get_history()

        self.assertEqual(len(history), 3)
        self.assertEqual(history[0]["user"], "Question 2")
        self.assertEqual(history[-1]["user"], "Question 4")

    def test_empty_messages_are_not_saved(self):
        self.memory.add_turn("", "Answer")
        self.memory.add_turn("Question", "   ")

        self.assertEqual(len(self.memory), 0)

    def test_messages_are_stripped(self):
        self.memory.add_turn("  Hello  ", "  Hi  ")

        self.assertEqual(
            self.memory.get_history(),
            [{"user": "Hello", "assistant": "Hi"}]
        )

    def test_invalid_user_message_type(self):
        with self.assertRaises(TypeError):
            self.memory.add_turn(123, "Answer")

    def test_invalid_assistant_message_type(self):
        with self.assertRaises(TypeError):
            self.memory.add_turn("Question", 123)

    def test_history_returns_copy(self):
        self.memory.add_turn("Hello", "Hi")

        history = self.memory.get_history()
        history.clear()

        self.assertEqual(len(self.memory), 1)

    def test_context_format(self):
        self.memory.add_turn("Hello", "Hi")

        self.assertEqual(
            self.memory.get_context(),
            "User: Hello\nZora: Hi"
        )

    def test_clear_memory(self):
        self.memory.add_turn("Hello", "Hi")
        self.memory.clear()

        self.assertEqual(self.memory.get_history(), [])
        self.assertEqual(len(self.memory), 0)

    def test_clear_persists_after_reload(self):
        self.memory.add_turn("Hello", "Hi")
        self.memory.clear()

        new_memory = PersistentMemory(file_path=self.file_path)

        self.assertEqual(new_memory.get_history(), [])

    def test_invalid_max_turns(self):
        with self.assertRaises(ValueError):
            PersistentMemory(
                file_path=self.file_path,
                max_turns=0
            )

    def test_boolean_max_turns_rejected(self):
        with self.assertRaises(ValueError):
            PersistentMemory(
                file_path=self.file_path,
                max_turns=True
            )

    def test_corrupted_json(self):
        self.file_path.write_text("{invalid json", encoding="utf-8")

        memory = PersistentMemory(file_path=self.file_path)

        self.assertEqual(memory.get_history(), [])

    def test_invalid_records_are_filtered(self):
        data = [
            {"user": "Hello", "assistant": "Hi"},
            {"user": 123, "assistant": "Invalid"},
            "invalid record",
            {"user": "Question", "assistant": "Answer"}
        ]

        self.file_path.write_text(
            json.dumps(data),
            encoding="utf-8"
        )

        memory = PersistentMemory(file_path=self.file_path)

        self.assertEqual(len(memory), 2)

    def test_non_list_json(self):
        self.file_path.write_text(
            json.dumps({"user": "Hello"}),
            encoding="utf-8"
        )

        memory = PersistentMemory(file_path=self.file_path)

        self.assertEqual(memory.get_history(), [])


if __name__ == "__main__":
    unittest.main()
