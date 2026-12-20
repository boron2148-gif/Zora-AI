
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

    def test_add_turn(self):
        self.memory.add_turn("Hello", "Hi!")
        self.assertEqual(len(self.memory), 1)

    def test_save_to_json(self):
        self.memory.add_turn("Hello", "Hi!")

        with self.file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        self.assertEqual(data[0]["user"], "Hello")
        self.assertEqual(data[0]["assistant"], "Hi!")

    def test_load_existing_history(self):
        self.memory.add_turn("Hello", "Hi!")

        new_memory = PersistentMemory(file_path=self.file_path)

        self.assertEqual(len(new_memory), 1)
        self.assertEqual(new_memory.get_history()[0]["user"], "Hello")

    def test_max_turns(self):
        memory = PersistentMemory(
            file_path=self.file_path,
            max_turns=3
        )

        for i in range(5):
            memory.add_turn(f"Question {i}", f"Answer {i}")

        self.assertEqual(len(memory), 3)
        self.assertEqual(
            memory.get_history()[0]["user"],
            "Question 2"
        )

    def test_clear(self):
        self.memory.add_turn("Hello", "Hi!")
        self.memory.clear()

        self.assertEqual(len(self.memory), 0)

        with self.file_path.open("r", encoding="utf-8") as file:
            self.assertEqual(json.load(file), [])

    def test_empty_message(self):
        self.memory.add_turn("", "Hello")
        self.assertEqual(len(self.memory), 0)

    def test_invalid_max_turns(self):
        with self.assertRaises(ValueError):
            PersistentMemory(
                file_path=self.file_path,
                max_turns=0
            )

    def test_invalid_message_type(self):
        with self.assertRaises(TypeError):
            self.memory.add_turn(123, "Hello")


if __name__ == "__main__":
    unittest.main()
