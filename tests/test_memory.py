
import unittest

from ai.memory import ConversationMemory


class TestConversationMemory(unittest.TestCase):

    def setUp(self):
        self.memory = ConversationMemory(max_turns=10)

    def test_add_turn(self):
        self.memory.add_turn("Hello", "Hi!")
        self.assertEqual(len(self.memory), 1)

    def test_get_history(self):
        self.memory.add_turn("Hello", "Hi!")
        history = self.memory.get_history()

        self.assertEqual(history[0]["user"], "Hello")
        self.assertEqual(history[0]["assistant"], "Hi!")

    def test_get_context(self):
        self.memory.add_turn("Hello", "Hi!")

        context = self.memory.get_context()

        self.assertIn("User: Hello", context)
        self.assertIn("Zora: Hi!", context)

    def test_max_turns(self):
        for i in range(15):
            self.memory.add_turn(f"Question {i}", f"Answer {i}")

        self.assertEqual(len(self.memory), 10)
        self.assertEqual(
            self.memory.get_history()[0]["user"],
            "Question 5"
        )

    def test_clear(self):
        self.memory.add_turn("Hello", "Hi!")
        self.memory.clear()

        self.assertEqual(len(self.memory), 0)

    def test_empty_message(self):
        self.memory.add_turn("", "Hi!")
        self.assertEqual(len(self.memory), 0)

    def test_invalid_max_turns(self):
        with self.assertRaises(ValueError):
            ConversationMemory(max_turns=0)


if __name__ == "__main__":
    unittest.main()
