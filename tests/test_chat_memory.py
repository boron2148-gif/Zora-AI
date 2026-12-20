
import unittest

from ai.chat import ZoraAI


class TestChatMemory(unittest.TestCase):

    def setUp(self):
        self.ai = ZoraAI()
        self.ai.clear_memory()

    def tearDown(self):
        self.ai.clear_memory()

    def test_reply_saves_memory(self):
        self.ai.reply("Hello")
        self.assertEqual(len(self.ai.memory), 1)

    def test_get_memory(self):
        self.ai.reply("Hello")

        history = self.ai.get_memory()

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["user"], "Hello")

    def test_get_context(self):
        self.ai.reply("Hello")

        context = self.ai.get_context()

        self.assertIn("User: Hello", context)

    def test_clear_memory(self):
        self.ai.reply("Hello")
        self.ai.clear_memory()

        self.assertEqual(len(self.ai.memory), 0)

    def test_empty_question_not_saved(self):
        self.ai.reply("")

        self.assertEqual(len(self.ai.memory), 0)


if __name__ == "__main__":
    unittest.main()
    
