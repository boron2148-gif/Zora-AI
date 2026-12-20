
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from ai.chat import ZoraAI


class TestChatLearning(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.ai = ZoraAI(
            memory_path=Path(self.temp_dir.name) / "memory.json",
            learning_path=Path(self.temp_dir.name) / "learned.json"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_learn_and_reply(self):
        self.ai.learn("What is Zora?", "Zora is an AI project.")

        self.assertEqual(
            self.ai.reply("What is Zora?"),
            "Zora is an AI project."
        )

    def test_learned_answer_survives_restart(self):
        self.ai.learn("Who created Zora?", "Nayan Boro")

        new_ai = ZoraAI(
            memory_path=Path(self.temp_dir.name) / "memory2.json",
            learning_path=Path(self.temp_dir.name) / "learned.json"
        )

        self.assertEqual(
            new_ai.reply("Who created Zora?"),
            "Nayan Boro"
        )

    def test_dataset_has_priority(self):
        self.ai.learn("Hello", "Learned hello")

        self.assertEqual(
            self.ai.reply("Hello"),
            "Hello! Welcome to Zora AI."
        )

    def test_transformer_used_when_not_learned(self):
        generator = Mock()
        generator.generate.return_value = "Generated answer"

        self.ai.set_generator(generator)

        self.assertEqual(
            self.ai.reply("Unknown question"),
            "Generated answer"
        )

    def test_learned_answer_used_before_transformer(self):
        generator = Mock()
        generator.generate.return_value = "Generated answer"

        self.ai.learn("My question", "My learned answer")
        self.ai.set_generator(generator)

        self.assertEqual(
            self.ai.reply("My question"),
            "My learned answer"
        )

        generator.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
