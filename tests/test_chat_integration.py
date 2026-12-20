
import unittest
from unittest.mock import Mock, patch

from ai.chat import ZoraAI


class TestZoraAIIntegration(unittest.TestCase):

    def setUp(self):
        self.patches = []

        self.dataset = [
            {
                "language": "English",
                "question": "hello",
                "answer": "Hello! How can I help?"
            },
            {
                "language": "English",
                "question": "what is ai",
                "answer": "AI means Artificial Intelligence."
            }
        ]

        self.memory = Mock()
        self.memory.get_history.return_value = []

        self.context = Mock()
        self.context.add_current_message.return_value = "test context"
        self.context.build_context.return_value = "test history"
        self.context.get_context_size.return_value = 0

        self.learning = Mock()
        self.learning.get_answer.return_value = None

        self.knowledge = Mock()
        self.knowledge.search.return_value = None

        self.ranker = Mock()
        self.ranker.rank.return_value = []

        self.intent = Mock()
        self.intent.detect.return_value = "greeting"

        dependencies = [
            ("ai.chat.load_data", Mock(return_value=self.dataset)),
            ("ai.chat.PersistentMemory", Mock(return_value=self.memory)),
            ("ai.chat.ContextManager", Mock(return_value=self.context)),
            ("ai.chat.LearningSystem", Mock(return_value=self.learning)),
            ("ai.chat.KnowledgeManager", Mock(return_value=self.knowledge)),
            ("ai.chat.ResponseRanker", Mock(return_value=self.ranker)),
            ("ai.chat.IntentDetector", Mock(return_value=self.intent)),
        ]

        for target, mocked in dependencies:
            patcher = patch(target, mocked)
            self.patches.append(patcher)
            patcher.start()

        self.addCleanup(self.stop_patches)

        self.ai = ZoraAI()

    def stop_patches(self):
        for patcher in reversed(self.patches):
            patcher.stop()

    def test_components_initialized(self):
        self.assertIsNotNone(self.ai.memory)
        self.assertIsNotNone(self.ai.context_manager)
        self.assertIsNotNone(self.ai.learning)
        self.assertIsNotNone(self.ai.knowledge_manager)
        self.assertIsNotNone(self.ai.response_ranker)
        self.assertIsNotNone(self.ai.intent_detector)

    def test_intent_detection(self):
        result = self.ai.detect_intent("hello")

        self.assertEqual(result, "greeting")
        self.intent.detect.assert_called_once_with("hello")

    def test_exact_dataset_reply(self):
        result = self.ai.reply("hello")

        self.assertEqual(
            result,
            "Hello! How can I help?"
        )

        self.memory.add_turn.assert_called_once()

    def test_ranked_dataset_reply(self):
        self.ranker.rank.return_value = [
            {
                "response": "what is ai",
                "score": 0.9
            }
        ]

        result = self.ai.reply("explain ai")

        self.assertEqual(
            result,
            "AI means Artificial Intelligence."
        )

        self.ranker.rank.assert_called_once()

    def test_no_ranked_match(self):
        self.ranker.rank.return_value = [
            {
                "response": "what is ai",
                "score": 0
            }
        ]

        self.knowledge.search.return_value = "Learned answer"

        result = self.ai.reply("unknown question")

        self.assertEqual(result, "Learned answer")

        self.ranker.rank.assert_called_once()
        self.knowledge.search.assert_called_once_with(
            "unknown question"
        )

    def test_learned_answer(self):
        self.ai.data = []
        self.knowledge.search.return_value = "Learned answer"

        result = self.ai.reply("What is Zora?")

        self.assertEqual(result, "Learned answer")

        self.knowledge.search.assert_called_once_with(
            "What is Zora?"
        )

    def test_generator_reply(self):
        self.ai.data = []
        self.knowledge.search.return_value = None

        generator = Mock()
        generator.generate.return_value = "Generated answer"

        self.ai.generator = generator

        result = self.ai.reply("Explain AI")

        self.assertEqual(result, "Generated answer")

        generator.generate.assert_called_once_with(
            "test context"
        )

    def test_generator_failure_fallback(self):
        self.ai.data = []
        self.knowledge.search.return_value = None

        generator = Mock()
        generator.generate.side_effect = RuntimeError("Test error")

        self.ai.generator = generator

        result = self.ai.reply("Explain AI")

        self.assertEqual(
            result,
            "I am still learning. Please teach me!"
        )

    def test_empty_question(self):
        result = self.ai.reply("   ")

        self.assertEqual(
            result,
            "Please enter a question."
        )

        self.memory.add_turn.assert_not_called()

    def test_language_validation(self):
        self.ai.set_language("Hindi")

        self.assertEqual(
            self.ai.current_language,
            "Hindi"
        )

        with self.assertRaises(ValueError):
            self.ai.set_language("Unknown")

    def test_memory_methods(self):
        self.ai.get_memory()
        self.memory.get_history.assert_called_once()

        self.ai.get_context()
        self.context.build_context.assert_called_once()

    def test_learning_method(self):
        self.knowledge.update.return_value = True

        self.ai.learn("Question", "Answer")

        self.knowledge.update.assert_called_once_with(
            "Question",
            "Answer"
        )


if __name__ == "__main__":
    unittest.main()
