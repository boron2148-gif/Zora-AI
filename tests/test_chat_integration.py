
import unittest
from unittest.mock import Mock, patch

from ai.chat import ZoraAI


class TestZoraAIIntegration(unittest.TestCase):

    def setUp(self):
        self.patches = [
            patch("ai.chat.load_data"),
            patch("ai.chat.PersistentMemory"),
            patch("ai.chat.ContextManager"),
            patch("ai.chat.LearningSystem"),
            patch("ai.chat.KnowledgeManager"),
            patch("ai.chat.ResponseRanker"),
            patch("ai.chat.IntentDetector"),
            patch("ai.chat.AgentEngine"),
        ]

        self.mocks = [p.start() for p in self.patches]
        self.addCleanup(self.stop_patches)

        (
            self.load_data,
            self.memory_class,
            self.context_class,
            self.learning_class,
            self.knowledge_class,
            self.ranker_class,
            self.intent_class,
            self.agent_class,
        ) = self.mocks

        self.load_data.return_value = []

        self.memory = self.memory_class.return_value
        self.memory.get_history.return_value = []
        self.memory.clear.return_value = None

        self.context = self.context_class.return_value
        self.context.build_context.return_value = ""
        self.context.add_current_message.side_effect = (
            lambda message: "User: " + message
        )
        self.context.get_context_size.return_value = 0

        self.learning = self.learning_class.return_value

        self.knowledge = self.knowledge_class.return_value
        self.knowledge.search.return_value = None

        self.ranker = self.ranker_class.return_value
        self.ranker.rank.return_value = []

        self.intent = self.intent_class.return_value
        self.intent.detect.return_value = "general"

        self.agent = self.agent_class.return_value
        self.agent.run.return_value = None

        self.generator = Mock()
        self.generator.generate.return_value = "Generated answer"

        self.ai = ZoraAI(
            generator=self.generator,
            memory_path="test_memory.json",
            learning_path="test_learning.json",
        )

    def stop_patches(self):
        for patcher in reversed(self.patches):
            patcher.stop()

    def test_initialization(self):
        self.assertIsNotNone(self.ai)
        self.load_data.assert_called_once()
        self.memory_class.assert_called_once()
        self.context_class.assert_called_once()
        self.learning_class.assert_called_once()
        self.knowledge_class.assert_called_once()
        self.ranker_class.assert_called_once()
        self.intent_class.assert_called_once()

    def test_set_language_english(self):
        self.assertTrue(self.ai.set_language("English"))
        self.assertEqual(self.ai.current_language, "English")

    def test_set_language_hindi(self):
        self.assertTrue(self.ai.set_language("Hindi"))
        self.assertEqual(self.ai.current_language, "Hindi")

    def test_set_language_invalid(self):
        with self.assertRaises(ValueError):
            self.ai.set_language("Klingon")

    def test_set_language_non_string(self):
        with self.assertRaises(TypeError):
            self.ai.set_language(None)

    def test_detect_intent(self):
        self.intent.detect.return_value = "question"

        result = self.ai.detect_intent("What is AI?")

        self.assertEqual(result, "question")
        self.intent.detect.assert_called_once_with("What is AI?")

    def test_exact_dataset_match(self):
        self.ai.data = [
            {
                "question": "hello",
                "answer": "Hello there",
                "language": "English",
            }
        ]

        result = self.ai._get_dataset_answer("hello")

        self.assertEqual(result, "Hello there")

    def test_dataset_match_ignores_other_language(self):
        self.ai.data = [
            {
                "question": "hello",
                "answer": "Namaste",
                "language": "Hindi",
            }
        ]

        result = self.ai._get_dataset_answer("hello")

        self.assertIsNone(result)

    def test_ranked_dataset_match(self):
        self.ai.data = [
            {
                "question": "what is ai",
                "answer": "Artificial intelligence",
                "language": "English",
            }
        ]

        self.ranker.rank.return_value = [
            {"response": "what is ai", "score": 1.0}
        ]

        result = self.ai._get_dataset_answer("explain ai")

        self.assertEqual(result, "Artificial intelligence")

    def test_ambiguous_fuzzy_dataset_matches_are_rejected(self):
        self.ai.data = [
            {"question": "what is dna", "answer": "DNA answer", "language": "English"},
            {"question": "what is data", "answer": "Data answer", "language": "English"},
        ]
        self.ranker.rank.return_value = [
            {"response": "what is dna", "score": 0.84},
            {"response": "what is data", "score": 0.82},
        ]
        self.assertIsNone(self.ai._get_dataset_answer("what is d"))

    def test_no_ranked_match(self):
        self.ai.data = []
        self.ranker.rank.return_value = []
        self.knowledge.search.return_value = None

        self.ai.generator = None

        result = self.ai.reply("unknown question")

        self.assertEqual(
            result,
            "I am still learning. Please teach me!",
        )

        self.memory.add_turn.assert_called_once_with(
            "unknown question",
            "I am still learning. Please teach me!",
        )

    def test_learned_knowledge_answer(self):
        self.ai.data = []
        self.knowledge.search.return_value = "Learned answer"

        result = self.ai.reply("my question")

        self.assertEqual(result, "Learned answer")
        self.generator.generate.assert_not_called()

    def test_generator_answer(self):
        self.ai.data = []
        self.knowledge.search.return_value = None
        self.generator.generate.return_value = "AI generated answer"

        result = self.ai.reply("Explain something")

        self.assertEqual(result, "AI generated answer")

        self.context.add_current_message.assert_called_once_with(
            "Explain something"
        )

        self.generator.generate.assert_called_once()

    def test_generator_failure_uses_fallback(self):
        self.ai.data = []
        self.knowledge.search.return_value = None
        self.generator.generate.side_effect = RuntimeError(
            "Generator error"
        )

        result = self.ai.reply("unknown question")

        self.assertEqual(
            result,
            "I am still learning. Please teach me!",
        )

    def test_dataset_answer_has_priority(self):
        self.ai.data = [
            {
                "question": "hello",
                "answer": "Dataset answer",
                "language": "English",
            }
        ]

        result = self.ai.reply("hello")

        self.assertEqual(result, "Dataset answer")
        self.knowledge.search.assert_not_called()
        self.generator.generate.assert_not_called()

    def test_memory_saves_reply(self):
        self.ai.data = [
            {
                "question": "hello",
                "answer": "Hi",
                "language": "English",
            }
        ]

        self.ai.reply("hello")

        self.memory.add_turn.assert_called_once_with("hello", "Hi")

    def test_empty_question(self):
        result = self.ai.reply("")

        self.assertEqual(result, "Please enter a question.")
        self.memory.add_turn.assert_not_called()

    def test_non_string_question(self):
        result = self.ai.reply(None)

        self.assertEqual(result, "Please enter a question.")
        self.memory.add_turn.assert_not_called()

    def test_learn_delegates_to_knowledge_manager(self):
        self.ai.learn("question", "answer")

        self.knowledge.update.assert_called_once_with(
            "question",
            "answer",
        )

    def test_get_memory(self):
        expected = [
            {"user": "hello", "assistant": "hi"}
        ]

        self.memory.get_history.return_value = expected

        result = self.ai.get_memory()

        self.assertEqual(result, expected)

    def test_get_context(self):
        self.context.build_context.return_value = "User: hello"

        result = self.ai.get_context()

        self.assertEqual(result, "User: hello")

    def test_get_context_size(self):
        self.context.get_context_size.return_value = 3

        self.assertEqual(self.ai.get_context_size(), 3)

    def test_clear_memory(self):
        self.ai.clear_memory()

        self.context.clear_context.assert_called_once()

    def test_set_valid_generator(self):
        new_generator = Mock()
        new_generator.generate = Mock(return_value="New answer")

        self.ai.set_generator(new_generator)

        self.assertIs(self.ai.generator, new_generator)

    def test_set_invalid_generator(self):
        with self.assertRaises((TypeError, ValueError)):
            self.ai.set_generator(object())


if __name__ == "__main__":
    unittest.main()
    
