import unittest
from unittest.mock import patch

from ai.chat import Chat


class TestChatIntegration(unittest.TestCase):

    def setUp(self):
        self.chat = Chat()

    def test_intent_detector_connected(self):
        self.assertIsNotNone(self.chat.intent_detector)

    def test_knowledge_manager_connected(self):
        self.assertIsNotNone(self.chat.knowledge_manager)

    def test_response_ranker_connected(self):
        self.assertIsNotNone(self.chat.response_ranker)

    def test_detect_intent(self):
        result = self.chat.detect_intent("hello")
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
