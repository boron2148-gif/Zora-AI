
import unittest

from ai.intent_detector import IntentDetector


class TestIntentDetector(unittest.TestCase):

    def setUp(self):
        self.detector = IntentDetector()

    def test_greeting(self):
        self.assertEqual(
            self.detector.detect("Hello"),
            "greeting"
        )

    def test_hindi_greeting(self):
        self.assertEqual(
            self.detector.detect("Namaste"),
            "greeting"
        )

    def test_goodbye(self):
        self.assertEqual(
            self.detector.detect("Goodbye"),
            "goodbye"
        )

    def test_question(self):
        self.assertEqual(
            self.detector.detect("What is AI?"),
            "question"
        )

    def test_question_mark(self):
        self.assertEqual(
            self.detector.detect("Zora AI?"),
            "question"
        )

    def test_learning(self):
        self.assertEqual(
            self.detector.detect("Teach me Python"),
            "learning"
        )

    def test_command(self):
        self.assertEqual(
            self.detector.detect("Start the system"),
            "command"
        )

    def test_unknown(self):
        self.assertEqual(
            self.detector.detect("Blue mountain"),
            "unknown"
        )

    def test_empty_text(self):
        self.assertEqual(
            self.detector.detect(""),
            "unknown"
        )

    def test_detect_all(self):
        result = self.detector.detect_all("Hello, can you help me?")
        self.assertIn("greeting", result)
        self.assertIn("question", result)

    def test_detect_all_unknown(self):
        self.assertEqual(
            self.detector.detect_all("Blue mountain"),
            ["unknown"]
        )

    def test_invalid_type(self):
        with self.assertRaises(TypeError):
            self.detector.detect(123)

    def test_invalid_detect_all_type(self):
        with self.assertRaises(TypeError):
            self.detector.detect_all(123)


if __name__ == "__main__":
    unittest.main()
