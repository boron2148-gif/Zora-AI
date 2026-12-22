
import unittest

from ai.response_ranker import ResponseRanker


class TestResponseRanker(unittest.TestCase):

    def setUp(self):
        self.ranker = ResponseRanker()

    def test_tokenize(self):
        self.assertEqual(
            self.ranker.tokenize("Hello Zora!"),
            ["hello", "zora"]
        )

    def test_exact_match_score(self):
        score = self.ranker.score("hello world", "hello world")
        self.assertAlmostEqual(score, 1.0)

    def test_partial_match_score(self):
        score = self.ranker.score("hello world", "hello there")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_no_match_score(self):
        self.assertEqual(
            self.ranker.score("hello", "goodbye"),
            0.0
        )

    def test_empty_text_score(self):
        self.assertEqual(self.ranker.score("", "hello"), 0.0)

    def test_question_stop_words_do_not_hide_the_topic(self):
        self.assertAlmostEqual(
            self.ranker.score(
                "What is DNA and what does it do?",
                "What is DNA?"
            ),
            1.0
        )

    def test_unrelated_topics_do_not_match_on_question_words(self):
        self.assertEqual(
            self.ranker.score(
                "What is DNA and what does it do?",
                "What is a triangle?"
            ),
            0.0
        )

    def test_rank_responses(self):
        responses = [
            "I like programming",
            "Hello there",
            "Hello"
        ]

        ranked = self.ranker.rank("Hello", responses)

        self.assertEqual(ranked[0]["response"], "Hello")

    def test_best_response(self):
        responses = ["Goodbye", "Hello there"]

        self.assertEqual(
            self.ranker.best_response("Hello", responses),
            "Hello there"
        )

    def test_no_responses(self):
        self.assertIsNone(
            self.ranker.best_response("Hello", [])
        )

    def test_minimum_score(self):
        ranker = ResponseRanker(min_score=0.9)

        self.assertIsNone(
            ranker.best_response("hello", ["goodbye"])
        )

    def test_invalid_min_score(self):
        with self.assertRaises(ValueError):
            ResponseRanker(min_score=2.0)

    def test_invalid_text_type(self):
        with self.assertRaises(TypeError):
            self.ranker.tokenize(123)

    def test_invalid_responses_type(self):
        with self.assertRaises(TypeError):
            self.ranker.rank("hello", "hello")

    def test_invalid_response_item(self):
        with self.assertRaises(TypeError):
            self.ranker.rank("hello", ["hello", 123])


if __name__ == "__main__":
    unittest.main()
