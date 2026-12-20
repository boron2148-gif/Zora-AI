
import unittest

from ai.rsi.benchmark import BenchmarkEngine


class TestBenchmarkEngine(unittest.TestCase):

    def setUp(self):
        self.engine = BenchmarkEngine()

    def test_improved_model(self):

        result = self.engine.compare(70, 90)

        self.assertEqual(result["status"], "improved")
        self.assertTrue(result["improved"])
        self.assertEqual(result["difference"], 20)

    def test_declined_model(self):

        result = self.engine.compare(90, 70)

        self.assertEqual(result["status"], "declined")
        self.assertFalse(result["improved"])

    def test_unchanged_model(self):

        result = self.engine.compare(80, 80)

        self.assertEqual(result["status"], "unchanged")

    def test_history(self):

        self.engine.compare(70, 80)
        self.engine.compare(80, 90)

        self.assertEqual(len(self.engine.get_history()), 2)

    def test_latest_result(self):

        result = self.engine.compare(70, 90)

        self.assertEqual(
            self.engine.get_latest_result(),
            result
        )

    def test_invalid_old_score(self):

        with self.assertRaises(ValueError):
            self.engine.compare(-1, 80)

    def test_invalid_new_score(self):

        with self.assertRaises(ValueError):
            self.engine.compare(80, 101)

    def test_non_numeric_score(self):

        with self.assertRaises(TypeError):
            self.engine.compare("80", 90)

    def test_empty_history(self):

        self.assertIsNone(self.engine.get_latest_result())


if __name__ == "__main__":
    unittest.main()
