
import unittest

from ai.rsi.controller import RSIController


class TestRSIController(unittest.TestCase):

    def setUp(self):
        self.controller = RSIController()

    def test_evaluate_and_plan(self):
        result = self.controller.evaluate_and_plan(
            total=10,
            passed=9,
            failed=1
        )

        self.assertIn("evaluation", result)
        self.assertIn("plan", result)

    def test_create_experiment(self):
        result = self.controller.create_experiment(
            "Test experiment",
            {"learning_rate": 0.01}
        )

        self.assertIsNotNone(result)

    def test_record_experiment_result(self):
        experiment = self.controller.create_experiment(
            "Test experiment"
        )

        result = self.controller.record_experiment_result(
            experiment["id"],
            {"score": 90}
        )

        self.assertIsNotNone(result)

    def test_compare_scores(self):
        result = self.controller.compare_scores(80, 90)
        self.assertIsNotNone(result)

    def test_register_version(self):
        result = self.controller.register_version(85)
        self.assertEqual(result["score"], 85)

    def test_activate_version(self):
        self.controller.register_version(80)
        version = self.controller.register_version(90)

        result = self.controller.activate_version(
            version["version"]
        )

        self.assertEqual(result["score"], 90)

    def test_get_status(self):
        result = self.controller.get_status()

        self.assertIn("active_version", result)
        self.assertIn("best_version", result)


if __name__ == "__main__":
    unittest.main()
