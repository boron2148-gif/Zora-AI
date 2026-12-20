
import unittest

from ai.rsi.experiment import ExperimentEngine


class TestExperimentEngine(unittest.TestCase):

    def setUp(self):
        self.engine = ExperimentEngine()

    def test_create_experiment(self):

        experiment = self.engine.create_experiment(
            "Test learning rate",
            {"learning_rate": 0.001}
        )

        self.assertEqual(experiment["id"], 1)
        self.assertEqual(experiment["status"], "created")

    def test_record_success(self):

        experiment = self.engine.create_experiment(
            "Test experiment",
            {}
        )

        result = self.engine.record_result(
            experiment["id"],
            {"success": True, "score": 95}
        )

        self.assertEqual(result["status"], "success")

    def test_record_failure(self):

        experiment = self.engine.create_experiment(
            "Failed experiment",
            {}
        )

        result = self.engine.record_result(
            experiment["id"],
            {"success": False}
        )

        self.assertEqual(result["status"], "failed")

    def test_experiment_history(self):

        self.engine.create_experiment("Test 1", {})
        self.engine.create_experiment("Test 2", {})

        self.assertEqual(len(self.engine.get_experiments()), 2)

    def test_get_experiment(self):

        experiment = self.engine.create_experiment("Test", {})

        result = self.engine.get_experiment(experiment["id"])

        self.assertEqual(result["name"], "Test")

    def test_invalid_name(self):

        with self.assertRaises(ValueError):
            self.engine.create_experiment("", {})

    def test_invalid_config(self):

        with self.assertRaises(TypeError):
            self.engine.create_experiment("Test", "invalid")

    def test_unknown_experiment(self):

        with self.assertRaises(ValueError):
            self.engine.record_result(999, {"success": True})

    def test_duplicate_result(self):

        experiment = self.engine.create_experiment("Test", {})

        self.engine.record_result(
            experiment["id"],
            {"success": True}
        )

        with self.assertRaises(ValueError):
            self.engine.record_result(
                experiment["id"],
                {"success": False}
            )


if __name__ == "__main__":
    unittest.main()
