
import unittest

from ai.rsi.planner import ImprovementPlanner


class TestImprovementPlanner(unittest.TestCase):

    def setUp(self):
        self.planner = ImprovementPlanner()

    def test_improvement_plan(self):

        evaluation = {
            "score": 70.0,
            "status": "needs_improvement",
            "total": 100,
            "passed": 70,
            "failed": 30
        }

        plan = self.planner.create_plan(evaluation)

        self.assertEqual(plan["action"], "improve")
        self.assertIn("suggestions", plan)

    def test_maintain_plan(self):

        evaluation = {
            "score": 98.0,
            "status": "success",
            "total": 100,
            "passed": 98,
            "failed": 2
        }

        plan = self.planner.create_plan(evaluation)

        self.assertEqual(plan["action"], "maintain")

    def test_plan_history(self):

        evaluation = {
            "score": 80.0,
            "status": "needs_improvement",
            "total": 100,
            "passed": 80,
            "failed": 20
        }

        self.planner.create_plan(evaluation)
        self.planner.create_plan(evaluation)

        self.assertEqual(len(self.planner.get_plans()), 2)

    def test_latest_plan(self):

        evaluation = {
            "score": 70.0,
            "status": "needs_improvement",
            "total": 100,
            "passed": 70,
            "failed": 30
        }

        plan = self.planner.create_plan(evaluation)

        self.assertEqual(
            self.planner.get_latest_plan(),
            plan
        )

    def test_empty_history(self):
        self.assertIsNone(self.planner.get_latest_plan())

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            ImprovementPlanner(target_score=0)

    def test_invalid_evaluation(self):
        with self.assertRaises(ValueError):
            self.planner.create_plan({"score": 80})

    def test_invalid_score(self):

        evaluation = {
            "score": 150,
            "status": "success",
            "total": 100,
            "passed": 100,
            "failed": 0
        }

        with self.assertRaises(ValueError):
            self.planner.create_plan(evaluation)


if __name__ == "__main__":
    unittest.main()
