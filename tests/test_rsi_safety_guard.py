import unittest

from ai.rsi.safety_guard import RSISafetyGuard


class TestRSISafetyGuard(unittest.TestCase):

    def setUp(self):
        self.guard = RSISafetyGuard()

    def test_default_minimum_score(self):
        self.assertEqual(self.guard.minimum_score, 80)

    def test_valid_score(self):
        self.assertTrue(self.guard.check_score(90))

    def test_low_score(self):
        self.assertFalse(self.guard.check_score(70))

    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            self.guard.check_score(120)

    def test_approve_successful_experiment(self):
        result = self.guard.approve_experiment({
            "success": True,
            "score": 90
        })

        self.assertTrue(result["approved"])

    def test_reject_failed_experiment(self):
        result = self.guard.approve_experiment({
            "success": False,
            "score": 95
        })

        self.assertFalse(result["approved"])

    def test_reject_low_score_experiment(self):
        result = self.guard.approve_experiment({
            "success": True,
            "score": 60
        })

        self.assertFalse(result["approved"])

    def test_version_requires_human_approval(self):
        result = self.guard.approve_version(95)

        self.assertFalse(result["approved"])

    def test_version_with_human_approval(self):
        result = self.guard.approve_version(
            95,
            human_approved=True
        )

        self.assertTrue(result["approved"])

    def test_history(self):
        self.guard.approve_version(90, human_approved=True)

        self.assertEqual(len(self.guard.get_history()), 1)


if __name__ == "__main__":
    unittest.main()
  
