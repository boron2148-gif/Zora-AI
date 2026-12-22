import unittest

from ai.agent import AgentEngine


class TestAgentEngine(unittest.TestCase):
    def setUp(self):
        self.agent = AgentEngine()

    def test_calculator(self):
        self.assertEqual(self.agent.run("calculate 12 * (3 + 2)"), "The answer is 60.")

    def test_calculator_rejects_code(self):
        self.assertIsNone(self.agent.run("calculate __import__('os').system('echo hi')"))

    def test_planner(self):
        answer = self.agent.run("make a plan for learning Python")
        self.assertIn("1. Define the goal", answer)
        self.assertIn("learning Python", answer)

    def test_unsupported_request_returns_none(self):
        self.assertIsNone(self.agent.run("hello Zora"))


if __name__ == "__main__":
    unittest.main()
