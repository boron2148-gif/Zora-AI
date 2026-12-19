import unittest

from ai.lr_scheduler import LearningRateScheduler


class TestLearningRateScheduler(unittest.TestCase):

    def test_initial_learning_rate(self):
        scheduler = LearningRateScheduler()
        self.assertEqual(scheduler.get_lr(0), 0.001)

    def test_learning_rate_decay(self):
        scheduler = LearningRateScheduler(
            initial_lr=0.01,
            decay_rate=0.5,
            decay_steps=10
        )

        self.assertEqual(scheduler.get_lr(10), 0.005)
        self.assertEqual(scheduler.get_lr(20), 0.0025)

    def test_before_decay_step(self):
        scheduler = LearningRateScheduler(
            initial_lr=0.01,
            decay_rate=0.5,
            decay_steps=10
        )

        self.assertEqual(scheduler.get_lr(9), 0.01)

    def test_invalid_step(self):
        scheduler = LearningRateScheduler()

        with self.assertRaises(ValueError):
            scheduler.get_lr(-1)

    def test_invalid_learning_rate(self):
        with self.assertRaises(ValueError):
            LearningRateScheduler(initial_lr=0)

    def test_invalid_decay_rate(self):
        with self.assertRaises(ValueError):
            LearningRateScheduler(decay_rate=0)

    def test_invalid_decay_steps(self):
        with self.assertRaises(ValueError):
            LearningRateScheduler(decay_steps=0)


if __name__ == "__main__":
    unittest.main()
