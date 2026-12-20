
import unittest

from ai.rsi.training_monitor import TrainingMonitor


class TestTrainingMonitor(unittest.TestCase):

    def setUp(self):
        self.monitor = TrainingMonitor()

    def test_record_epoch(self):
        result = self.monitor.record_epoch(1, 0.5, 0.4)

        self.assertEqual(result["epoch"], 1)
        self.assertEqual(result["training_loss"], 0.5)
        self.assertEqual(result["validation_loss"], 0.4)

    def test_best_loss(self):
        self.monitor.record_epoch(1, 0.8)
        self.monitor.record_epoch(2, 0.4)

        self.assertEqual(self.monitor.get_best_loss(), 0.4)

    def test_get_history(self):
        self.monitor.record_epoch(1, 0.5)
        self.monitor.record_epoch(2, 0.3)

        self.assertEqual(len(self.monitor.get_history()), 2)

    def test_get_latest(self):
        self.monitor.record_epoch(1, 0.5)
        self.monitor.record_epoch(2, 0.3)

        self.assertEqual(
            self.monitor.get_latest()["epoch"],
            2
        )

    def test_epoch_count(self):
        self.monitor.record_epoch(1, 0.5)

        self.assertEqual(self.monitor.get_epoch_count(), 1)

    def test_reset(self):
        self.monitor.record_epoch(1, 0.5)

        self.assertTrue(self.monitor.reset())
        self.assertEqual(self.monitor.get_epoch_count(), 0)
        self.assertIsNone(self.monitor.get_best_loss())

    def test_invalid_epoch(self):
        with self.assertRaises(ValueError):
            self.monitor.record_epoch(0, 0.5)

    def test_negative_loss(self):
        with self.assertRaises(ValueError):
            self.monitor.record_epoch(1, -0.5)

    def test_invalid_validation_loss(self):
        with self.assertRaises(ValueError):
            self.monitor.record_epoch(1, 0.5, -0.2)


if __name__ == "__main__":
    unittest.main()
