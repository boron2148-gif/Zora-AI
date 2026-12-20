
import os
import tempfile
import unittest

from ai.rsi.checkpoint_manager import CheckpointManager


class TestCheckpointManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.manager = CheckpointManager(
            self.temp_dir.name
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_checkpoint(self):
        result = self.manager.save_checkpoint(
            "model_v1",
            {"weights": [1, 2, 3]}
        )

        self.assertTrue(os.path.isfile(result))

    def test_load_checkpoint(self):
        state = {"weights": [1, 2, 3]}

        self.manager.save_checkpoint("model_v1", state)
        result = self.manager.load_checkpoint("model_v1")

        self.assertEqual(result, state)

    def test_list_checkpoints(self):
        self.manager.save_checkpoint("model_v1", {"score": 80})
        self.manager.save_checkpoint("model_v2", {"score": 90})

        result = self.manager.list_checkpoints()

        self.assertEqual(
            result,
            ["model_v1", "model_v2"]
        )

    def test_delete_checkpoint(self):
        self.manager.save_checkpoint("model_v1", {"score": 80})

        result = self.manager.delete_checkpoint("model_v1")

        self.assertTrue(result)
        self.assertEqual(self.manager.list_checkpoints(), [])

    def test_load_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            self.manager.load_checkpoint("missing")

    def test_delete_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            self.manager.delete_checkpoint("missing")

    def test_empty_name(self):
        with self.assertRaises(ValueError):
            self.manager.save_checkpoint("", {})

    def test_invalid_state(self):
        with self.assertRaises(ValueError):
            self.manager.save_checkpoint("model_v1", [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
