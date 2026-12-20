
import unittest

from ai.rsi.version_manager import VersionManager


class TestVersionManager(unittest.TestCase):

    def setUp(self):
        self.manager = VersionManager()

    def test_register_version(self):

        version = self.manager.register_version(85)

        self.assertEqual(version["version"], 1)
        self.assertEqual(version["score"], 85)
        self.assertEqual(self.manager.active_version, 1)

    def test_register_multiple_versions(self):

        self.manager.register_version(80)
        version = self.manager.register_version(90)

        self.assertEqual(version["version"], 2)

    def test_activate_version(self):

        self.manager.register_version(80)
        self.manager.register_version(90)

        result = self.manager.activate_version(2)

        self.assertEqual(result["version"], 2)
        self.assertEqual(self.manager.active_version, 2)

    def test_rollback(self):

        self.manager.register_version(80)
        self.manager.register_version(90)

        result = self.manager.rollback()

        self.assertEqual(result["version"], 1)
        self.assertEqual(self.manager.active_version, 1)

    def test_best_version(self):

        self.manager.register_version(80)
        self.manager.register_version(95)
        self.manager.register_version(85)

        result = self.manager.get_best_version()

        self.assertEqual(result["score"], 95)

    def test_history(self):

        self.manager.register_version(80)
        self.manager.register_version(90)

        self.assertEqual(len(self.manager.get_history()), 2)

    def test_active_version(self):

        self.manager.register_version(85)

        result = self.manager.get_active_version()

        self.assertEqual(result["score"], 85)

    def test_invalid_score(self):

        with self.assertRaises(ValueError):
            self.manager.register_version(150)

    def test_invalid_version(self):

        with self.assertRaises(ValueError):
            self.manager.activate_version(99)

    def test_rollback_without_previous_version(self):

        self.manager.register_version(80)

        with self.assertRaises(ValueError):
            self.manager.rollback()

    def test_empty_best_version(self):

        self.assertIsNone(self.manager.get_best_version())


if __name__ == "__main__":
    unittest.main()
