import os
import tempfile
import unittest

from ai.data_loader import DataLoader


class TestDataLoader(unittest.TestCase):

    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            delete=False
        )
        self.temp_file.write("Hello Zora\nHow are you?\n\nI am AI.")
        self.temp_file.close()

    def tearDown(self):
        os.unlink(self.temp_file.name)

    def test_load_text(self):
        loader = DataLoader(self.temp_file.name)
        text = loader.load_text()

        self.assertIn("Hello Zora", text)

    def test_load_lines(self):
        loader = DataLoader(self.temp_file.name)
        lines = loader.load_lines()

        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], "Hello Zora")

    def test_missing_file(self):
        loader = DataLoader("missing_dataset.txt")

        with self.assertRaises(FileNotFoundError):
            loader.load_text()

    def test_empty_file(self):
        with open(self.temp_file.name, "w", encoding="utf-8") as file:
            file.write("   ")

        loader = DataLoader(self.temp_file.name)

        with self.assertRaises(ValueError):
            loader.load_text()


if __name__ == "__main__":
    unittest.main()
