import os


class DataLoader:

    def __init__(self, file_path):
        self.file_path = file_path

    def load_text(self):

        if not os.path.exists(self.file_path):
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

        with open(
            self.file_path,
            "r",
            encoding="utf-8"
        ) as file:
            text = file.read()

        if not text.strip():
            raise ValueError("Dataset is empty")

        return text

    def load_lines(self):

        text = self.load_text()

        return [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]
