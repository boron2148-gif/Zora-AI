
# Zora AI Multilingual Dataset Loader
# Creator: Nayan Boro

import json
from pathlib import Path

DATA_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "train.jsonl"
)

def load_data():

    if not DATA_FILE.exists():
        print("Training dataset not found!")
        return []

    dataset = []

    with open(DATA_FILE, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                item = json.loads(line)

                dataset.append({
                    "question": item["input"],
                    "answer": item["output"],
                    "language": item["language"]
                })

            except (json.JSONDecodeError, KeyError):
                print("Invalid dataset line:", line_number)

    return dataset


if __name__ == "__main__":

    data = load_data()

    print("Zora AI Dataset Loaded!")
    print("Total examples:", len(data))
