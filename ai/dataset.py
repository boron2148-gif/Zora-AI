
# Zora AI - Dataset Loader

from pathlib import Path

DATA_FILE = Path("data/training.txt")

def load_data():
    if not DATA_FILE.exists():
        print("Training data not found!")
        return []

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        lines = file.readlines()

    dataset = []

    for line in lines:
        if "=" in line:
            question, answer = line.strip().split("=", 1)
            dataset.append({
                "question": question.strip(),
                "answer": answer.strip()
            })

    return dataset

if __name__ == "__main__":
    data = load_data()
    print("Zora AI dataset loaded:", len(data))
