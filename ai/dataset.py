
# Zora AI Multilingual Dataset Loader
# Creator: Nayan Boro

import json
from pathlib import Path

from ai.tokenizer import Tokenizer

DATA_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "train.jsonl"
)


def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError("Training dataset not found!")

    dataset = []

    with open(DATA_FILE, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                item = json.loads(line)

                question = item["input"]
                answer = item["output"]
                language = item["language"]

                if not all(
                    isinstance(value, str) and value.strip()
                    for value in (question, answer, language)
                ):
                    raise ValueError("Empty or invalid field")

                dataset.append({
                    "question": question,
                    "answer": answer,
                    "language": language
                })

            except (json.JSONDecodeError, KeyError, ValueError):
                raise ValueError(
                    f"Invalid dataset line: {line_number}"
                )

    return dataset


def prepare_tokenizer(dataset):

    tokenizer = Tokenizer()

    texts = []

    for item in dataset:
        texts.append(item["question"])
        texts.append(item["answer"])

    tokenizer.build_vocabulary(texts)

    return tokenizer


def prepare_text_data(dataset, tokenizer):

    encoded_data = []

    for item in dataset:

        encoded_data.append({
            "input": tokenizer.encode(item["question"]),
            "target": tokenizer.encode(item["answer"]),
            "language": item["language"]
        })

    return encoded_data


if __name__ == "__main__":

    data = load_data()
    tokenizer = prepare_tokenizer(data)
    encoded = prepare_text_data(data, tokenizer)

    print("Zora AI Dataset Loaded!")
    print("Total examples:", len(data))
    print("Vocabulary size:", len(tokenizer.vocabulary))
    print("Encoded examples:", len(encoded))
    
