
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
        raise FileNotFoundError(
            "Training dataset not found!"
        )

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

    if not dataset:
        raise ValueError("Training dataset is empty")

    return dataset


def prepare_tokenizer(dataset):

    if not dataset:
        raise ValueError("Dataset cannot be empty")

    tokenizer = Tokenizer()

    texts = []

    for item in dataset:
        texts.append(item["question"])
        texts.append(item["answer"])

    # Add a compact, common-English word bank so frequent words are not all mapped\n    # to <unk> when the training dataset is small.\n    word_bank = DATA_FILE.with_name("english_words.txt")\n    if word_bank.exists():\n        with open(word_bank, "r", encoding="utf-8") as file:\n            texts.extend(line.strip() for line in file if line.strip())\n\n    tokenizer.build_vocabulary(texts)\n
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


def prepare_training_dataset(dataset, tokenizer):

    if not dataset:
        raise ValueError("Dataset cannot be empty")

    bos_id = tokenizer.vocabulary[tokenizer.BOS]
    eos_id = tokenizer.vocabulary[tokenizer.EOS]

    training_data = []

    for item in dataset:

        source_ids = tokenizer.encode(
            item["question"],
            add_special_tokens=True
        )

        answer_ids = tokenizer.encode(
            item["answer"]
        )

        decoder_input_ids = [bos_id] + answer_ids
        targets = answer_ids + [eos_id]

        training_data.append((
            source_ids,
            decoder_input_ids,
            targets
        ))

    return training_data


if __name__ == "__main__":

    data = load_data()
    tokenizer = prepare_tokenizer(data)

    encoded = prepare_text_data(data, tokenizer)

    training_data = prepare_training_dataset(
        data,
        tokenizer
    )

    print("Zora AI Dataset Loaded!")
    print("Total examples:", len(data))
    print("Vocabulary size:", len(tokenizer.vocabulary))
    print("Encoded examples:", len(encoded))
    print("Training examples:", len(training_data))
    
