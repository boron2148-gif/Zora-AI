# ZORA AI LEARNING SYSTEM
# Creator: Nayan Boro

import json
import re
from pathlib import Path


class LearningSystem:

    def __init__(self, file_path="data/learned_data.json"):
        self.file_path = Path(file_path)
        self.knowledge = {}
        self.load()

    @staticmethod
    def normalize_question(question):
        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        question = question.casefold().strip()
        question = re.sub(r"[^\\w\\s]", " ", question, flags=re.UNICODE)
        return " ".join(question.split())

    def load(self):
        if not self.file_path.exists():
            return

        try:
            with self.file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, dict):
                self.knowledge = {
                    self.normalize_question(question): str(answer).strip()
                    for question, answer in data.items()
                    if isinstance(question, str)
                    and question.strip()
                    and isinstance(answer, str)
                    and answer.strip()
                }

        except (OSError, json.JSONDecodeError):
            self.knowledge = []

    def save(self):
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_file = self.file_path.with_suffix(".tmp")

        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(
                self.knowledge,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary_file.replace(self.file_path)

    def learn(self, question, answer):
        key = self.normalize_question(question)

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string")

        answer = answer.strip()

        if not key or not answer:
            raise ValueError("Question and answer cannot be empty")

        self.knowledge[key] = answer
        self.save()

        return True

    def get_answer(self, question):
        key = self.normalize_question(question)
        return self.knowledge.get(key)

    def forget(self, question):
        key = self.normalize_question(question)

        if key not in self.knowledge:
            return False

        del self.knowledge[key]
        self.save()

        return True

    def get_all_knowledge(self):
        return self.knowledge.copy()

    def clear(self):
        self.knowledge.clear()
        self.save()

    def __len__(self):
        return len(self.knowledge)
