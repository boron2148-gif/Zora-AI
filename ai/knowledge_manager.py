
# ZORA AI KNOWLEDGE MANAGER
# Creator: Nayan Boro

import json
from pathlib import Path

from ai.learning import LearningSystem


class KnowledgeManager:

    def __init__(self, learning=None, file_path=None):
        if learning is None:
            learning = LearningSystem()

        if not callable(getattr(learning, "learn", None)):
            raise TypeError("learning must provide learn()")

        if not callable(getattr(learning, "get_answer", None)):
            raise TypeError("learning must provide get_answer()")

        self.learning = learning
        self.file_path = Path(file_path) if file_path else None

    def search(self, question):
        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        return self.learning.get_answer(question)

    def update(self, question, answer):
        return self.learning.learn(question, answer)

    def delete(self, question):
        if not callable(getattr(self.learning, "forget", None)):
            raise TypeError("Learning system must provide forget()")

        return self.learning.forget(question)

    def get_all(self):
        return self.learning.get_all_knowledge()

    def get_statistics(self):
        knowledge = self.get_all()

        return {
            "total_entries": len(knowledge),
            "total_questions": len(knowledge),
            "total_answers": len(knowledge)
        }

    def export_data(self, destination=None):
        knowledge = self.get_all()

        if destination is None:
            destination = self.file_path

        if destination is None:
            raise ValueError("Export destination is required")

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary_file = destination.with_suffix(
            destination.suffix + ".tmp"
        )

        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(
                knowledge,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary_file.replace(destination)

        return True

    def import_data(self, source, overwrite=False):
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean")

        source = Path(source)

        with source.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Imported data must be a JSON object")

        validated = {}

        for question, answer in data.items():
            if not isinstance(question, str):
                raise ValueError("Questions must be strings")

            if not isinstance(answer, str):
                raise ValueError("Answers must be strings")

            question = question.strip().lower()
            answer = answer.strip()

            if not question or not answer:
                raise ValueError("Empty questions or answers are invalid")

            validated[question] = answer

        if overwrite:
            self.learning.clear()

        for question, answer in validated.items():
            self.learning.learn(question, answer)

        return len(validated)
