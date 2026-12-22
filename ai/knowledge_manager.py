# ZORA AI KNOWLEDGE MANAGER
# Creator: Nayan Boro

import json
import re
from pathlib import Path

from ai.learning import LearningSystem
from ai.response_ranker import ResponseRanker


class KnowledgeManager:
    FUZZY_MATCH_THRESHOLD = 0.82
    AMBIGUITY_MARGIN = 0.08
    MIN_QUERY_WORDS = 3

    KNOWLEDGE = {
        "what is artificial intelligence": (
            "Artificial Intelligence (AI) is a branch of computer science "
            "that develops systems capable of performing tasks that normally "
            "require human intelligence, such as learning, reasoning and "
            "problem solving."
        ),
        "what is ai": (
            "AI stands for Artificial Intelligence. "
            "It enables computers to perform intelligent tasks."
        ),
        "explain artificial intelligence": (
            "Artificial Intelligence (AI) is a field of computer science that "
            "builds systems able to perform tasks such as understanding language, "
            "recognizing patterns, learning from data and solving problems."
        ),
        "explain ai": (
            "Artificial Intelligence (AI) is a field of computer science that "
            "builds systems able to perform tasks such as understanding language, "
            "recognizing patterns, learning from data and solving problems."
        ),
        "what is my name": "Your name is Nayan Boro.",
        "what is dna and what does it do": (
            "DNA is a molecule that stores genetic instructions. It carries "
            "the information living organisms need to grow, develop and function."
        ),
        "what does dna do": (
            "DNA stores genetic instructions that guide the growth, development "
            "and functioning of living organisms. It also carries inherited information."
        ),
        "explain dna": (
            "DNA is a molecule that stores genetic instructions. It carries "
            "the information living organisms need to grow, develop and function."
        ),
        "what is gravity": (
            "Gravity is the force of attraction between objects that have "
            "mass. Earth's gravity pulls objects toward its centre and "
            "keeps the Moon in orbit around Earth."
        ),
        "what is the difference between an atom and a molecule": (
            "An atom is the basic unit of a chemical element. A molecule "
            "is made of two or more atoms held together by chemical bonds."
        ),
        "difference between atom and molecule": (
            "An atom is the basic unit of a chemical element. A molecule "
            "is made of two or more atoms held together by chemical bonds."
        ),
        "explain atom and molecule": (
            "An atom is the basic unit of a chemical element. A molecule "
            "is made of two or more atoms held together by chemical bonds."
        ),
        "define gravity": (
            "Gravity is the force of attraction between objects that have "
            "mass. Earth's gravity pulls objects toward its centre."
        ),
        "explain gravity": (
            "Gravity is the force of attraction between objects that have "
            "mass. Earth's gravity pulls objects toward its centre."
        ),
        "what is zora ai": (
            "Zora AI is an AI project created by Nayan Boro. "
            "It can answer questions, learn new answers from users and "
            "remember them."
        ),
        "who created zora ai": "Zora AI was created by Nayan Boro.",
        "who is the creator of zora ai": "Zora AI was created by Nayan Boro.",
        "what can zora ai learn": (
            "Zora AI can learn new answers from users and remember them."
        ),
        "what can zora ai learn from people": (
            "Zora AI can learn new answers from users and remember them."
        ),
        "what is zora ai able to learn": (
            "Zora AI can learn new answers from users and remember them."
        ),
        "what is your purpose": (
            "My purpose is to help people answer questions, "
            "learn new things and communicate in different languages."
        ),
        "what is the purpose of zora ai": (
            "The purpose of Zora AI is to answer questions, support learning, "
            "help users understand information and communicate clearly. "
            "It is being developed by Nayan Boro."
        ),
        "purpose of zora ai": (
            "The purpose of Zora AI is to answer questions, support learning, "
            "help users understand information and communicate clearly. "
            "It is being developed by Nayan Boro."
        ),
        "what does zora ai do": (
            "Zora AI answers questions, supports learning, helps users "
            "understand information and can learn new answers from users."
        ),
        "what is your name": "My name is Zora AI.",
        "who created you": "I was created by Nayan Boro.",
        "who is your creator": "My creator is Nayan Boro.",
        "who are you": (
            "I am Zora AI, an independent AI project "
            "created by Nayan Boro."
        ),
        "hello": "Hello! Welcome to Zora AI.",
        "hi": "Hi! How can I help you?",
        "good morning": "Good morning! How can I help you?",
        "thank you": "You're welcome!",
        "namaste": "Namaste! Main Zora AI hoon.",
        "tumhara naam kya hai": "Mera naam Zora AI hai.",
        "tumhe kisne banaya": "Mujhe Nayan Boro ne banaya hai.",
        "krtrim buddhi kya hai": (
            "Artificial Intelligence ek technology hai jo computers ko "
            "intelligent tasks karne mein madad karti hai."
        ),
        "ang ma": "Ang Zora AI.",
    }

    def __init__(self, learning=None, file_path="data/knowledge_export.json"):
        self.learning = learning if learning is not None else LearningSystem()
        self.file_path = Path(file_path)
        self._deleted_builtin = set()
        self.response_ranker = ResponseRanker()

    @staticmethod
    def normalize(text):
        if not isinstance(text, str):
            raise TypeError("Text must be a string")
        text = text.casefold().strip()
        text = re.sub(r"[^\w\s]", "", text)
        return re.sub(r"\s+", " ", text)

    def search(self, question):
        key = self.normalize(question)
        if not key:
            return None

        learned = self.learning.get_answer(key)
        if learned is not None:
            return learned

        if key in self.KNOWLEDGE and key not in self._deleted_builtin:
            return self.KNOWLEDGE[key]

        if len(self.response_ranker.tokenize(key)) < self.MIN_QUERY_WORDS:
            return None

        candidates = {
            question_key: answer
            for question_key, answer in self.KNOWLEDGE.items()
            if question_key not in self._deleted_builtin
        }
        candidates.update(self.learning.get_all_knowledge())

        if not candidates:
            return None

        ranked = self.response_ranker.rank(key, list(candidates.keys()))
        if not ranked or ranked[0]["score"] < self.FUZZY_MATCH_THRESHOLD:
            return None

        if (
            len(ranked) > 1
            and ranked[0]["score"] - ranked[1]["score"] < self.AMBIGUITY_MARGIN
        ):
            return None

        return candidates.get(ranked[0]["response"])

    def update(self, question, answer):
        key = self.normalize(question)
        if not key:
            raise ValueError("Question and answer cannot be empty")
        if not isinstance(answer, str):
            raise TypeError("Answer must be a string")
        answer = answer.strip()
        if not answer:
            raise ValueError("Question and answer cannot be empty")
        self._deleted_builtin.discard(key)
        return self.learning.learn(key, answer)

    def delete(self, question):
        key = self.normalize(question)
        if not key:
            return False
        learned_deleted = self.learning.forget(key)
        builtin_exists = key in self.KNOWLEDGE and key not in self._deleted_builtin
        if builtin_exists:
            self._deleted_builtin.add(key)
        return bool(learned_deleted or builtin_exists)

    def get_all(self):
        return self.learning.get_all_knowledge()

    def get_statistics(self):
        learned_count = len(self.learning)
        return {
            "total_entries": learned_count,
            "built_in_entries": len(self.KNOWLEDGE),
            "learned_entries": learned_count,
        }

    def export_data(self, file_path=None):
        destination = Path(file_path) if file_path is not None else self.file_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as file:
            json.dump(self.get_all(), file, ensure_ascii=False, indent=2)
        return True

    def import_data(self, file_path, overwrite=False):
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean")

        with Path(file_path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Import data must be a JSON object")

        normalized_data = {}
        for question, answer in data.items():
            if not isinstance(question, str) or not isinstance(answer, str):
                raise ValueError("Questions and answers must be strings")
            key = self.normalize(question)
            value = answer.strip()
            if not key or not value:
                raise ValueError("Questions and answers cannot be empty")
            normalized_data[key] = value

        if overwrite:
            self.learning.clear()

        for question, answer in normalized_data.items():
            self.learning.learn(question, answer)
            self._deleted_builtin.discard(question)

        return len(normalized_data)
