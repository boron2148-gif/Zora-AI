
# ZORA AI KNOWLEDGE MANAGER
# Creator: Nayan Boro

import re
from ai.learning import LearningSystem


class KnowledgeManager:

    KNOWLEDGE = {
        "what is artificial intelligence": (
            "Artificial Intelligence (AI) is a branch of "
            "computer science that develops systems capable "
            "of performing tasks that normally require human "
            "intelligence, such as learning, reasoning and "
            "problem solving."
        ),

        "what is ai": (
            "AI stands for Artificial Intelligence. "
            "It enables computers to perform intelligent tasks."
        ),

        "what is your purpose": (
            "My purpose is to help people answer questions, "
            "learn new things and communicate in different languages."
        ),

        "what is your name": (
            "My name is Zora AI."
        ),

        "who created you": (
            "I was created by Nayan Boro."
        ),

        "who is your creator": (
            "My creator is Nayan Boro."
        ),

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
            "Artificial Intelligence ek technology hai "
            "jo computers ko intelligent tasks karne mein "
            "madad karti hai."
        ),

        "ang ma": "Ang Zora AI.",
    }

    def __init__(self, learning=None):
        if learning is None:
            learning = LearningSystem()

        self.learning = learning

    @staticmethod
    def normalize(text):
        text = text.casefold().strip()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def search(self, question):
        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        key = self.normalize(question)

        if not key:
            return None

        # Exact knowledge match
        answer = self.KNOWLEDGE.get(key)

        if answer:
            return answer

        # Search user-taught knowledge
        return self.learning.get_answer(key)

    def update(self, question, answer):
        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string")

        question = self.normalize(question)

        if not question or not answer.strip():
            raise ValueError("Question and answer cannot be empty")

        return self.learning.learn(question, answer.strip())

    def delete(self, question):
        return self.learning.forget(
            self.normalize(question)
        )

    def get_all(self):
        combined = dict(self.KNOWLEDGE)
        combined.update(self.learning.get_all_knowledge())
        return combined

    def get_statistics(self):
        return {
            "total_entries": len(self.get_all()),
            "built_in_entries": len(self.KNOWLEDGE),
            "learned_entries": len(self.learning)
        }
        
