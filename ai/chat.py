# ZORA AI CHAT ENGINE
# Creator: Nayan Boro

from ai.dataset import load_data
from ai.config import AI_NAME, CREATOR, LANGUAGES
from ai.memory import ConversationMemory


class ZoraAI:

    def __init__(self):
        self.name = AI_NAME
        self.creator = CREATOR
        self.data = load_data()
        self.current_language = "English"
        self.memory = ConversationMemory(max_turns=10)

    def set_language(self, language):

        if language not in LANGUAGES:
            raise ValueError("Language not supported")

        self.current_language = language

    def reply(self, question):

        if not isinstance(question, str) or not question.strip():
            return "Please enter a question."

        original_question = question.strip()
        question = original_question.casefold()

        answer = None

        # Exact question matching
        for item in self.data:

            if (
                item["language"] == self.current_language
                and item["question"].casefold() == question
            ):
                answer = item["answer"]
                break

        # Partial question matching
        if answer is None:

            for item in self.data:
                stored_question = item["question"].casefold()

                if (
                    item["language"] == self.current_language
                    and stored_question in question
                ):
                    answer = item["answer"]
                    break

        # Unknown question
        if answer is None:
            answer = "I am still learning. Please teach me!"

        # Save conversation in memory
        self.memory.add_turn(original_question, answer)

        return answer

    def get_memory(self):
        return self.memory.get_history()

    def get_context(self):
        return self.memory.get_context()

    def clear_memory(self):
        self.memory.clear()


if __name__ == "__main__":

    ai = ZoraAI()

    print("Welcome to", ai.name)
    print("Created by", ai.creator)

    while True:

        print("\nLanguages: English, Hindi, Bodo")
        language = input("Choose language: ").strip().title()

        try:
            ai.set_language(language)
        except ValueError:
            print("Unsupported language!")
            continue

        break

    while True:

        question = input("\nYou: ")

        if question.strip().casefold() == "exit":
            print("Goodbye!")
            break

        if question.strip().casefold() == "clear":
            ai.clear_memory()
            print("Zora: Conversation memory cleared.")
            continue

        print("Zora:", ai.reply(question))
        
