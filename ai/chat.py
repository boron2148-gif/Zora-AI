
# ZORA AI CHAT ENGINE
# Creator: Nayan Boro

from ai.dataset import load_data
from ai.config import AI_NAME, CREATOR, LANGUAGES, BASE_DIR
from ai.persistent_memory import PersistentMemory
from ai.context_manager import ContextManager


class ZoraAI:

    def __init__(self):
        self.name = AI_NAME
        self.creator = CREATOR
        self.data = load_data()
        self.current_language = "English"

        memory_path = BASE_DIR / "data" / "chat_memory.json"

        self.memory = PersistentMemory(file_path=memory_path)
        self.context_manager = ContextManager(
            self.memory,
            max_context_turns=5
        )

    def set_language(self, language):
        if language not in LANGUAGES:
            raise ValueError("Language not supported")

        self.current_language = language

    def reply(self, question):

        if not isinstance(question, str) or not question.strip():
            return "Please enter a question."

        original_question = question.strip()
        normalized_question = original_question.casefold()

        answer = None

        # Exact question matching
        for item in self.data:
            if (
                item["language"] == self.current_language
                and item["question"].casefold() == normalized_question
            ):
                answer = item["answer"]
                break

        # Partial question matching
        if answer is None:
            for item in self.data:
                stored_question = item["question"].casefold()

                if (
                    item["language"] == self.current_language
                    and stored_question in normalized_question
                ):
                    answer = item["answer"]
                    break

        # Unknown question
        if answer is None:
            answer = "I am still learning. Please teach me!"

        # Save conversation
        self.memory.add_turn(original_question, answer)

        return answer

    def get_memory(self):
        return self.memory.get_history()

    def get_context(self):
        return self.context_manager.build_context()

    def get_prompt_context(self, question):
        return self.context_manager.add_current_message(question)

    def clear_memory(self):
        self.context_manager.clear_context()

    def get_context_size(self):
        return self.context_manager.get_context_size()


if __name__ == "__main__":

    ai = ZoraAI()

    print("Welcome to", ai.name)
    print("Created by", ai.creator)

    while True:
        print("\nLanguages: English, Hindi, Bodo")
        language = input("Choose language: ").strip().title()

        try:
            ai.set_language(language)
            break
        except ValueError:
            print("Unsupported language!")

    while True:
        question = input("\nYou: ")
        command = question.strip().casefold()

        if command == "exit":
            print("Goodbye!")
            break

        if command == "clear":
            ai.clear_memory()
            print("Zora: Conversation memory cleared.")
            continue

        if command == "history":
            print(ai.get_context() or "No conversation history.")
            continue

        print("Zora:", ai.reply(question))
