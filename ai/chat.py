
# ZORA AI CHAT ENGINE
# Creator: Nayan Boro

from ai.dataset import load_data
from ai.config import AI_NAME, CREATOR, LANGUAGES
from ai.memory import ConversationMemory
from ai.context_manager import ContextManager
from ai.generate import TextGenerator


class ZoraAI:

    def __init__(self, generator=None):
        self.name = AI_NAME
        self.creator = CREATOR
        self.data = load_data()
        self.current_language = "English"

        self.memory = ConversationMemory(max_turns=10)
        self.context_manager = ContextManager(
            self.memory,
            max_context_turns=5
        )

        self.generator = generator

    def set_language(self, language):
        if language not in LANGUAGES:
            raise ValueError("Language not supported")

        self.current_language = language

    def set_generator(self, generator):
        if not hasattr(generator, "generate"):
            raise TypeError("Generator must provide generate()")

        self.generator = generator

    def get_prompt_context(self, question):
        return self.context_manager.add_current_message(
            question
        )

    def reply(self, question):

        if not isinstance(question, str) or not question.strip():
            return "Please enter a question."

        original_question = question.strip()
        normalized_question = original_question.casefold()

        answer = None

        # 1. Exact dataset matching
        for item in self.data:
            if (
                item["language"] == self.current_language
                and item["question"].casefold() == normalized_question
            ):
                answer = item["answer"]
                break

        # 2. Partial dataset matching
        if answer is None:
            for item in self.data:
                stored_question = item["question"].casefold()

                if (
                    item["language"] == self.current_language
                    and stored_question in normalized_question
                ):
                    answer = item["answer"]
                    break

        # 3. Context-aware Transformer generation
        if answer is None and self.generator is not None:
            prompt = self.get_prompt_context(original_question)

            try:
                generated_answer = self.generator.generate(prompt)

                if (
                    isinstance(generated_answer, str)
                    and generated_answer.strip()
                ):
                    answer = generated_answer.strip()

            except (RuntimeError, ValueError, FloatingPointError):
                answer = None

        # 4. Safe fallback
        if answer is None:
            answer = "I am still learning. Please teach me!"

        # 5. Save conversation
        self.memory.add_turn(original_question, answer)

        return answer

    def get_memory(self):
        return self.memory.get_history()

    def get_context(self):
        return self.context_manager.build_context()

    def get_context_size(self):
        return self.context_manager.get_context_size()

    def clear_memory(self):
        self.context_manager.clear_context()


def main():

    generator = None

    try:
        generator = TextGenerator().load()
        print("Transformer model loaded!")

    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print("Transformer unavailable:", error)
        print("Using dataset chat mode.")

    ai = ZoraAI(generator=generator)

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

        if question.strip().casefold() == "exit":
            print("Goodbye!")
            break

        if question.strip().casefold() == "clear":
            ai.clear_memory()
            print("Zora: Conversation memory cleared.")
            continue

        print("Zora:", ai.reply(question))


if __name__ == "__main__":
    main()
    
