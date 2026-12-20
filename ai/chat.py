
# ZORA AI CHAT ENGINE
# Creator: Nayan Boro

from ai.dataset import load_data
from ai.config import AI_NAME, CREATOR, LANGUAGES, BASE_DIR
from ai.persistent_memory import PersistentMemory
from ai.context_manager import ContextManager
from ai.generate import TextGenerator
from ai.learning import LearningSystem


class ZoraAI:

    def __init__(
        self,
        generator=None,
        memory_path=None,
        learning_path=None
    ):
        self.name = AI_NAME
        self.creator = CREATOR
        self.data = load_data()
        self.current_language = "English"

        if memory_path is None:
            memory_path = BASE_DIR / "data" / "chat_memory.json"

        if learning_path is None:
            learning_path = BASE_DIR / "data" / "learned_data.json"

        self.memory = PersistentMemory(file_path=memory_path)

        self.context_manager = ContextManager(
            self.memory,
            max_context_turns=5
        )

        self.learning = LearningSystem(file_path=learning_path)
        self.generator = generator

    def set_language(self, language):
        if language not in LANGUAGES:
            raise ValueError("Language not supported")

        self.current_language = language

    def set_generator(self, generator):
        if not callable(getattr(generator, "generate", None)):
            raise TypeError("Generator must provide generate()")

        self.generator = generator

    def learn(self, question, answer):
        return self.learning.learn(question, answer)

    def get_learned_answer(self, question):
        return self.learning.get_answer(question)

    def get_prompt_context(self, question):
        return self.context_manager.add_current_message(question)

    def reply(self, question):
        if not isinstance(question, str) or not question.strip():
            return "Please enter a question."

        original_question = question.strip()
        normalized_question = original_question.casefold()
        answer = None

        # Exact dataset matching
        for item in self.data:
            if (
                item["language"] == self.current_language
                and item["question"].casefold() == normalized_question
            ):
                answer = item["answer"]
                break

        # Partial dataset matching
        if answer is None:
            for item in self.data:
                stored_question = item["question"].casefold()

                if (
                    item["language"] == self.current_language
                    and stored_question in normalized_question
                ):
                    answer = item["answer"]
                    break

        # Learned knowledge matching
        if answer is None:
            answer = self.learning.get_answer(original_question)

        # Transformer generation
        if answer is None and self.generator is not None:
            prompt = self.get_prompt_context(original_question)

            try:
                generated = self.generator.generate(prompt)

                if isinstance(generated, str) and generated.strip():
                    answer = generated.strip()

            except Exception:
                answer = None

        # Fallback
        if answer is None:
            answer = "I am still learning. Please teach me!"

        self.memory.add_turn(original_question, answer)

        return answer

    def get_memory(self):
        return self.memory.get_history()

    def get_context(self):
        return self.context_manager.build_context()

    def clear_memory(self):
        self.context_manager.clear_context()

    def get_context_size(self):
        return self.context_manager.get_context_size()


def main():
    generator = None

    try:
        generator = TextGenerator().load()
        print("Transformer model loaded!")
    except Exception as error:
        print("Transformer unavailable:", error)

    ai = ZoraAI(generator=generator)

    print("Welcome to", ai.name)
    print("Created by", ai.creator)

    while True:
        language = input(
            "Choose language (English/Hindi/Bodo): "
        ).strip().title()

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
            print("Zora: Memory cleared.")
            continue

        if command == "history":
            print(ai.get_context() or "No conversation history.")
            continue

        if command == "teach":
            new_question = input("Question to teach: ")
            new_answer = input("Correct answer: ")

            try:
                ai.learn(new_question, new_answer)
                print("Zora: I learned this successfully!")
            except (TypeError, ValueError) as error:
                print("Zora:", error)

            continue

        print("Zora:", ai.reply(question))


if __name__ == "__main__":
    main()
