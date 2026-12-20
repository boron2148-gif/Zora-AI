
# ZORA AI CHAT ENGINE
# Creator: Nayan Boro

from ai.dataset import load_data
from ai.config import AI_NAME, CREATOR, LANGUAGES, BASE_DIR
from ai.persistent_memory import PersistentMemory
from ai.context_manager import ContextManager
from ai.generate import TextGenerator
from ai.learning import LearningSystem
from ai.knowledge_manager import KnowledgeManager
from ai.response_ranker import ResponseRanker
from ai.intent_detector import IntentDetector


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

        self.knowledge_manager = KnowledgeManager(
            learning=self.learning
        )

        self.response_ranker = ResponseRanker()
        self.intent_detector = IntentDetector()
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
        return self.knowledge_manager.update(question, answer)

    def get_prompt_context(self, question):
        return self.context_manager.add_current_message(question)

    def detect_intent(self, question):
        return self.intent_detector.detect(question)

    def _get_dataset_answer(self, question):
        normalized = question.casefold()

        # Exact match has highest priority
        for item in self.data:
            if (
                item["language"] == self.current_language
                and item["question"].casefold() == normalized
            ):
                return item["answer"]

        # Rank candidate questions
        candidates = [
            item for item in self.data
            if item["language"] == self.current_language
        ]

        if not candidates:
            return None

        candidate_questions = [
            item["question"] for item in candidates
        ]

        ranked = self.response_ranker.rank(
            question,
            candidate_questions
        )

        if not ranked or ranked[0]["score"] <= 0:
            return None

        best_question = ranked[0]["response"]

        for item in candidates:
            if item["question"] == best_question:
                return item["answer"]

        return None

    def reply(self, question):
        if not isinstance(question, str) or not question.strip():
            return "Please enter a question."

        original_question = question.strip()

        self.detect_intent(original_question)

        # 1. Dataset matching with ranking
        answer = self._get_dataset_answer(original_question)

        # 2. Learned knowledge search
        if answer is None:
            answer = self.knowledge_manager.search(
                original_question
            )

        # 3. Transformer generation
        if answer is None and self.generator is not None:
            prompt = self.get_prompt_context(original_question)

            try:
                generated = self.generator.generate(prompt)

                if isinstance(generated, str) and generated.strip():
                    answer = generated.strip()

            except Exception:
                answer = None

        # 4. Safe fallback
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
        try:
            ai.set_language(
                input("Choose language (English/Hindi/Bodo): ").strip().title()
            )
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
            new_question = input("Question: ")
            new_answer = input("Answer: ")

            try:
                ai.learn(new_question, new_answer)
                print("Zora: Learned successfully!")
            except (ValueError, TypeError) as error:
                print("Zora:", error)

            continue

        print("Intent:", ai.detect_intent(question))
        print("Zora:", ai.reply(question))


if __name__ == "__main__":
    main()
    
