
# ZORA AI CHAT ENGINE
# Creator: Nayan Boro

from ai.dataset import load_data
from ai.config import AI_NAME, CREATOR, LANGUAGES, BASE_DIR, DATA_DIR
from ai.persistent_memory import PersistentMemory
from ai.personal_memory import PersonalMemory
from ai.context_manager import ContextManager
from ai.generate import TextGenerator
from ai.learning import LearningSystem
from ai.knowledge_manager import KnowledgeManager
from ai.response_ranker import ResponseRanker
from ai.intent_detector import IntentDetector
from ai.agent import AgentEngine
import re
from pathlib import Path


class ZoraAI:

    MIN_MATCH_SCORE = 0.60

    def __init__(
        self,
        generator=None,
        memory_path=None,
        learning_path=None,
        personal_memory_path=None
    ):
        self.name = AI_NAME
        self.creator = CREATOR
        self.data = load_data()
        self.current_language = "English"

        if memory_path is None:
            memory_path = DATA_DIR / "chat_memory.json"

        if learning_path is None:
            learning_path = DATA_DIR / "learned_data.json"

        self.memory = PersistentMemory(file_path=memory_path)

        if personal_memory_path is None:
            personal_memory_path = Path(memory_path).parent / "personal_memory.json"
        self.personal_memory = PersonalMemory(file_path=personal_memory_path)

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
        self.agent = AgentEngine()
        self.generator = generator

    def set_language(self, language):
        if not isinstance(language, str):
            raise TypeError("Language must be a string")

        language = language.strip().title()

        if language not in LANGUAGES:
            raise ValueError("Language not supported")

        self.current_language = language
        return True

    def set_generator(self, generator):
        if not callable(getattr(generator, "generate", None)):
            raise TypeError("Generator must provide generate()")

        self.generator = generator
        return True

    def learn(self, question, answer):
        return self.knowledge_manager.update(question, answer)

    def _get_contextual_answer(self, question):
        """Recall durable personal facts before checking recent conversation."""
        saved_fact = self.personal_memory.recall_question(question)
        if saved_fact:
            fact_name, value = saved_fact
            if fact_name == "name":
                return "Your name is " + value + "."
            if fact_name.startswith("favourite "):
                return "Your " + fact_name + " is " + value + "."
            return "Your " + fact_name + " is " + value + "."

        normalized = self._normalize_question(question)

        fact_questions = {
            "name": ("what is my name", "whats my name", "tell me my name"),
            "favourite project": (
                "what is my favourite project",
                "what is my favorite project",
                "tell me my favourite project",
                "tell me my favorite project",
            ),
        }

        for fact_name, question_variants in fact_questions.items():
            if normalized in question_variants:
                patterns = {
                    "name": re.compile(
                        r"\bmy name is\s+(.+?)[.!?]*$", re.IGNORECASE
                    ),
                    "favourite project": re.compile(
                        r"\bmy favou?rite project is\s+(.+?)[.!?]*$",
                        re.IGNORECASE,
                    ),
                }
                for turn in reversed(self.memory.get_history()):
                    user_text = turn.get("user", "")
                    if not isinstance(user_text, str):
                        continue
                    match = patterns[fact_name].search(user_text.strip())
                    if match:
                        value = match.group(1).strip()
                        if value:
                            if fact_name == "name":
                                return "Your name is " + value + "."
                            return "Your favourite project is " + value + "."

        return None

    def _get_personal_fact_acknowledgement(self, question):
        """Save explicitly shared personal facts and acknowledge them."""
        remembered = self.personal_memory.remember_statement(question)
        if remembered:
            fact_name, value = remembered
            if fact_name == "name":
                return "Nice to meet you, " + value + "!"
            if fact_name.startswith("favourite "):
                return "I'll remember that your " + fact_name + " is " + value + "."
            return "I'll remember that your " + fact_name + " is " + value + "."

        patterns = (
            (r"^my name is\s+(.+?)[.!?]*$", "Nice to meet you, {}!"),
            (
                r"^my favou?rite project is\s+(.+?)[.!?]*$",
                "I'll remember that your favourite project is {}.",
            ),
        )
        cleaned = question.strip()
        for pattern, response in patterns:
            match = re.match(pattern, cleaned, flags=re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                if value:
                    return response.format(value)
        return None


    def get_prompt_context(self, question):
        return self.context_manager.add_current_message(question)

    def detect_intent(self, question):
        return self.intent_detector.detect(question)

    @staticmethod
    def _normalize_question(question):
        """Normalize spacing, case, and punctuation for robust matching."""
        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        normalized = question.casefold().strip()
        normalized = re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)
        return " ".join(normalized.split())

    def _get_exact_dataset_answer(self, question):
        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        normalized = self._normalize_question(question)
        if not normalized:
            return None

        # Prefer the selected language, but also recognize an exact
        # multilingual dataset entry when the browser selector is left on Auto
        # or another language. This prevents the generator from overriding
        # known exact answers such as Hindi and Bodo examples.
        for item in self.data:
            if (
                isinstance(item, dict)
                and item.get("language") == self.current_language
                and isinstance(item.get("question"), str)
                and isinstance(item.get("answer"), str)
                and self._normalize_question(item["question"]) == normalized
            ):
                return item["answer"]

        exact_matches = [
            item for item in self.data
            if (
                isinstance(item, dict)
                and item.get("language") in LANGUAGES
                and isinstance(item.get("question"), str)
                and isinstance(item.get("answer"), str)
                and self._normalize_question(item["question"]) == normalized
            )
        ]

        # Switch language only when the exact question uniquely identifies
        # one language entry; otherwise keep the user's selected language.
        if len(exact_matches) == 1:
            match = exact_matches[0]
            self.current_language = match["language"]
            return match["answer"]

        return None
    def _get_dataset_answer(self, question):
        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        normalized = question.strip().casefold()

        if not normalized:
            return None

        # Exact match first, before fuzzy ranking.
        for item in self.data:
            if (
                isinstance(item, dict)
                and item.get("language") == self.current_language
                and isinstance(item.get("question"), str)
                and isinstance(item.get("answer"), str)
                and item["question"].strip().casefold() == normalized
            ):
                return item["answer"]
        candidates = [
            item for item in self.data
            if isinstance(item, dict)
            and item.get("language") == self.current_language
            and isinstance(item.get("question"), str)
            and isinstance(item.get("answer"), str)
        ]


        if not candidates:
            return None

        # 2. Rank similar questions
        questions = [
            item["question"] for item in candidates
        ]

        ranked = self.response_ranker.rank(
            question.strip(),
            questions
        )

        if not isinstance(ranked, list) or not ranked:
            return None

        best = ranked[0]

        if not isinstance(best, dict):
            return None

        score = best.get("score", 0)

        # Reject invalid and weak matches
        if not isinstance(score, (int, float)):
            return None

        if score < self.MIN_MATCH_SCORE:
            return None

        # If two candidates are almost equally relevant, abstain rather than
        # returning a confident-looking answer to the wrong topic.
        if len(ranked) > 1:
            second = ranked[1]
            second_score = second.get("score", 0) if isinstance(second, dict) else 0
            if (
                not isinstance(second_score, (int, float))
                or score - second_score < 0.08
            ):
                return None

        best_question = best.get("response")

        if not isinstance(best_question, str):
            return None

        # 3. Find the original dataset answer
        for item in candidates:
            if item["question"] == best_question:
                return item["answer"]

        return None

    @staticmethod
    def _is_usable_generated_answer(answer):
        """Reject collapsed or fragmentary model output such as 'who' or 'i'."""
        if not isinstance(answer, str):
            return False

        cleaned = answer.strip()
        if not cleaned:
            return False

        words = re.findall(r"\w+", cleaned, flags=re.UNICODE)

        # Very short one-word generations are usually decoding failures.
        # Exact dataset and learned answers are checked before generation.
        return len(words) >= 2

    def reply(self, question):
        if not isinstance(question, str) or not question.strip():
            return "Please enter a question."

        original_question = question.strip()

        # 1. Detect intent
        self.detect_intent(original_question)

        answer = None

        # 2. Personal facts shared in the current conversation.
        answer = self._get_personal_fact_acknowledgement(original_question)

        # 3. Recall facts from recent conversation history.
        if answer is None:
            answer = self._get_contextual_answer(original_question)

        # 4. Use a safe local agent tool for supported tasks.
        if answer is None:
            answer = self.agent.run(original_question)

        # 4. Exact dataset answers have highest priority.
        if answer is None:
            try:
                answer = self._get_exact_dataset_answer(original_question)
            except (TypeError, ValueError, KeyError):
                answer = None

        # 5. Search learned and built-in knowledge before fuzzy matching.
        if answer is None:
            try:
                answer = self.knowledge_manager.search(original_question)
            except (TypeError, ValueError):
                answer = None

        # 6. Use fuzzy dataset matching only for sufficiently close questions.
        if answer is None:
            try:
                answer = self._get_dataset_answer(original_question)
            except (TypeError, ValueError, KeyError):
                answer = None

        # 7. Generate an answer
        if answer is None and self.generator is not None:
            try:
                prompt = self.get_prompt_context(original_question)
                generated = self.generator.generate(prompt)

                if self._is_usable_generated_answer(generated):
                    answer = generated.strip()

            except Exception:
                answer = None

        # 8. Fallback
        if answer is None:
            answer = "I am still learning. Please teach me!"

        # 9. Save conversation
        self.memory.add_turn(
            original_question,
            answer
        )

        return answer

    def get_memory(self):
        return self.memory.get_history()

    def get_context(self):
        return self.context_manager.build_context()

    def clear_memory(self):
        self.context_manager.clear_context()
        return True

    def forget_personal_fact(self, fact_name):
        """Forget one saved personal fact without clearing chat history."""
        return self.personal_memory.forget(fact_name)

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
            language = input(
                "Choose language (English/Hindi/Bodo): "
            ).strip()

            ai.set_language(language)
            break

        except ValueError:
            print("Unsupported language!")

        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

    while True:
        try:
            question = input("\nYou: ")

        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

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
