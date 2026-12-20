
# ZORA AI HYBRID CHAT ENGINE
# Creator: Nayan Boro

from ai.dataset import load_data
from ai.config import AI_NAME, CREATOR, LANGUAGES
from ai.generate import TextGenerator


class ZoraAI:

    def __init__(self, use_transformer=True):

        self.name = AI_NAME
        self.creator = CREATOR
        self.data = load_data()

        self.current_language = "English"
        self.generator = None

        if use_transformer:
            try:
                self.generator = TextGenerator().load()
                print("Transformer connected successfully!")
            except Exception as error:
                print("Transformer unavailable:", error)
                print("Dataset mode will be used.")

    def set_language(self, language):

        if language not in LANGUAGES:
            raise ValueError("Language not supported")

        self.current_language = language

    def dataset_reply(self, question):

        question = question.casefold().strip()

        # Exact matching
        for item in self.data:

            if (
                item["language"] == self.current_language
                and item["question"].casefold().strip() == question
            ):
                return item["answer"]

        # Partial matching
        for item in self.data:

            stored_question = item["question"].casefold().strip()

            if (
                item["language"] == self.current_language
                and stored_question in question
            ):
                return item["answer"]

        return None

    def reply(self, question):

        if not isinstance(question, str) or not question.strip():
            return "Please enter a question."

        question = question.strip()

        # First: Dataset matching
        answer = self.dataset_reply(question)

        if answer:
            return answer

        # Second: Transformer generation
        if self.generator is not None:
            try:
                answer = self.generator.generate(question)

                if answer and answer.strip():
                    return answer.strip()

            except Exception as error:
                print("Generation error:", error)

        return "I am still learning. Please teach me!"

    def start(self):

        print("\n" + "=" * 40)
        print("Welcome to", self.name)
        print("Created by", self.creator)
        print("=" * 40)

        print("\nLanguages: English, Hindi, Bodo")

        while True:

            language = input("Choose language: ").strip().title()

            try:
                self.set_language(language)
                break

            except ValueError:
                print("Unsupported language. Try again.")

        print("\nZora AI is ready!")
        print("Type 'exit' to stop.\n")

        while True:

            question = input("You: ").strip()

            if question.casefold() in ("exit", "quit"):
                print("Zora: Goodbye!")
                break

            answer = self.reply(question)

            print("Zora:", answer)


if __name__ == "__main__":

    ai = ZoraAI()
    ai.start()
    
