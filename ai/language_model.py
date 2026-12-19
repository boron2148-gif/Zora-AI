
# ZORA AI LANGUAGE MODEL
# Phase 1: N-gram Text Prediction
# Creator: Nayan Boro

from collections import defaultdict, Counter


class ZoraLanguageModel:

    def __init__(self, order=2):
        if order < 1:
            raise ValueError("Order must be at least 1")

        self.order = order
        self.model = defaultdict(Counter)
        self.vocabulary = set()

    def train(self, texts):

        self.model.clear()
        self.vocabulary.clear()

        for text in texts:

            tokens = text.lower().split()

            if not tokens:
                continue

            self.vocabulary.update(tokens)

            padded = ["<start>"] * self.order + tokens + ["<end>"]

            for index in range(self.order, len(padded)):

                context = tuple(
                    padded[index - self.order:index]
                )

                next_word = padded[index]

                self.model[context][next_word] += 1

        return len(self.model)

    def predict_next(self, text):

        tokens = text.lower().split()

        context = tuple(
            (["<start>"] * self.order + tokens)[-self.order:]
        )

        predictions = self.model.get(context)

        if not predictions:
            return None

        return predictions.most_common(1)[0][0]

    def generate(self, prompt, max_words=20):

        if max_words < 1:
            return prompt.strip()

        result = prompt.lower().split()

        for _ in range(max_words):

            next_word = self.predict_next(" ".join(result))

            if next_word is None or next_word == "<end>":
                break

            result.append(next_word)

        return " ".join(result)


if __name__ == "__main__":

    model = ZoraLanguageModel(order=2)

    training_texts = [
        "hello welcome to zora ai",
        "zora ai is learning language",
        "hello how are you",
        "i am learning language"
    ]

    model.train(training_texts)

    print("Zora AI Language Model")
    print("Creator: Nayan Boro")
    print("Prediction:", model.predict_next("hello welcome"))
    print("Generated:", model.generate("hello welcome"))
