
# Zora AI Tokenizer
# Creator: Nayan Boro

class Tokenizer:

    def __init__(self):
        self.vocabulary = {}

    def build_vocabulary(self, texts):
        words = set()

        for text in texts:
            for word in text.lower().split():
                words.add(word)

        self.vocabulary = {
            word: index + 1
            for index, word in enumerate(sorted(words))
        }

    def encode(self, text):
        return [
            self.vocabulary.get(word.lower(), 0)
            for word in text.split()
        ]

    def decode(self, tokens):
        reverse = {
            index: word
            for word, index in self.vocabulary.items()
        }

        return " ".join(
            reverse.get(token, "<unknown>")
            for token in tokens
        )
