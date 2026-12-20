
import json
import unicodedata


class Tokenizer:
    PAD = "<pad>"
    UNK = "<unk>"
    BOS = "<bos>"
    EOS = "<eos>"

    SPECIAL_TOKENS = (PAD, UNK, BOS, EOS)

    NO_SPACE_BEFORE = set(".,!?;:%)]}»।॥")
    NO_SPACE_AFTER = set("([{«")

    def __init__(self):
        self.vocabulary = {
            self.PAD: 0,
            self.UNK: 1,
            self.BOS: 2,
            self.EOS: 3,
        }

    @staticmethod
    def normalize(text):
        if not isinstance(text, str):
            raise TypeError("Text must be a string")
        return unicodedata.normalize("NFKC", text).lower()

    def tokenize(self, text):
        text = self.normalize(text)
        tokens = []
        current = []

        for i, char in enumerate(text):
            category = unicodedata.category(char)

            if category[0] in ("L", "N"):
                current.append(char)

            elif category[0] == "M" and current:
                current.append(char)

            elif char in ("'", "’") and current:
                if i + 1 < len(text):
                    next_category = unicodedata.category(text[i + 1])
                    if next_category[0] in ("L", "N"):
                        current.append(char)
                    else:
                        tokens.append("".join(current))
                        current = []
                        tokens.append(char)
                else:
                    tokens.append("".join(current))
                    current = []
                    tokens.append(char)

            else:
                if current:
                    tokens.append("".join(current))
                    current = []

                if not char.isspace():
                    tokens.append(char)

        if current:
            tokens.append("".join(current))

        return tokens

    def build_vocabulary(self, texts):
        words = set()

        for text in texts:
            words.update(self.tokenize(text))

        for word in sorted(words):
            if word not in self.SPECIAL_TOKENS:
                if word not in self.vocabulary:
                    self.vocabulary[word] = len(self.vocabulary)

    def encode(self, text, add_special_tokens=False):
        tokens = self.tokenize(text)

        token_ids = [
            self.vocabulary.get(word, self.vocabulary[self.UNK])
            for word in tokens
        ]

        if add_special_tokens:
            token_ids = (
                [self.vocabulary[self.BOS]]
                + token_ids
                + [self.vocabulary[self.EOS]]
            )

        return token_ids

    def decode(self, tokens):
        reverse = {
            index: word
            for word, index in self.vocabulary.items()
        }

        words = []

        for token in tokens:
            word = reverse.get(int(token), self.UNK)

            if word not in self.SPECIAL_TOKENS:
                words.append(word)

        result = ""

        for word in words:
            if not result:
                result = word
            elif word in self.NO_SPACE_BEFORE:
                result += word
            elif result[-1:] in self.NO_SPACE_AFTER:
                result += word
            else:
                result += " " + word

        return result

    def save(self, path):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                self.vocabulary,
                file,
                ensure_ascii=False,
                indent=4
            )

    def load(self, path):
        with open(path, "r", encoding="utf-8") as file:
            vocabulary = json.load(file)

        if not isinstance(vocabulary, dict):
            raise ValueError("Invalid vocabulary format")

        if any(
            token not in vocabulary
            for token in self.SPECIAL_TOKENS
        ):
            raise ValueError("Missing special tokens")

        indices = [int(index) for index in vocabulary.values()]

        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate vocabulary IDs")

        if set(indices) != set(range(len(indices))):
            raise ValueError("Vocabulary IDs must be continuous")

        self.vocabulary = {
            word: int(index)
            for word, index in vocabulary.items()
        }
        
