
# Zora AI Tokenizer
# Creator: Nayan Boro

import json


class Tokenizer:

    PAD = "<pad>"
    UNK = "<unk>"
    BOS = "<bos>"
    EOS = "<eos>"

    def __init__(self):
        self.vocabulary = {
            self.PAD: 0,
            self.UNK: 1,
            self.BOS: 2,
            self.EOS: 3
        }

    def build_vocabulary(self, texts):

        words = set()

        for text in texts:
            for word in text.lower().split():
                words.add(word)

        special_tokens = {
            self.PAD,
            self.UNK,
            self.BOS,
            self.EOS
        }

        for word in sorted(words):
            if word not in special_tokens:
                if word not in self.vocabulary:
                    self.vocabulary[word] = len(self.vocabulary)

    def encode(self, text, add_special_tokens=False):

        tokens = [
            self.vocabulary.get(word.lower(), 1)
            for word in text.split()
        ]

        if add_special_tokens:
            tokens = [self.vocabulary[self.BOS]] + tokens
            tokens.append(self.vocabulary[self.EOS])

        return tokens

    def decode(self, tokens):

        reverse = {
            index: word
            for word, index in self.vocabulary.items()
        }

        ignored = {
            self.PAD,
            self.BOS,
            self.EOS
        }

        words = []

        for token in tokens:
            word = reverse.get(token, self.UNK)

            if word not in ignored:
                words.append(word)

        return " ".join(words)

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

        self.vocabulary = {
            word: int(index)
            for word, index in vocabulary.items()
        }
        
