
# ZORA AI RESPONSE RANKER
# Creator: Nayan Boro

import re
from collections import Counter


class ResponseRanker:

    def __init__(self, min_score=0.0):
        if not isinstance(min_score, (int, float)):
            raise TypeError("min_score must be a number")

        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        self.min_score = float(min_score)

    def tokenize(self, text):
        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        return re.findall(r"\b\w+\b", text.casefold())

    STOP_WORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can",
        "could", "did", "do", "does", "for", "from", "had", "has",
        "have", "how", "i", "in", "is", "it", "may", "me", "of",
        "on", "or", "our", "please", "should", "that", "the", "their",
        "them", "there", "these", "they", "this", "to", "us", "was",
        "we", "were", "what", "when", "where", "which", "who", "why",
        "will", "with", "would", "you", "your"
    }

    def _content_tokens(self, text):
        return [
            token for token in self.tokenize(text)
            if token not in self.STOP_WORDS
        ]

    def score(self, query, response):
        # Ignore common question words so topic words drive retrieval.
        query_tokens = self._content_tokens(query)
        response_tokens = self._content_tokens(response)

        if not query_tokens or not response_tokens:
            return 0.0

        query_counts = Counter(query_tokens)
        response_counts = Counter(response_tokens)

        overlap = sum(
            min(count, response_counts[token])
            for token, count in query_counts.items()
        )

        precision = overlap / sum(response_counts.values())
        recall = overlap / sum(query_counts.values())

        if precision + recall == 0:
            return 0.0

        return 2 * precision * recall / (precision + recall)

    def rank(self, query, responses):
        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not isinstance(responses, (list, tuple)):
            raise TypeError("Responses must be a list or tuple")

        ranked = []

        for response in responses:
            if not isinstance(response, str):
                raise TypeError("Every response must be a string")

            response = response.strip()

            if not response:
                continue

            ranked.append({
                "response": response,
                "score": self.score(query, response)
            })

        # Prefer the shortest answer when scores tie; this makes an exact
        # concise match rank above a longer answer with the same topic words.
        ranked.sort(
            key=lambda item: (
                item["score"],
                -len(self._content_tokens(item["response"]))
            ),
            reverse=True
        )

        return ranked

    def best_response(self, query, responses):
        ranked = self.rank(query, responses)

        if not ranked:
            return None

        if ranked[0]["score"] < self.min_score:
            return None

        return ranked[0]["response"]
