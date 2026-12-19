# ZORA AI TRANSFORMER
# Phase 1: Self-Attention
# Creator: Nayan Boro

import math


class SelfAttention:

    def __init__(self, dimension):
        if dimension < 1:
            raise ValueError("Dimension must be positive")

        self.dimension = dimension

    def softmax(self, values):

        maximum = max(values)

        exponentials = [
            math.exp(value - maximum)
            for value in values
        ]

        total = sum(exponentials)

        return [
            value / total
            for value in exponentials
        ]

    def forward(self, queries, keys, values):

        if not queries or not keys or not values:
            raise ValueError("Inputs cannot be empty")

        if len(keys) != len(values):
            raise ValueError("Keys and values length mismatch")

        output = []

        for query in queries:

            if len(query) != self.dimension:
                raise ValueError("Query dimension mismatch")

            scores = []

            for key in keys:

                if len(key) != self.dimension:
                    raise ValueError("Key dimension mismatch")

                score = sum(
                    q * k
                    for q, k in zip(query, key)
                )

                score /= math.sqrt(self.dimension)

                scores.append(score)

            weights = self.softmax(scores)

            result = []

            value_dimension = len(values[0])

            for index in range(value_dimension):

                result.append(
                    sum(
                        weights[position] * values[position][index]
                        for position in range(len(values))
                    )
                )

            output.append(result)

        return output


if __name__ == "__main__":

    attention = SelfAttention(dimension=2)

    queries = [
        [1.0, 0.0],
        [0.0, 1.0]
    ]

    keys = [
        [1.0, 0.0],
        [0.0, 1.0]
    ]

    values = [
        [2.0, 1.0],
        [1.0, 3.0]
    ]

    result = attention.forward(
        queries,
        keys,
        values
    )

    print("Zora AI Self-Attention")
    print("Creator: Nayan Boro")
    print("Output:", result)
  
