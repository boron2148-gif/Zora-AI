import numpy as np


class PositionalEncoding:
    def __init__(self, dimension, max_length=512):
        if dimension <= 0:
            raise ValueError("Dimension must be positive")

        if max_length <= 0:
            raise ValueError("Maximum length must be positive")

        self.dimension = dimension
        self.max_length = max_length

        self.encoding = self._create_encoding()

    def _create_encoding(self):
        position = np.arange(self.max_length)[:, np.newaxis]

        div_term = np.exp(
            np.arange(0, self.dimension, 2)
            * -(np.log(10000.0) / self.dimension)
        )

        encoding = np.zeros(
            (self.max_length, self.dimension)
        )

        encoding[:, 0::2] = np.sin(position * div_term)

        odd_size = encoding[:, 1::2].shape[1]
        encoding[:, 1::2] = np.cos(
            position * div_term[:odd_size]
        )

        return encoding

    def forward(self, embeddings):
        embeddings = np.asarray(embeddings, dtype=float)

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a 2D array"
            )

        sequence_length = embeddings.shape[0]

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                "Embedding dimension does not match"
            )

        if sequence_length > self.max_length:
            raise ValueError(
                "Sequence exceeds maximum length"
            )

        return embeddings + self.encoding[:sequence_length]

    def get_encoding(self, position):
        if position < 0 or position >= self.max_length:
            raise IndexError("Position out of range")

        return self.encoding[position].copy()
      
