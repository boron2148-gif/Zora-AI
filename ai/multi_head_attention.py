
import numpy as np


class MultiHeadAttention:

    def __init__(self, dimension, num_heads):

        if dimension <= 0:
            raise ValueError("Dimension must be positive")

        if num_heads <= 0:
            raise ValueError("Number of heads must be positive")

        if dimension % num_heads != 0:
            raise ValueError(
                "Dimension must be divisible by number of heads"
            )

        self.dimension = dimension
        self.num_heads = num_heads
        self.head_dimension = dimension // num_heads

        rng = np.random.default_rng()

        scale = np.sqrt(2.0 / (dimension * 2))

        self.W_q = rng.normal(
            0, scale, (dimension, dimension)
        )

        self.W_k = rng.normal(
            0, scale, (dimension, dimension)
        )

        self.W_v = rng.normal(
            0, scale, (dimension, dimension)
        )

        self.W_o = rng.normal(
            0, scale, (dimension, dimension)
        )

    def _split_heads(self, x):

        seq_len = x.shape[0]

        x = x.reshape(
            seq_len,
            self.num_heads,
            self.head_dimension
        )

        return x.transpose(1, 0, 2)

    def _attention(self, q, k, v):

        scores = np.matmul(
            q, k.transpose(0, 2, 1)
        ) / np.sqrt(self.head_dimension)

        scores -= np.max(
            scores, axis=-1, keepdims=True
        )

        weights = np.exp(scores)

        weights /= np.sum(
            weights, axis=-1, keepdims=True
        )

        return np.matmul(weights, v)

    def forward(self, inputs):

        x = np.asarray(inputs, dtype=float)

        if x.ndim != 2:
            raise ValueError(
                "Input must be a 2D array"
            )

        if x.shape[0] == 0:
            raise ValueError(
                "Input sequence cannot be empty"
            )

        if x.shape[1] != self.dimension:
            raise ValueError(
                "Input dimension mismatch"
            )

        if not np.all(np.isfinite(x)):
            raise ValueError(
                "Input must contain finite values"
            )

        q = self._split_heads(x @ self.W_q)
        k = self._split_heads(x @ self.W_k)
        v = self._split_heads(x @ self.W_v)

        attended = self._attention(q, k, v)

        seq_len = x.shape[0]

        combined = attended.transpose(
            1, 0, 2
        ).reshape(seq_len, self.dimension)

        return combined @ self.W_o
