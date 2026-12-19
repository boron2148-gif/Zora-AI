
import numpy as np


class MultiHeadAttention:

    def __init__(self, dimension, num_heads, seed=None):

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

        rng = np.random.default_rng(seed)
        scale = np.sqrt(1.0 / dimension)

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

    def _attention(self, q, k, v, causal=False):

        scores = np.matmul(
            q, k.transpose(0, 2, 1)
        ) / np.sqrt(self.head_dimension)

        if causal:
            q_len = q.shape[1]
            k_len = k.shape[1]

            if q_len != k_len:
                raise ValueError(
                    "Causal self-attention requires equal sequence lengths"
                )

            mask = np.triu(
                np.ones((q_len, k_len), dtype=bool),
                k=1
            )

            scores = np.where(mask, -1e9, scores)

        scores -= np.max(
            scores, axis=-1, keepdims=True
        )

        weights = np.exp(scores)
        weights /= np.sum(
            weights, axis=-1, keepdims=True
        )

        return np.matmul(weights, v)

    def forward(self, inputs, key_value=None, causal=False):

        x = np.asarray(inputs, dtype=float)

        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("Invalid input sequence")

        if x.shape[1] != self.dimension:
            raise ValueError("Input dimension mismatch")

        if not np.all(np.isfinite(x)):
            raise ValueError("Input must be finite")

        if key_value is None:
            memory = x
        else:
            memory = np.asarray(key_value, dtype=float)

            if memory.ndim != 2 or memory.shape[0] == 0:
                raise ValueError("Invalid key/value sequence")

            if memory.shape[1] != self.dimension:
                raise ValueError("Key/value dimension mismatch")

            if not np.all(np.isfinite(memory)):
                raise ValueError("Key/value must be finite")

        if causal and key_value is not None:
            raise ValueError(
                "Causal mask is only supported for self-attention"
            )

        q = self._split_heads(x @ self.W_q)
        k = self._split_heads(memory @ self.W_k)
        v = self._split_heads(memory @ self.W_v)

        attended = self._attention(
            q, k, v, causal=causal
        )

        seq_len = x.shape[0]

        combined = attended.transpose(
            1, 0, 2
        ).reshape(seq_len, self.dimension)

        return combined @ self.W_o
        
