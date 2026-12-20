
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

        self.W_q = rng.normal(0, scale, (dimension, dimension))
        self.W_k = rng.normal(0, scale, (dimension, dimension))
        self.W_v = rng.normal(0, scale, (dimension, dimension))
        self.W_o = rng.normal(0, scale, (dimension, dimension))

        self.cache = None
        self.gradients = {}

    def _split_heads(self, x):
        seq_len = x.shape[0]

        x = x.reshape(
            seq_len,
            self.num_heads,
            self.head_dimension
        )

        return x.transpose(1, 0, 2)

    def _merge_heads(self, x):
        return x.transpose(1, 0, 2).reshape(
            x.shape[1], self.dimension
        )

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

        scores -= np.max(scores, axis=-1, keepdims=True)

        weights = np.exp(scores)
        weights /= np.sum(weights, axis=-1, keepdims=True)

        return np.matmul(weights, v), weights

    def forward(self, inputs, key_value=None, causal=False):

        x = np.asarray(inputs, dtype=float)

        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("Invalid input sequence")

        if x.shape[1] != self.dimension:
            raise ValueError("Input dimension mismatch")

        if not np.all(np.isfinite(x)):
            raise ValueError("Input must be finite")

        self_attention = key_value is None

        if self_attention:
            memory = x
        else:
            memory = np.asarray(key_value, dtype=float)

            if memory.ndim != 2 or memory.shape[0] == 0:
                raise ValueError("Invalid key/value sequence")

            if memory.shape[1] != self.dimension:
                raise ValueError("Key/value dimension mismatch")

            if not np.all(np.isfinite(memory)):
                raise ValueError("Key/value must be finite")

        if causal and not self_attention:
            raise ValueError(
                "Causal mask is only supported for self-attention"
            )

        q = self._split_heads(x @ self.W_q)
        k = self._split_heads(memory @ self.W_k)
        v = self._split_heads(memory @ self.W_v)

        attended, weights = self._attention(
            q, k, v, causal=causal
        )

        combined = self._merge_heads(attended)
        output = combined @ self.W_o

        self.cache = {
            "x": x.copy(),
            "memory": memory.copy(),
            "q": q,
            "k": k,
            "v": v,
            "weights": weights,
            "attended": attended,
            "combined": combined,
            "self_attention": self_attention
        }

        return output

    def backward(self, output_gradient):

        if self.cache is None:
            raise RuntimeError(
                "Forward must run before backward"
            )

        grad = np.asarray(output_gradient, dtype=float)

        cache = self.cache

        x = cache["x"]
        memory = cache["memory"]
        q = cache["q"]
        k = cache["k"]
        v = cache["v"]
        weights = cache["weights"]
        combined = cache["combined"]

        if grad.shape != (x.shape[0], self.dimension):
            raise ValueError("Gradient shape mismatch")

        if not np.all(np.isfinite(grad)):
            raise ValueError("Gradient must be finite")

        # Output projection
        grad_W_o = combined.T @ grad
        grad_combined = grad @ self.W_o.T

        grad_attended = self._split_heads(grad_combined)

        # Attention output = weights @ values
        grad_weights = np.matmul(
            grad_attended,
            v.transpose(0, 2, 1)
        )

        grad_v = np.matmul(
            weights.transpose(0, 2, 1),
            grad_attended
        )

        # Softmax backward
        grad_scores = weights * (
            grad_weights
            - np.sum(
                grad_weights * weights,
                axis=-1,
                keepdims=True
            )
        )

        scale = np.sqrt(self.head_dimension)

        grad_q = np.matmul(
            grad_scores, k
        ) / scale

        grad_k = np.matmul(
            grad_scores.transpose(0, 2, 1), q
        ) / scale

        # Merge heads
        grad_q = self._merge_heads(grad_q)
        grad_k = self._merge_heads(grad_k)
        grad_v = self._merge_heads(grad_v)

        # Projection gradients
        grad_W_q = x.T @ grad_q
        grad_W_k = memory.T @ grad_k
        grad_W_v = memory.T @ grad_v

        input_gradient = grad_q @ self.W_q.T

        memory_gradient = (
            grad_k @ self.W_k.T
            + grad_v @ self.W_v.T
        )

        if cache["self_attention"]:
            input_gradient += memory_gradient
            result = input_gradient
        else:
            result = (input_gradient, memory_gradient)

        self.gradients = {
            "W_q": grad_W_q,
            "W_k": grad_W_k,
            "W_v": grad_W_v,
            "W_o": grad_W_o
        }

        return result
        
