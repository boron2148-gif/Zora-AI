
import numpy as np


class Embedding:

    def __init__(self, vocab_size, dimension):

        if vocab_size <= 0 or dimension <= 0:
            raise ValueError("Values must be positive")

        self.vocab_size = vocab_size
        self.dimension = dimension

        self.weights = np.random.normal(
            0,
            0.02,
            (vocab_size, dimension)
        )

        self.gradients = {}
        self.token_ids = None

    def forward(self, token_ids):

        raw_ids = np.asarray(token_ids)

        if not np.issubdtype(raw_ids.dtype, np.integer):
            raise ValueError("Token IDs must be integers")

        token_ids = raw_ids.astype(int)

        if token_ids.ndim == 0:
            raise ValueError("Token IDs must be an array")

        if np.any(token_ids < 0) or np.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError("Invalid token ID")

        self.token_ids = token_ids.copy()

        return self.weights[token_ids]

    def backward(self, output_gradient):

        if self.token_ids is None:
            raise RuntimeError(
                "Forward must run before backward"
            )

        grad = np.asarray(output_gradient, dtype=float)

        expected_shape = self.token_ids.shape + (
            self.dimension,
        )

        if grad.shape != expected_shape:
            raise ValueError("Gradient shape mismatch")

        if not np.all(np.isfinite(grad)):
            raise ValueError("Gradient must be finite")

        grad_weights = np.zeros_like(self.weights)

        np.add.at(
            grad_weights,
            self.token_ids,
            grad
        )

        self.gradients = {
            "weights": grad_weights
        }

        return None

    def get_vector(self, token_id):

        if token_id < 0 or token_id >= self.vocab_size:
            raise IndexError("Token ID out of range")

        return self.weights[token_id].copy()
        
