
import numpy as np


class LayerNorm:

    def __init__(self, dimension, epsilon=1e-8):

        if dimension <= 0:
            raise ValueError("Dimension must be positive")

        if epsilon <= 0:
            raise ValueError("Epsilon must be positive")

        self.dimension = dimension
        self.epsilon = epsilon

        self.gamma = np.ones(dimension)
        self.beta = np.zeros(dimension)

        self.cache = None
        self.gradients = {}

    def forward(self, inputs):

        x = np.asarray(inputs, dtype=float)

        if x.ndim == 0 or x.shape[-1] != self.dimension:
            raise ValueError("Input dimension mismatch")

        if not np.all(np.isfinite(x)):
            raise ValueError("Input must be finite")

        mean = np.mean(x, axis=-1, keepdims=True)
        variance = np.var(x, axis=-1, keepdims=True)

        inv_std = 1.0 / np.sqrt(variance + self.epsilon)
        normalized = (x - mean) * inv_std

        self.cache = (normalized, inv_std)

        return self.gamma * normalized + self.beta

    def backward(self, output_gradient):

        if self.cache is None:
            raise RuntimeError(
                "Forward must run before backward"
            )

        grad = np.asarray(output_gradient, dtype=float)

        normalized, inv_std = self.cache

        if grad.shape != normalized.shape:
            raise ValueError("Gradient shape mismatch")

        if not np.all(np.isfinite(grad)):
            raise ValueError("Gradient must be finite")

        original_shape = grad.shape
        grad_2d = grad.reshape(-1, self.dimension)
        normalized_2d = normalized.reshape(-1, self.dimension)

        # Gamma and beta gradients
        grad_gamma = np.sum(
            grad_2d * normalized_2d,
            axis=0
        )

        grad_beta = np.sum(grad_2d, axis=0)

        # Gradient through normalization
        grad_normalized = grad * self.gamma

        grad_2d = grad_normalized.reshape(
            -1, self.dimension
        )

        inv_std_2d = inv_std.reshape(-1, 1)

        normalized_2d = normalized.reshape(
            -1, self.dimension
        )

        input_gradient = inv_std_2d / self.dimension * (
            self.dimension * grad_2d
            - np.sum(grad_2d, axis=-1, keepdims=True)
            - normalized_2d * np.sum(
                grad_2d * normalized_2d,
                axis=-1,
                keepdims=True
            )
        )

        self.gradients = {
            "gamma": grad_gamma,
            "beta": grad_beta
        }

        return input_gradient.reshape(original_shape)
        
