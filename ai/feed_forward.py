
import numpy as np


class FeedForward:
    def __init__(self, dimension, hidden_dimension):
        if dimension <= 0 or hidden_dimension <= 0:
            raise ValueError("Dimensions must be positive")

        self.dimension = dimension
        self.hidden_dimension = hidden_dimension

        self.W1 = np.random.randn(
            dimension, hidden_dimension
        ) * 0.02

        self.b1 = np.zeros(hidden_dimension)

        self.W2 = np.random.randn(
            hidden_dimension, dimension
        ) * 0.02

        self.b2 = np.zeros(dimension)

        self.cache = None
        self.gradients = {}

    def forward(self, inputs):
        x = np.asarray(inputs, dtype=float)

        if x.ndim == 0 or x.shape[-1] != self.dimension:
            raise ValueError("Input dimension mismatch")

        hidden_pre = np.dot(x, self.W1) + self.b1
        hidden = np.maximum(0, hidden_pre)

        output = np.dot(hidden, self.W2) + self.b2

        self.cache = (x, hidden_pre, hidden)

        return output

    def backward(self, output_gradient):
        if self.cache is None:
            raise RuntimeError("Forward must run before backward")

        grad = np.asarray(output_gradient, dtype=float)

        x, hidden_pre, hidden = self.cache

        if grad.shape != x.shape:
            raise ValueError("Gradient shape mismatch")

        if not np.all(np.isfinite(grad)):
            raise ValueError("Gradient must be finite")

        grad_W2 = hidden.reshape(-1, self.hidden_dimension).T @ (
            grad.reshape(-1, self.dimension)
        )

        grad_b2 = np.sum(
            grad.reshape(-1, self.dimension), axis=0
        )

        grad_hidden = np.dot(grad, self.W2.T)

        grad_hidden_pre = grad_hidden * (hidden_pre > 0)

        grad_W1 = x.reshape(-1, self.dimension).T @ (
            grad_hidden_pre.reshape(-1, self.hidden_dimension)
        )

        grad_b1 = np.sum(
            grad_hidden_pre.reshape(-1, self.hidden_dimension),
            axis=0
        )

        input_gradient = np.dot(
            grad_hidden_pre, self.W1.T
        )

        self.gradients = {
            "W1": grad_W1,
            "b1": grad_b1,
            "W2": grad_W2,
            "b2": grad_b2
        }

        return input_gradient
        
