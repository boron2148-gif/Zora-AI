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

    def forward(self, inputs):

        inputs = np.asarray(inputs, dtype=float)

        if inputs.ndim == 0 or inputs.shape[-1] != self.dimension:
            raise ValueError("Input dimension mismatch")

        mean = np.mean(
            inputs,
            axis=-1,
            keepdims=True
        )

        variance = np.var(
            inputs,
            axis=-1,
            keepdims=True
        )

        normalized = (
            inputs - mean
        ) / np.sqrt(variance + self.epsilon)

        return self.gamma * normalized + self.beta
