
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

    def forward(self, inputs):

        inputs = np.asarray(inputs, dtype=float)

        if inputs.ndim == 0 or inputs.shape[-1] != self.dimension:
            raise ValueError("Input dimension mismatch")

        hidden = np.maximum(
            0,
            np.dot(inputs, self.W1) + self.b1
        )

        output = np.dot(hidden, self.W2) + self.b2

        return output
