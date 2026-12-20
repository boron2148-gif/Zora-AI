
import numpy as np


class Dropout:

    def __init__(self, rate=0.1, seed=None):

        if not 0 <= rate < 1:
            raise ValueError("Dropout rate must be between 0 and 1")

        self.rate = rate
        self.rng = np.random.default_rng(seed)
        self.training = True
        self.mask = None

    def train(self):
        self.training = True

    def eval(self):
        self.training = False
        self.mask = None

    def forward(self, inputs):

        x = np.asarray(inputs, dtype=float)

        if not np.all(np.isfinite(x)):
            raise ValueError("Input must be finite")

        if not self.training or self.rate == 0:
            self.mask = None
            return x.copy()

        self.mask = (
            self.rng.random(x.shape) >= self.rate
        )

        return (x * self.mask) / (1 - self.rate)

    def backward(self, output_gradient):

        grad = np.asarray(output_gradient, dtype=float)

        if not np.all(np.isfinite(grad)):
            raise ValueError("Gradient must be finite")

        if self.mask is None:
            return grad.copy()

        if grad.shape != self.mask.shape:
            raise ValueError("Gradient shape mismatch")

        return (grad * self.mask) / (1 - self.rate)
        
