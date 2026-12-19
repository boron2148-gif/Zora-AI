import numpy as np


class Dropout:

    def __init__(self, rate=0.1, seed=None):

        if not 0 <= rate < 1:
            raise ValueError("Dropout rate must be between 0 and 1")

        self.rate = rate
        self.rng = np.random.default_rng(seed)
        self.training = True

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def forward(self, inputs):

        x = np.asarray(inputs, dtype=float)

        if not np.all(np.isfinite(x)):
            raise ValueError("Input must be finite")

        if not self.training or self.rate == 0:
            return x.copy()

        mask = self.rng.random(x.shape) >= self.rate

        return (x * mask) / (1 - self.rate)
      
