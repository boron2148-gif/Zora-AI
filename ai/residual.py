
import numpy as np


class ResidualConnection:

    def forward(self, inputs, sublayer_output):

        x = np.asarray(inputs, dtype=float)
        y = np.asarray(sublayer_output, dtype=float)

        if x.shape != y.shape:
            raise ValueError("Input shapes must match")

        if not np.all(np.isfinite(x)):
            raise ValueError("Input must be finite")

        if not np.all(np.isfinite(y)):
            raise ValueError("Sublayer output must be finite")

        return x + y

    def backward(self, output_gradient):

        grad = np.asarray(output_gradient, dtype=float)

        if not np.all(np.isfinite(grad)):
            raise ValueError("Gradient must be finite")

        return grad.copy(), grad.copy()
        
