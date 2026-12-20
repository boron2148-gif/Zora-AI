
import numpy as np

from ai.multi_head_attention import MultiHeadAttention
from ai.feed_forward import FeedForward
from ai.layer_norm import LayerNorm
from ai.residual import ResidualConnection
from ai.dropout import Dropout


class EncoderLayer:

    def __init__(
        self,
        dimension=128,
        num_heads=4,
        hidden_size=256,
        dropout_rate=0.1
    ):

        self.attention = MultiHeadAttention(
            dimension, num_heads
        )

        self.feed_forward = FeedForward(
            dimension, hidden_size
        )

        self.norm1 = LayerNorm(dimension)
        self.norm2 = LayerNorm(dimension)

        self.residual = ResidualConnection()

        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)

        self.cache = None
        self.gradients = {}

    def train(self):
        self.dropout1.train()
        self.dropout2.train()

    def eval(self):
        self.dropout1.eval()
        self.dropout2.eval()

    def forward(self, inputs):

        x = np.asarray(inputs, dtype=float)

        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("Invalid encoder input")

        if x.shape[1] != self.norm1.gamma.shape[0]:
            raise ValueError("Input dimension mismatch")

        if not np.all(np.isfinite(x)):
            raise ValueError("Input must be finite")

        attention_output = self.attention.forward(x)
        attention_output = self.dropout1.forward(
            attention_output
        )

        residual1 = self.residual.forward(
            x, attention_output
        )

        normalized1 = self.norm1.forward(residual1)

        ff_output = self.feed_forward.forward(normalized1)
        ff_output = self.dropout2.forward(ff_output)

        residual2 = self.residual.forward(
            normalized1, ff_output
        )

        output = self.norm2.forward(residual2)

        self.cache = {
            "input_shape": x.shape
        }

        return output

    def backward(self, output_gradient):

        if self.cache is None:
            raise RuntimeError(
                "Forward must run before backward"
            )

        grad = np.asarray(output_gradient, dtype=float)

        if grad.shape != self.cache["input_shape"]:
            raise ValueError("Gradient shape mismatch")

        # Final normalization
        grad = self.norm2.backward(grad)

        # Second residual connection
        residual_grad, ff_grad = self.residual.backward(grad)

        # Feed-forward branch
        ff_grad = self.dropout2.backward(ff_grad)
        ff_input_grad = self.feed_forward.backward(ff_grad)

        grad = residual_grad + ff_input_grad

        # First normalization
        grad = self.norm1.backward(grad)

        # First residual connection
        residual_grad, attention_grad = (
            self.residual.backward(grad)
        )

        # Self-attention branch
        attention_grad = self.dropout1.backward(
            attention_grad
        )

        attention_input_grad = self.attention.backward(
            attention_grad
        )

        input_gradient = (
            residual_grad + attention_input_grad
        )

        self.gradients = {
            "attention": self.attention.gradients,
            "feed_forward": self.feed_forward.gradients,
            "norm1": self.norm1.gradients,
            "norm2": self.norm2.gradients
        }

        return input_gradient
        
