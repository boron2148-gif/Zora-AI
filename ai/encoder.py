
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

    def train(self):
        self.dropout1.train()
        self.dropout2.train()

    def eval(self):
        self.dropout1.eval()
        self.dropout2.eval()

    def forward(self, inputs):

        x = np.asarray(inputs, dtype=float)

        if x.ndim != 2:
            raise ValueError("Input must be a 2D array")

        if x.shape[0] == 0:
            raise ValueError("Input cannot be empty")

        if x.shape[1] != self.norm1.gamma.shape[0]:
            raise ValueError("Input dimension mismatch")

        attention_output = self.attention.forward(x)
        attention_output = self.dropout1.forward(
            attention_output
        )

        x = self.residual.forward(
            x, attention_output
        )

        x = self.norm1.forward(x)

        ff_output = self.feed_forward.forward(x)
        ff_output = self.dropout2.forward(ff_output)

        x = self.residual.forward(x, ff_output)

        return self.norm2.forward(x)
