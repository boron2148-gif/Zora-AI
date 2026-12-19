
import numpy as np

from ai.multi_head_attention import MultiHeadAttention
from ai.feed_forward import FeedForward
from ai.layer_norm import LayerNorm
from ai.residual import ResidualConnection
from ai.dropout import Dropout


class DecoderLayer:

    def __init__(
        self,
        dimension=128,
        num_heads=4,
        hidden_size=256,
        dropout_rate=0.1
    ):

        self.self_attention = MultiHeadAttention(
            dimension, num_heads
        )

        self.cross_attention = MultiHeadAttention(
            dimension, num_heads
        )

        self.feed_forward = FeedForward(
            dimension, hidden_size
        )

        self.norm1 = LayerNorm(dimension)
        self.norm2 = LayerNorm(dimension)
        self.norm3 = LayerNorm(dimension)

        self.residual = ResidualConnection()

        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)
        self.dropout3 = Dropout(dropout_rate)

    def train(self):
        self.dropout1.train()
        self.dropout2.train()
        self.dropout3.train()

    def eval(self):
        self.dropout1.eval()
        self.dropout2.eval()
        self.dropout3.eval()

    def forward(self, inputs, encoder_output):

        x = np.asarray(inputs, dtype=float)
        memory = np.asarray(encoder_output, dtype=float)

        if x.ndim != 2 or memory.ndim != 2:
            raise ValueError("Inputs must be 2D arrays")

        if x.shape[0] == 0 or memory.shape[0] == 0:
            raise ValueError("Sequences cannot be empty")

        if x.shape[1] != self.norm1.gamma.shape[0]:
            raise ValueError("Input dimension mismatch")

        if memory.shape[1] != x.shape[1]:
            raise ValueError("Encoder dimension mismatch")

        if not np.all(np.isfinite(x)):
            raise ValueError("Decoder input must be finite")

        if not np.all(np.isfinite(memory)):
            raise ValueError("Encoder output must be finite")

        # Causal self-attention
        self_output = self.self_attention.forward(
            x, causal=True
        )

        self_output = self.dropout1.forward(self_output)

        x = self.residual.forward(x, self_output)
        x = self.norm1.forward(x)

        # Encoder-decoder cross-attention
        cross_output = self.cross_attention.forward(
            x, key_value=memory
        )

        cross_output = self.dropout2.forward(cross_output)

        x = self.residual.forward(x, cross_output)
        x = self.norm2.forward(x)

        # Feed-forward network
        ff_output = self.feed_forward.forward(x)
        ff_output = self.dropout3.forward(ff_output)

        x = self.residual.forward(x, ff_output)

        return self.norm3.forward(x)
        
