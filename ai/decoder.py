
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

        self.cache = None
        self.gradients = {}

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

        # 1. Causal self-attention
        self_output = self.self_attention.forward(
            x, causal=True
        )

        self_output = self.dropout1.forward(self_output)

        residual1 = self.residual.forward(
            x, self_output
        )

        normalized1 = self.norm1.forward(residual1)

        # 2. Cross-attention
        cross_output = self.cross_attention.forward(
            normalized1,
            key_value=memory
        )

        cross_output = self.dropout2.forward(cross_output)

        residual2 = self.residual.forward(
            normalized1, cross_output
        )

        normalized2 = self.norm2.forward(residual2)

        # 3. Feed-forward
        ff_output = self.feed_forward.forward(
            normalized2
        )

        ff_output = self.dropout3.forward(ff_output)

        residual3 = self.residual.forward(
            normalized2, ff_output
        )

        output = self.norm3.forward(residual3)

        self.cache = {
            "input_shape": x.shape,
            "memory_shape": memory.shape
        }

        return output

    def backward(self, output_gradient):

        if self.cache is None:
            raise RuntimeError(
                "Forward must be called before backward"
            )

        grad = np.asarray(output_gradient, dtype=float)

        if grad.shape != self.cache["input_shape"]:
            raise ValueError(
                "Output gradient shape mismatch"
            )

        if not np.all(np.isfinite(grad)):
            raise ValueError(
                "Output gradient must be finite"
            )

        # 1. Backward through final normalization
        grad = self.norm3.backward(grad)

        # 2. Backward through third residual
        residual_grad, ff_grad = self.residual.backward(grad)

        # 3. Feed-forward backward
        ff_grad = self.dropout3.backward(ff_grad)

        ff_input_grad = self.feed_forward.backward(
            ff_grad
        )

        grad = residual_grad + ff_input_grad

        # 4. Backward through second normalization
        grad = self.norm2.backward(grad)

        # 5. Backward through cross-attention residual
        residual_grad, cross_grad = self.residual.backward(
            grad
        )

        cross_grad = self.dropout2.backward(cross_grad)

        cross_input_grad, memory_gradient = (
            self.cross_attention.backward(cross_grad)
        )

        grad = residual_grad + cross_input_grad

        # 6. Backward through first normalization
        grad = self.norm1.backward(grad)

        # 7. Backward through self-attention residual
        residual_grad, self_grad = self.residual.backward(
            grad
        )

        self_grad = self.dropout1.backward(self_grad)

        self_input_grad = self.self_attention.backward(
            self_grad
        )

        # 8. Final input gradient
        input_gradient = residual_grad + self_input_grad

        if input_gradient.shape != self.cache["input_shape"]:
            raise ValueError("Input gradient shape mismatch")

        if memory_gradient.shape != self.cache["memory_shape"]:
            raise ValueError("Memory gradient shape mismatch")

        if not np.all(np.isfinite(input_gradient)):
            raise ValueError("Invalid input gradients")

        if not np.all(np.isfinite(memory_gradient)):
            raise ValueError("Invalid memory gradients")

        # 9. Collect parameter gradients
        self.gradients = {
            "self_attention": {
                key: value.copy()
                for key, value in
                self.self_attention.gradients.items()
            },
            "cross_attention": {
                key: value.copy()
                for key, value in
                self.cross_attention.gradients.items()
            },
            "feed_forward": {
                key: value.copy()
                for key, value in
                self.feed_forward.gradients.items()
            },
            "norm1": {
                key: value.copy()
                for key, value in
                self.norm1.gradients.items()
            },
            "norm2": {
                key: value.copy()
                for key, value in
                self.norm2.gradients.items()
            },
            "norm3": {
                key: value.copy()
                for key, value in
                self.norm3.gradients.items()
            }
        }

        return input_gradient, memory_gradient
        
