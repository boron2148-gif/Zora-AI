
import numpy as np

from ai.embeddings import Embedding
from ai.positional_encoding import PositionalEncoding
from ai.encoder import EncoderLayer
from ai.decoder import DecoderLayer


class TransformerModel:

    def __init__(
        self,
        vocab_size,
        dimension=128,
        num_heads=4,
        hidden_size=256,
        num_layers=2,
        max_length=512,
        dropout_rate=0.1
    ):

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if num_heads <= 0:
            raise ValueError("num_heads must be positive")

        if dimension <= 0:
            raise ValueError("dimension must be positive")

        if dimension % num_heads != 0:
            raise ValueError(
                "dimension must be divisible by num_heads"
            )

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        if max_length <= 0:
            raise ValueError("max_length must be positive")

        if not 0 <= dropout_rate < 1:
            raise ValueError("Invalid dropout_rate")

        self.vocab_size = vocab_size
        self.dimension = dimension
        self.num_layers = num_layers
        self.max_length = max_length

        self.source_embedding = Embedding(
            vocab_size, dimension
        )

        self.target_embedding = Embedding(
            vocab_size, dimension
        )

        self.position_encoding = PositionalEncoding(
            dimension, max_length
        )

        self.encoder_layers = [
            EncoderLayer(
                dimension=dimension,
                num_heads=num_heads,
                hidden_size=hidden_size,
                dropout_rate=dropout_rate
            )
            for _ in range(num_layers)
        ]

        self.decoder_layers = [
            DecoderLayer(
                dimension=dimension,
                num_heads=num_heads,
                hidden_size=hidden_size,
                dropout_rate=dropout_rate
            )
            for _ in range(num_layers)
        ]

        self.output_weights = np.random.normal(
            0,
            np.sqrt(1.0 / dimension),
            (dimension, vocab_size)
        )

        self.output_bias = np.zeros(vocab_size)

        self.training = True
        self._last_decoder_output = None

    def train(self):
        self.training = True

        for layer in self.encoder_layers:
            if hasattr(layer, "train"):
                layer.train()

        for layer in self.decoder_layers:
            if hasattr(layer, "train"):
                layer.train()

    def eval(self):
        self.training = False

        for layer in self.encoder_layers:
            if hasattr(layer, "eval"):
                layer.eval()

        for layer in self.decoder_layers:
            if hasattr(layer, "eval"):
                layer.eval()

    def forward(self, source_ids, target_ids):

        source_ids = np.asarray(source_ids)
        target_ids = np.asarray(target_ids)

        if source_ids.ndim != 1 or target_ids.ndim != 1:
            raise ValueError("Input must be 1D arrays")

        if len(source_ids) == 0 or len(target_ids) == 0:
            raise ValueError("Input cannot be empty")

        if len(source_ids) > self.max_length:
            raise ValueError("Source sequence too long")

        if len(target_ids) > self.max_length:
            raise ValueError("Target sequence too long")

        if not np.issubdtype(source_ids.dtype, np.integer):
            raise TypeError("Source IDs must be integers")

        if not np.issubdtype(target_ids.dtype, np.integer):
            raise TypeError("Target IDs must be integers")

        if np.any(source_ids < 0) or np.any(
            source_ids >= self.vocab_size
        ):
            raise ValueError("Invalid source token ID")

        if np.any(target_ids < 0) or np.any(
            target_ids >= self.vocab_size
        ):
            raise ValueError("Invalid target token ID")

        scale = np.sqrt(self.dimension)

        memory = self.source_embedding.forward(source_ids)
        memory = memory * scale
        memory = self.position_encoding.forward(memory)

        for layer in self.encoder_layers:
            memory = layer.forward(memory)

        output = self.target_embedding.forward(target_ids)
        output = output * scale
        output = self.position_encoding.forward(output)

        for layer in self.decoder_layers:
            output = layer.forward(output, memory)

        self._last_decoder_output = output.copy()

        logits = (
            output @ self.output_weights
            + self.output_bias
        )

        if not np.all(np.isfinite(logits)):
            raise FloatingPointError(
                "Non-finite model output"
            )

        return logits
        
