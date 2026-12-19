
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
            raise ValueError("Vocab size must be positive")

        if num_layers <= 0:
            raise ValueError("Number of layers must be positive")

        if dimension <= 0 or dimension % num_heads != 0:
            raise ValueError("Invalid model dimension")

        self.vocab_size = vocab_size
        self.dimension = dimension
        self.num_layers = num_layers

        # Token embeddings
        self.source_embedding = Embedding(
            vocab_size, dimension
        )

        self.target_embedding = Embedding(
            vocab_size, dimension
        )

        # Positional encoding
        self.position_encoding = PositionalEncoding(
            dimension, max_length
        )

        # Encoder stack
        self.encoders = [
            EncoderLayer(
                dimension,
                num_heads,
                hidden_size,
                dropout_rate
            )
            for _ in range(num_layers)
        ]

        # Decoder stack
        self.decoders = [
            DecoderLayer(
                dimension,
                num_heads,
                hidden_size,
                dropout_rate
            )
            for _ in range(num_layers)
        ]

        # Output projection
        rng = np.random.default_rng()

        self.output_weights = rng.normal(
            0,
            0.02,
            (dimension, vocab_size)
        )

        self.output_bias = np.zeros(vocab_size)

        self.training = True

    def train(self):
        self.training = True

        for layer in self.encoders:
            layer.train()

        for layer in self.decoders:
            layer.train()

    def eval(self):
        self.training = False

        for layer in self.encoders:
            layer.eval()

        for layer in self.decoders:
            layer.eval()

    def forward(self, source_ids, target_ids):

        source_ids = np.asarray(source_ids)
        target_ids = np.asarray(target_ids)

        if source_ids.ndim != 1 or target_ids.ndim != 1:
            raise ValueError("Token IDs must be 1D arrays")

        if source_ids.size == 0 or target_ids.size == 0:
            raise ValueError("Token sequences cannot be empty")

        if not np.issubdtype(source_ids.dtype, np.integer):
            raise ValueError("Source IDs must be integers")

        if not np.issubdtype(target_ids.dtype, np.integer):
            raise ValueError("Target IDs must be integers")

        # Source embedding
        source = self.source_embedding.forward(source_ids)

        source = source * np.sqrt(self.dimension)

        source = self.position_encoding.forward(source)

        # Encoder
        memory = source

        for encoder in self.encoders:
            memory = encoder.forward(memory)

        # Target embedding
        target = self.target_embedding.forward(target_ids)

        target = target * np.sqrt(self.dimension)

        target = self.position_encoding.forward(target)

        # Decoder
        output = target

        for decoder in self.decoders:
            output = decoder.forward(output, memory)

        # Vocabulary prediction scores
        logits = output @ self.output_weights

        logits += self.output_bias

        return logits
