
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

        if dimension <= 0:
            raise ValueError("Dimension must be positive")

        if num_heads <= 0 or dimension % num_heads != 0:
            raise ValueError("Invalid number of attention heads")

        if hidden_size <= 0:
            raise ValueError("Hidden size must be positive")

        if num_layers <= 0:
            raise ValueError("Number of layers must be positive")

        if max_length <= 0:
            raise ValueError("Maximum length must be positive")

        if not 0 <= dropout_rate < 1:
            raise ValueError("Invalid dropout rate")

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

        self.encoders = [
            EncoderLayer(
                dimension, num_heads, hidden_size, dropout_rate
            )
            for _ in range(num_layers)
        ]

        self.decoders = [
            DecoderLayer(
                dimension, num_heads, hidden_size, dropout_rate
            )
            for _ in range(num_layers)
        ]

        rng = np.random.default_rng()
        scale = np.sqrt(1.0 / dimension)

        self.output_weights = rng.normal(
            0, scale, (dimension, vocab_size)
        )

        self.output_bias = np.zeros(vocab_size)

        self.training = True
        self.cache = None
        self._last_decoder_output = None
        self.gradients = {}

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
            raise ValueError("Token IDs must be 1D")

        if source_ids.size == 0 or target_ids.size == 0:
            raise ValueError("Sequences cannot be empty")

        if not np.issubdtype(source_ids.dtype, np.integer):
            raise ValueError("Source IDs must be integers")

        if not np.issubdtype(target_ids.dtype, np.integer):
            raise ValueError("Target IDs must be integers")

        if source_ids.size > self.max_length:
            raise ValueError("Source sequence too long")

        if target_ids.size > self.max_length:
            raise ValueError("Target sequence too long")

        if np.any(source_ids < 0) or np.any(source_ids >= self.vocab_size):
            raise ValueError("Invalid source token ID")

        if np.any(target_ids < 0) or np.any(target_ids >= self.vocab_size):
            raise ValueError("Invalid target token ID")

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

        self._last_decoder_output = output.copy()

        # Output projection
        logits = output @ self.output_weights
        logits = logits + self.output_bias

        if not np.all(np.isfinite(logits)):
            raise ValueError("Model produced invalid logits")

        self.cache = {
            "source_shape": source.shape,
            "target_shape": target.shape,
            "output_shape": output.shape,
            "memory_shape": memory.shape
        }

        return logits

    def backward(self, output_gradient):

        if self.cache is None or self._last_decoder_output is None:
            raise RuntimeError(
                "Forward must be called before backward"
            )

        grad = np.asarray(output_gradient, dtype=float)

        expected_shape = (
            self.cache["output_shape"][0],
            self.vocab_size
        )

        if grad.shape != expected_shape:
            raise ValueError("Output gradient shape mismatch")

        if not np.all(np.isfinite(grad)):
            raise ValueError("Output gradient must be finite")

        # Output projection gradients
        output = self._last_decoder_output

        self.gradients = {
            "output_weights": output.T @ grad,
            "output_bias": np.sum(grad, axis=0)
        }

        hidden_gradient = grad @ self.output_weights.T

        # Decoder backward
        target_gradient = hidden_gradient

        memory_gradient = np.zeros(
            self.cache["memory_shape"],
            dtype=float
        )

        for decoder in reversed(self.decoders):

            target_gradient, decoder_memory_gradient = (
                decoder.backward(target_gradient)
            )

            memory_gradient += decoder_memory_gradient

        # Target embedding backward
        target_gradient = target_gradient * np.sqrt(
            self.dimension
        )

        self.target_embedding.backward(target_gradient)

        # Encoder backward
        for encoder in reversed(self.encoders):
            memory_gradient = encoder.backward(
                memory_gradient
            )

        # Source embedding backward
        memory_gradient = memory_gradient * np.sqrt(
            self.dimension
        )

        self.source_embedding.backward(memory_gradient)

        # Collect embedding gradients
        self.gradients["source_embedding"] = {
            key: value.copy()
            for key, value in self.source_embedding.gradients.items()
        }

        self.gradients["target_embedding"] = {
            key: value.copy()
            for key, value in self.target_embedding.gradients.items()
        }

        # Collect encoder gradients
        self.gradients["encoders"] = [
            {
                key: {
                    name: value.copy()
                    for name, value in layer_grad.items()
                }
                for key, layer_grad in encoder.gradients.items()
            }
            for encoder in self.encoders
        ]

        # Collect decoder gradients
        self.gradients["decoders"] = [
            {
                key: {
                    name: value.copy()
                    for name, value in layer_grad.items()
                }
                for key, layer_grad in decoder.gradients.items()
            }
            for decoder in self.decoders
        ]

        def check_finite(value):

            if isinstance(value, dict):
                return all(check_finite(v) for v in value.values())

            if isinstance(value, list):
                return all(check_finite(v) for v in value)

            return bool(np.all(np.isfinite(value)))

        if not check_finite(self.gradients):
            raise ValueError("Non-finite model gradients")

        return self.gradients

    # ---------------------------------
    # PARAMETER MANAGEMENT
    # ---------------------------------

    def get_parameters(self):

        parameters = {
            "output_weights": self.output_weights,
            "output_bias": self.output_bias,
            "source_embedding.weights":
                self.source_embedding.weights,
            "target_embedding.weights":
                self.target_embedding.weights
        }

        def add_attention(prefix, attention):

            for name in ("W_q", "W_k", "W_v", "W_o"):

                parameters[
                    f"{prefix}.{name}"
                ] = getattr(attention, name)

        def add_feed_forward(prefix, module):

            for name in ("W1", "b1", "W2", "b2"):

                parameters[
                    f"{prefix}.{name}"
                ] = getattr(module, name)

        def add_norm(prefix, norm):

            parameters[f"{prefix}.gamma"] = norm.gamma
            parameters[f"{prefix}.beta"] = norm.beta

        for index, encoder in enumerate(self.encoders):

            prefix = f"encoders.{index}"

            add_attention(
                f"{prefix}.attention",
                encoder.attention
            )

            add_feed_forward(
                f"{prefix}.feed_forward",
                encoder.feed_forward
            )

            add_norm(f"{prefix}.norm1", encoder.norm1)
            add_norm(f"{prefix}.norm2", encoder.norm2)

        for index, decoder in enumerate(self.decoders):

            prefix = f"decoders.{index}"

            add_attention(
                f"{prefix}.self_attention",
                decoder.self_attention
            )

            add_attention(
                f"{prefix}.cross_attention",
                decoder.cross_attention
            )

            add_feed_forward(
                f"{prefix}.feed_forward",
                decoder.feed_forward
            )

            add_norm(f"{prefix}.norm1", decoder.norm1)
            add_norm(f"{prefix}.norm2", decoder.norm2)
            add_norm(f"{prefix}.norm3", decoder.norm3)

        return parameters

    def get_flat_gradients(self):

        if not self.gradients:
            raise RuntimeError(
                "Backward must be called before collecting gradients"
            )

        flattened = {
            "output_weights": self.gradients["output_weights"],
            "output_bias": self.gradients["output_bias"],
            "source_embedding.weights":
                self.gradients["source_embedding"]["weights"],
            "target_embedding.weights":
                self.gradients["target_embedding"]["weights"]
        }

        def add_attention_gradients(prefix, gradients):

            for name in ("W_q", "W_k", "W_v", "W_o"):

                flattened[
                    f"{prefix}.{name}"
                ] = gradients[name]

        def add_feed_forward_gradients(prefix, gradients):

            for name in ("W1", "b1", "W2", "b2"):

                flattened[
                    f"{prefix}.{name}"
                ] = gradients[name]

        def add_norm_gradients(prefix, gradients):

            flattened[f"{prefix}.gamma"] = gradients["gamma"]
            flattened[f"{prefix}.beta"] = gradients["beta"]

        for index, encoder in enumerate(self.gradients["encoders"]):

            prefix = f"encoders.{index}"

            add_attention_gradients(
                f"{prefix}.attention",
                encoder["attention"]
            )

            add_feed_forward_gradients(
                f"{prefix}.feed_forward",
                encoder["feed_forward"]
            )

            add_norm_gradients(
                f"{prefix}.norm1", encoder["norm1"]
            )

            add_norm_gradients(
                f"{prefix}.norm2", encoder["norm2"]
            )

        for index, decoder in enumerate(self.gradients["decoders"]):

            prefix = f"decoders.{index}"

            add_attention_gradients(
                f"{prefix}.self_attention",
                decoder["self_attention"]
            )

            add_attention_gradients(
                f"{prefix}.cross_attention",
                decoder["cross_attention"]
            )

            add_feed_forward_gradients(
                f"{prefix}.feed_forward",
                decoder["feed_forward"]
            )

            add_norm_gradients(
                f"{prefix}.norm1", decoder["norm1"]
            )

            add_norm_gradients(
                f"{prefix}.norm2", decoder["norm2"]
            )

            add_norm_gradients(
                f"{prefix}.norm3", decoder["norm3"]
            )

        return flattened
        
