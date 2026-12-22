
import numpy as np

from ai.embeddings import Embedding
from ai.positional_encoding import PositionalEncoding
from ai.encoder import EncoderLayer
from ai.decoder import DecoderLayer


class TransformerModel:

    TRAINABLE_NAMES = {
        "weights",
        "W_q", "W_k", "W_v", "W_o",
        "W1", "b1", "W2", "b2",
        "gamma", "beta"
    }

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

        self.scale = np.sqrt(dimension)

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
        self._forward_cache = None

        self.gradients = {}

    def train(self):

        self.training = True

        for layer in self.encoder_layers:
            layer.train()

        for layer in self.decoder_layers:
            layer.train()

    def eval(self):

        self.training = False

        for layer in self.encoder_layers:
            layer.eval()

        for layer in self.decoder_layers:
            layer.eval()

    def encode_source(self, source_ids):
        """Encode the source once so autoregressive decoding can reuse it."""
        source_ids = np.asarray(source_ids)
        if source_ids.ndim != 1 or len(source_ids) == 0:
            raise ValueError("Source IDs must be a non-empty 1D array")
        if len(source_ids) > self.max_length:
            raise ValueError("Source sequence too long")
        if not np.issubdtype(source_ids.dtype, np.integer):
            raise TypeError("Source IDs must be integers")
        if np.any(source_ids < 0) or np.any(source_ids >= self.vocab_size):
            raise ValueError("Invalid source token ID")

        memory = self.source_embedding.forward(source_ids)
        memory = memory * self.scale
        memory = self.position_encoding.forward(memory)
        for layer in self.encoder_layers:
            memory = layer.forward(memory)
        return memory

    def forward(self, source_ids, target_ids, encoder_memory=None):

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

        # Reuse encoder output during token-by-token inference.
        # Training keeps the original full forward/backward path.
        if encoder_memory is None:
            memory = self.encode_source(source_ids)
        else:
            memory = np.asarray(encoder_memory)
            if (
                memory.ndim != 2
                or memory.shape[1] != self.dimension
                or memory.shape[0] == 0
                or memory.shape[0] > self.max_length
            ):
                raise ValueError("Invalid cached encoder memory")

        # Decoder embedding
        output = self.target_embedding.forward(target_ids)
        output = output * self.scale

        output = self.position_encoding.forward(output)

        # Decoder
        for layer in self.decoder_layers:
            output = layer.forward(output, memory)

        self._last_decoder_output = output.copy()

        # Output projection
        logits = (
            output @ self.output_weights
            + self.output_bias
        )

        if not np.all(np.isfinite(logits)):
            raise FloatingPointError(
                "Non-finite model output"
            )

        self._forward_cache = {
            "source_shape": source_ids.shape,
            "target_shape": target_ids.shape,
            "memory_shape": memory.shape,
            "output_shape": output.shape
        }

        return logits

    def backward(self, output_gradient):

        if self._forward_cache is None:
            raise RuntimeError(
                "Forward must run before backward"
            )

        grad = np.asarray(output_gradient, dtype=float)

        expected_shape = (
            self._forward_cache["output_shape"][0],
            self.vocab_size
        )

        if grad.shape != expected_shape:
            raise ValueError(
                "Output gradient shape mismatch"
            )

        if not np.all(np.isfinite(grad)):
            raise ValueError(
                "Output gradient must be finite"
            )

        # 1. Output projection gradients
        decoder_output = self._last_decoder_output

        output_weights_gradient = (
            decoder_output.T @ grad
        )

        output_bias_gradient = np.sum(
            grad,
            axis=0
        )

        # 2. Gradient through output projection
        decoder_gradient = (
            grad @ self.output_weights.T
        )

        # 3. Decoder backward
        memory_gradient = np.zeros(
            self._forward_cache["memory_shape"],
            dtype=float
        )

        decoder_layer_gradients = []

        for layer in reversed(self.decoder_layers):

            decoder_gradient, layer_memory_gradient = (
                layer.backward(decoder_gradient)
            )

            memory_gradient += layer_memory_gradient

            decoder_layer_gradients.insert(
                0,
                layer.gradients
            )

        # 4. Target embedding backward
        target_embedding_gradient = (
            decoder_gradient * self.scale
        )

        self.target_embedding.backward(
            target_embedding_gradient
        )

        # 5. Encoder backward
        encoder_layer_gradients = []

        for layer in reversed(self.encoder_layers):

            memory_gradient = layer.backward(
                memory_gradient
            )

            encoder_layer_gradients.insert(
                0,
                layer.gradients
            )

        # 6. Source embedding backward
        source_embedding_gradient = (
            memory_gradient * self.scale
        )

        self.source_embedding.backward(
            source_embedding_gradient
        )

        # 7. Collect gradients
        self.gradients = {
            "output_weights": output_weights_gradient.copy(),
            "output_bias": output_bias_gradient.copy(),

            "source_embedding": {
                key: value.copy()
                for key, value in
                self.source_embedding.gradients.items()
            },

            "target_embedding": {
                key: value.copy()
                for key, value in
                self.target_embedding.gradients.items()
            },

            "encoder_layers": encoder_layer_gradients,
            "decoder_layers": decoder_layer_gradients
        }

        # 8. Validate gradients
        def check_finite(value):

            if isinstance(value, dict):
                return all(
                    check_finite(v)
                    for v in value.values()
                )

            if isinstance(value, list):
                return all(
                    check_finite(v)
                    for v in value
                )

            return np.all(np.isfinite(value))

        if not check_finite(self.gradients):
            raise FloatingPointError(
                "Non-finite gradients detected"
            )

        return self.gradients

    # --------------------------------------------------
    # Parameter and gradient collection
    # --------------------------------------------------

    def _collect_arrays(self, collect_gradients=False):

        result = {}
        visited = set()

        def walk(obj, path):

            if id(obj) in visited:
                return

            if isinstance(obj, (list, tuple)):
                visited.add(id(obj))

                for index, item in enumerate(obj):
                    walk(item, f"{path}.{index}")

                return

            if not hasattr(obj, "__dict__"):
                return

            visited.add(id(obj))

            attributes = vars(obj)

            module_gradients = attributes.get(
                "gradients", {}
            )

            if not isinstance(module_gradients, dict):
                module_gradients = {}

            for name in self.TRAINABLE_NAMES:

                parameter = attributes.get(name)

                if not isinstance(parameter, np.ndarray):
                    continue

                key = f"{path}.{name}"

                if collect_gradients:

                    gradient = module_gradients.get(name)

                    if gradient is None:
                        raise RuntimeError(
                            f"Gradient missing for {key}. "
                            "Run backward() first."
                        )

                    gradient = np.asarray(
                        gradient,
                        dtype=float
                    )

                    if gradient.shape != parameter.shape:
                        raise ValueError(
                            f"Gradient shape mismatch: {key}"
                        )

                    if not np.all(np.isfinite(gradient)):
                        raise ValueError(
                            f"Invalid gradient: {key}"
                        )

                    result[key] = gradient

                else:
                    result[key] = parameter

            for name, value in attributes.items():

                if name in (
                    "gradients",
                    "cache",
                    "_forward_cache",
                    "_last_decoder_output"
                ):
                    continue

                if isinstance(value, (list, tuple)):
                    walk(value, f"{path}.{name}")

                elif hasattr(value, "__dict__"):
                    walk(value, f"{path}.{name}")

        # Output projection
        if collect_gradients:

            if "output_weights" not in self.gradients:
                raise RuntimeError(
                    "Run backward() before collecting gradients"
                )

            result["output_weights"] = (
                self.gradients["output_weights"]
            )

            result["output_bias"] = (
                self.gradients["output_bias"]
            )

        else:
            result["output_weights"] = self.output_weights
            result["output_bias"] = self.output_bias

        # Embeddings and transformer layers
        walk(self.source_embedding, "source_embedding")
        walk(self.target_embedding, "target_embedding")
        walk(self.encoder_layers, "encoder_layers")
        walk(self.decoder_layers, "decoder_layers")

        return result

    def get_parameters(self):

        return self._collect_arrays(
            collect_gradients=False
        )

    def get_flat_gradients(self):

        if self._forward_cache is None:
            raise RuntimeError(
                "Run forward() before collecting gradients"
            )

        if not self.gradients:
            raise RuntimeError(
                "Run backward() before collecting gradients"
            )

        return self._collect_arrays(
            collect_gradients=True
        )
