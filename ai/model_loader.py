
from pathlib import Path

import numpy as np

from ai.transformer_model import TransformerModel
from ai.tokenizer import Tokenizer
from ai.config import (
    TRANSFORMER_DIMENSION,
    TRANSFORMER_HEADS,
    TRANSFORMER_HIDDEN_SIZE,
    TRANSFORMER_LAYERS,
    TRANSFORMER_MAX_LENGTH,
)


class ModelLoader:

    def __init__(self, checkpoint_dir=None):

        if checkpoint_dir is None:
            checkpoint_dir = (
                Path(__file__).resolve().parent.parent
                / "checkpoints"
            )

        self.checkpoint_dir = Path(checkpoint_dir)

        self.model = None
        self.tokenizer = None

    def load(self):

        model_path = (
            self.checkpoint_dir / "zora_model.npz"
        )

        vocab_path = (
            self.checkpoint_dir / "vocabulary.json"
        )

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {model_path}"
            )

        if not vocab_path.is_file():
            raise FileNotFoundError(
                f"Vocabulary not found: {vocab_path}"
            )

        # Load tokenizer
        tokenizer = Tokenizer()
        tokenizer.load(vocab_path)

        vocab_size = len(tokenizer.vocabulary)

        # Recreate model with same architecture as train.py
        model = TransformerModel(
            vocab_size=vocab_size,
            dimension=TRANSFORMER_DIMENSION,
            num_heads=TRANSFORMER_HEADS,
            hidden_size=TRANSFORMER_HIDDEN_SIZE,
            num_layers=TRANSFORMER_LAYERS,
            max_length=TRANSFORMER_MAX_LENGTH,
            dropout_rate=0.1
        )

        # Load saved parameters safely
        with np.load(
            model_path,
            allow_pickle=False
        ) as checkpoint:

            parameters = model.get_parameters()

            if set(checkpoint.files) != set(parameters):
                raise ValueError(
                    "Checkpoint parameter keys do not match model"
                )

            for name, parameter in parameters.items():

                saved = checkpoint[name]

                if saved.shape != parameter.shape:
                    raise ValueError(
                        f"Shape mismatch for parameter: {name}"
                    )

                if not np.all(np.isfinite(saved)):
                    raise ValueError(
                        f"Invalid checkpoint parameter: {name}"
                    )

                parameter[...] = saved

        model.eval()

        self.model = model
        self.tokenizer = tokenizer

        print("Zora AI model loaded successfully!")

        return model, tokenizer


if __name__ == "__main__":

    loader = ModelLoader()

    model, tokenizer = loader.load()

    print("Vocabulary size:", len(tokenizer.vocabulary))
    print("Model ready!")
