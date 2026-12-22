import tempfile
import unittest
from pathlib import Path

import numpy as np

from ai.transformer_model import TransformerModel
from ai.tokenizer import Tokenizer
from ai.model_loader import ModelLoader
from ai.config import (
    TRANSFORMER_DIMENSION,
    TRANSFORMER_HEADS,
    TRANSFORMER_HIDDEN_SIZE,
    TRANSFORMER_LAYERS,
    TRANSFORMER_MAX_LENGTH,
)


class TestModelLoader(unittest.TestCase):

    def test_save_and_load_model(self):

        with tempfile.TemporaryDirectory() as folder:

            checkpoint_dir = Path(folder)

            tokenizer = Tokenizer()
            tokenizer.build_vocabulary(["hello zora"])

            model = TransformerModel(
                vocab_size=len(tokenizer.vocabulary),
                dimension=TRANSFORMER_DIMENSION,
                num_heads=TRANSFORMER_HEADS,
                hidden_size=TRANSFORMER_HIDDEN_SIZE,
                num_layers=TRANSFORMER_LAYERS,
                max_length=TRANSFORMER_MAX_LENGTH
            )

            np.savez_compressed(
                checkpoint_dir / "zora_model.npz",
                **model.get_parameters()
            )

            tokenizer.save(
                checkpoint_dir / "vocabulary.json"
            )

            loader = ModelLoader(checkpoint_dir)

            loaded_model, loaded_tokenizer = loader.load()

            self.assertEqual(
                len(loaded_tokenizer.vocabulary),
                len(tokenizer.vocabulary)
            )

            original = model.get_parameters()
            loaded = loaded_model.get_parameters()

            self.assertEqual(set(original), set(loaded))

            for name in original:
                np.testing.assert_array_equal(
                    original[name],
                    loaded[name]
                )


if __name__ == "__main__":
    unittest.main()
