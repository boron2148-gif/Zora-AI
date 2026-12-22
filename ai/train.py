
import json
from pathlib import Path

import numpy as np

from ai.dataset import (
    load_data,
    prepare_tokenizer,
    prepare_training_dataset
)
from ai.transformer_model import TransformerModel
from ai.trainer import Trainer
from ai.config import (
    TRANSFORMER_DIMENSION,
    TRANSFORMER_HEADS,
    TRANSFORMER_HIDDEN_SIZE,
    TRANSFORMER_LAYERS,
    TRANSFORMER_MAX_LENGTH,
)


def main():

    print("Loading Zora AI dataset...")

    # 1. Load dataset
    dataset = load_data()

    print("Total examples:", len(dataset))

    # 2. Prepare tokenizer
    tokenizer = prepare_tokenizer(dataset)

    vocab_size = len(tokenizer.vocabulary)

    print("Vocabulary size:", vocab_size)

    # 3. Prepare training data
    training_data = prepare_training_dataset(
        dataset,
        tokenizer
    )

    print("Training examples:", len(training_data))

    # 4. Initialize model
    model = TransformerModel(
        vocab_size=vocab_size,
        dimension=TRANSFORMER_DIMENSION,
        num_heads=TRANSFORMER_HEADS,
        hidden_size=TRANSFORMER_HIDDEN_SIZE,
        num_layers=TRANSFORMER_LAYERS,
        max_length=TRANSFORMER_MAX_LENGTH,
        dropout_rate=0.1
    )

    print("Zora AI model initialized!")

    # 5. Initialize trainer
    trainer = Trainer(model=model)

    # 6. Train model
    history = trainer.train(
        training_data,
        epochs=10
    )

    print("Training completed!")

    # 7. Create checkpoint folder
    checkpoint_dir = (
        Path(__file__).resolve().parent.parent
        / "checkpoints"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 8. Save tokenizer
    tokenizer.save(
        checkpoint_dir / "vocabulary.json"
    )

    # 9. Save model parameters
    parameters = model.get_parameters()

    np.savez_compressed(
        checkpoint_dir / "zora_model.npz",
        **parameters
    )

    # 10. Save training history
    with open(
        checkpoint_dir / "training_history.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    print("Model saved successfully!")
    print("Vocabulary saved successfully!")
    print("Training history saved successfully!")

    print("Final loss:", history[-1])


if __name__ == "__main__":
    main()
