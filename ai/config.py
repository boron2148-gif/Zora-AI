
# Zora AI Configuration
# Creator: Nayan Boro

import os
from pathlib import Path

AI_NAME = "Zora AI"
CREATOR = "Nayan Boro"

MODEL_VERSION = "0.3"

LANGUAGES = [
    "English",
    "Hindi",
    "Bodo"
]

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ZORA_DATA_DIR", BASE_DIR / "data")).expanduser()

DATASET_PATH = DATA_DIR / "train.jsonl"
VOCABULARY_PATH = DATA_DIR / "vocabulary.json"

VOCAB_SIZE = 10000
EMBEDDING_SIZE = 128
HIDDEN_SIZE = 256

# Shared architecture settings used by training and inference.
TRANSFORMER_DIMENSION = 64
TRANSFORMER_HEADS = 4
TRANSFORMER_HIDDEN_SIZE = 256
TRANSFORMER_LAYERS = 2
TRANSFORMER_MAX_LENGTH = 512

LEARNING_RATE = 0.001
TRAINING_EPOCHS = 10
BATCH_SIZE = 8

MAX_SEQUENCE_LENGTH = 128

UNKNOWN_TOKEN = "<unk>"
PADDING_TOKEN = "<pad>"
START_TOKEN = "<bos>"
END_TOKEN = "<eos>"
