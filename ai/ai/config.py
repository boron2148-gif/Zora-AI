
# Zora AI Configuration
# Creator: Nayan Boro

from pathlib import Path

AI_NAME = "Zora AI"
CREATOR = "Nayan Boro"

MODEL_VERSION = "0.3"

# Supported languages
LANGUAGES = [
    "English",
    "Hindi",
    "Bodo"
]

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

DATASET_PATH = DATA_DIR / "train.jsonl"
VOCABULARY_PATH = DATA_DIR / "vocabulary.json"

# Neural network settings
VOCAB_SIZE = 10000
EMBEDDING_SIZE = 128
HIDDEN_SIZE = 256

# Training settings
LEARNING_RATE = 0.001
TRAINING_EPOCHS = 10
BATCH_SIZE = 8

# Text settings
MAX_SEQUENCE_LENGTH = 128
UNKNOWN_TOKEN = "<unk>"
PADDING_TOKEN = "<pad>"
START_TOKEN = "<bos>"
END_TOKEN = "<eos>"
